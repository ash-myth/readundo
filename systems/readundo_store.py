"""Transactional SQLite store for adaptive persistent-memory retrieval.

Implements exact history deletion (contiguous blocks and arbitrary non-contiguous
conversation turns) across four repair strategies and three adaptive policy families:
  - Policies:
      freq_cap      : min(w * log(1 + c), cap)   (capped frequency bonus)
      freq_uncapped : w * log(1 + c)             (unbounded frequency bonus)
      recency_exp   : w * (base ** (age * gap))  (overwrite-reset recency)
  - Repair modes:
      full           : replay retained history from t = 0
      suffix         : recover prefix state by undoing deleted + suffix, rerank suffix
      selective_scan : sparse linear suffix scan reusing unaffected rows (no bitmasks)
      selective_jump : B-tree inverted watch/winners index + min-heap dirty propagation
                       (zero SQL reads of untouched suffix events)

All state is sparse per tenant (only accessed doc IDs are stored in doc_state).
"""
from __future__ import annotations

import heapq
import math
import sqlite3
from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class Policy:
    kind: str  # "freq_cap" | "freq_uncapped" | "recency_exp"
    weight: float
    cap: float = 0.04
    base: float = 0.99  # LangChain decay_rate = 0.01 -> base = 0.99
    gap: float = 1.0    # multiplier on (ts - last_ts)
    k: int = 4


@dataclass
class DeleteStats:
    reranks: int
    edits: int
    rows_scanned: int
    skipped_sat: int = 0
    postings_read: int = 0
    count_seeks: int = 0
    deleted_count: int = 0


class ReadUndoStore:
    """Multi-tenant ACID SQLite store with sparse state and B-tree jump repair."""

    def __init__(
        self,
        path: str,
        ids: np.ndarray,
        scores: np.ndarray,
        policy: Policy,
        *,
        use_jump_index: bool = True,
        secure_delete: bool = True,
        synchronous: str = "FULL",
        journal_mode: str = "WAL",
        busy_timeout_ms: int = 5000,
        cache_size_kb: int = 16384,
    ) -> None:
        self.path = str(path)
        self.policy = policy
        self.k = policy.k
        self.use_jump_index = use_jump_index
        self.n_queries = int(ids.shape[0])
        self.n_cand = int(ids.shape[1])

        # Precompute viable candidate rows per query and watched ID sets.
        if policy.kind == "freq_cap":
            max_bonus = policy.cap
            self.h = int(math.ceil(math.expm1(policy.cap / policy.weight)))
            # Build lookup table for exact capped values [0..h].
            self.f_table = [
                min(policy.weight * math.log1p(c), policy.cap) for c in range(self.h + 1)
            ]
            # Snap exact plateau index (guard against fp ceil off-by-one).
            while self.h > 0 and self.f_table[self.h - 1] >= policy.cap:
                self.h -= 1
            self.f_table = self.f_table[: self.h + 1]
            self.f_table[self.h] = policy.cap
        elif policy.kind == "freq_uncapped":
            max_bonus = float("inf")
            self.h = None
            self.f_table = [policy.weight * math.log1p(c) for c in range(1024)]
        elif policy.kind == "recency_exp":
            max_bonus = policy.weight
            self.h = None
            self.f_table = []
        else:
            raise ValueError(f"Unknown policy kind: {policy.kind}")

        self.rows: List[List[Tuple[int, float]]] = []
        self.row_sets: List[frozenset] = []
        self.row_ids: List[Tuple[int, ...]] = []
        k_idx = self.k - 1
        for r_ids, r_vals in zip(ids.tolist(), scores.tolist()):
            thresh = r_vals[k_idx]
            if math.isinf(max_bonus):
                cands = [(int(i), float(v)) for i, v in zip(r_ids, r_vals)]
            else:
                cands = [
                    (int(i), float(v))
                    for i, v in zip(r_ids, r_vals)
                    if v + max_bonus >= thresh
                ]
            self.rows.append(cands)
            c_ids = tuple(i for i, _ in cands)
            self.row_ids.append(c_ids)
            self.row_sets.append(frozenset(c_ids))

        # Open SQLite connection with explicit durability and erasure settings.
        self.db = sqlite3.connect(self.path, isolation_level=None, timeout=busy_timeout_ms / 1000.0)
        self.db.execute(f"PRAGMA busy_timeout={int(busy_timeout_ms)}")
        self.db.execute(f"PRAGMA secure_delete={'ON' if secure_delete else 'OFF'}")
        if self.path != ":memory:":
            self.db.execute(f"PRAGMA journal_mode={journal_mode}")
        self.db.execute(f"PRAGMA synchronous={synchronous}")
        self.db.execute(f"PRAGMA cache_size=-{int(cache_size_kb)}")
        self._init_schema()

    def _init_schema(self) -> None:
        self.db.executescript(
            """
            CREATE TABLE IF NOT EXISTS log (
                u TEXT NOT NULL,
                t INTEGER NOT NULL,
                q INTEGER NOT NULL,
                ts REAL NOT NULL,
                w0 INTEGER NOT NULL,
                w1 INTEGER NOT NULL,
                w2 INTEGER NOT NULL,
                w3 INTEGER NOT NULL,
                PRIMARY KEY (u, t)
            ) WITHOUT ROWID;

            CREATE TABLE IF NOT EXISTS doc_state (
                u TEXT NOT NULL,
                doc_id INTEGER NOT NULL,
                cnt INTEGER NOT NULL,
                last_t INTEGER,
                last_ts REAL,
                PRIMARY KEY (u, doc_id)
            ) WITHOUT ROWID;
            """
        )
        if self.use_jump_index:
            self.db.executescript(
                """
                CREATE TABLE IF NOT EXISTS watch (
                    u TEXT NOT NULL,
                    doc_id INTEGER NOT NULL,
                    t INTEGER NOT NULL,
                    PRIMARY KEY (u, doc_id, t)
                ) WITHOUT ROWID;

                CREATE TABLE IF NOT EXISTS winners (
                    u TEXT NOT NULL,
                    doc_id INTEGER NOT NULL,
                    t INTEGER NOT NULL,
                    ts REAL NOT NULL,
                    PRIMARY KEY (u, doc_id, t)
                ) WITHOUT ROWID;
                """
            )

    def close(self) -> None:
        self.db.close()

    # ------------------------------------------------------------------
    # Scoring helpers (deterministic tie-break: higher score, lower doc_id)
    # ------------------------------------------------------------------
    def _bonus_freq(self, c: int) -> float:
        if self.h is not None:
            return self.f_table[self.h if c >= self.h else c]
        if c < len(self.f_table):
            return self.f_table[c]
        return self.policy.weight * math.log1p(c)

    def _rank_freq(self, q: int, counts: dict) -> Tuple[int, ...]:
        scored = [
            (-(v + self._bonus_freq(counts.get(i, 0))), i)
            for i, v in self.rows[q]
        ]
        scored.sort()
        return tuple(i for _, i in scored[: self.k])

    def _rank_recency(self, q: int, ev_ts: float, last_ts_map: dict) -> Tuple[int, ...]:
        w = self.policy.weight
        base = self.policy.base
        gap = self.policy.gap
        scored = []
        for i, v in self.rows[q]:
            lt = last_ts_map.get(i)
            if lt is None:
                bonus = 0.0
            else:
                age = (ev_ts - lt) * gap
                if age < 0.0:
                    age = 0.0
                bonus = w * (base ** age)
            scored.append((-(v + bonus), i))
        scored.sort()
        return tuple(i for _, i in scored[: self.k])

    def _rank(self, q: int, ev_ts: float, counts: dict, last_ts_map: dict) -> Tuple[int, ...]:
        if self.policy.kind == "recency_exp":
            return self._rank_recency(q, ev_ts, last_ts_map)
        return self._rank_freq(q, counts)

    # ------------------------------------------------------------------
    # Reading state
    # ------------------------------------------------------------------
    def history(self, user: str) -> List[Tuple]:
        return self.db.execute(
            "SELECT t, q, ts, w0, w1, w2, w3 FROM log WHERE u=? ORDER BY t",
            (user,),
        ).fetchall()

    def sparse_counts(self, user: str) -> dict:
        rows = self.db.execute(
            "SELECT doc_id, cnt FROM doc_state WHERE u=? AND cnt > 0",
            (user,),
        ).fetchall()
        return {int(d): int(c) for d, c in rows}

    def sparse_last(self, user: str) -> dict:
        rows = self.db.execute(
            "SELECT doc_id, last_t, last_ts FROM doc_state WHERE u=? AND last_t IS NOT NULL",
            (user,),
        ).fetchall()
        return {int(d): (int(lt), float(lts)) for d, lt, lts in rows}

    def seed(self, user: str, queries: Sequence[int], timestamps: Optional[Sequence[float]] = None) -> None:
        """Populate a tenant history atomically in a single transaction."""
        if timestamps is None:
            timestamps = [float(t) for t in range(len(queries))]
        counts: dict = {}
        last_t_map: dict = {}
        last_ts_map: dict = {}
        log_rows = []
        watch_rows = []
        win_rows = []

        is_rec = self.policy.kind == "recency_exp"
        for t, (q, ev_ts) in enumerate(zip(queries, timestamps)):
            ev_ts_f = float(ev_ts)
            win = self._rank(q, ev_ts_f, counts, last_ts_map)
            log_rows.append((user, t, int(q), ev_ts_f, win[0], win[1], win[2], win[3]))
            for d in win:
                counts[d] = counts.get(d, 0) + 1
                last_t_map[d] = t
                last_ts_map[d] = ev_ts_f
            if self.use_jump_index:
                for d in self.row_ids[q]:
                    watch_rows.append((user, d, t))
                for d in win:
                    win_rows.append((user, d, t, ev_ts_f))

        state_rows = [
            (user, d, counts[d], last_t_map[d] if is_rec else None, last_ts_map[d] if is_rec else None)
            for d in counts
        ]
        db = self.db
        db.execute("BEGIN IMMEDIATE")
        try:
            db.executemany("INSERT INTO log VALUES(?,?,?,?,?,?,?,?)", log_rows)
            db.executemany("INSERT INTO doc_state VALUES(?,?,?,?,?)", state_rows)
            if self.use_jump_index:
                db.executemany("INSERT INTO watch VALUES(?,?,?)", watch_rows)
                db.executemany("INSERT INTO winners VALUES(?,?,?,?)", win_rows)
            db.commit()
        except BaseException:
            db.rollback()
            raise

    def search(self, user: str, t: int, q: int, ev_ts: Optional[float] = None) -> Tuple[int, ...]:
        """Serve one live search and commit reinforcement + index updates atomically."""
        ev_ts_f = float(t) if ev_ts is None else float(ev_ts)
        cids = self.row_ids[q]
        db = self.db
        db.execute("BEGIN IMMEDIATE")
        try:
            placeholders = ",".join("?" for _ in cids)
            rows = db.execute(
                f"SELECT doc_id, cnt, last_t, last_ts FROM doc_state WHERE u=? AND doc_id IN ({placeholders})",
                (user, *cids),
            ).fetchall()
            counts = {int(d): int(c) for d, c, _, _ in rows}
            last_ts_map = {int(d): float(lts) for d, _, lt, lts in rows if lt is not None}
            win = self._rank(q, ev_ts_f, counts, last_ts_map)
            is_rec = self.policy.kind == "recency_exp"

            db.execute(
                "INSERT INTO log VALUES(?,?,?,?,?,?,?,?)",
                (user, int(t), int(q), ev_ts_f, win[0], win[1], win[2], win[3]),
            )
            state_upserts = [
                (
                    user,
                    d,
                    counts.get(d, 0) + 1,
                    int(t) if is_rec else None,
                    ev_ts_f if is_rec else None,
                )
                for d in win
            ]
            db.executemany(
                """
                INSERT INTO doc_state(u, doc_id, cnt, last_t, last_ts) VALUES(?,?,?,?,?)
                ON CONFLICT(u, doc_id) DO UPDATE SET
                    cnt=excluded.cnt,
                    last_t=excluded.last_t,
                    last_ts=excluded.last_ts
                """,
                state_upserts,
            )
            if self.use_jump_index:
                db.executemany(
                    "INSERT INTO watch VALUES(?,?,?)",
                    [(user, d, int(t)) for d in cids],
                )
                db.executemany(
                    "INSERT INTO winners VALUES(?,?,?,?)",
                    [(user, d, int(t), ev_ts_f) for d in win],
                )
            db.commit()
            return win
        except BaseException:
            db.rollback()
            raise

    # ------------------------------------------------------------------
    # Index helper queries (inside active transaction)
    # ------------------------------------------------------------------
    def _count_before(self, user: str, doc_id: int, t: int, delta_d: int = 0) -> int:
        if self.h is not None:
            # Truncate only above h - min(0, delta_d) so both min(c_old, h)
            # and min(c_old + delta_d, h) are mathematically exact.
            lim = self.h + (-delta_d if delta_d < 0 else 0)
            return int(
                self.db.execute(
                    "SELECT COUNT(*) FROM (SELECT 1 FROM winners WHERE u=? AND doc_id=? AND t<? LIMIT ?)",
                    (user, doc_id, t, lim),
                ).fetchone()[0]
            )
        return int(
            self.db.execute(
                "SELECT COUNT(*) FROM winners WHERE u=? AND doc_id=? AND t<?",
                (user, doc_id, t),
            ).fetchone()[0]
        )

    def _prev_win_before(self, user: str, doc_id: int, t: int) -> Tuple[Optional[int], Optional[float]]:
        row = self.db.execute(
            "SELECT t, ts FROM winners WHERE u=? AND doc_id=? AND t<? ORDER BY t DESC LIMIT 1",
            (user, doc_id, t),
        ).fetchone()
        if row is None:
            return None, None
        return int(row[0]), float(row[1])

    # ------------------------------------------------------------------
    # Deletion dispatch
    # ------------------------------------------------------------------
    def delete(
        self,
        user: str,
        del_ts: Iterable[int],
        mode: str,
        *,
        abort: bool = False,
    ) -> DeleteStats:
        """Delete an arbitrary set of event timestamps for one tenant atomically."""
        ts_list = sorted(set(int(x) for x in del_ts))
        if not ts_list:
            return DeleteStats(0, 0, 0)
        if mode == "selective_jump":
            if not self.use_jump_index:
                raise ValueError("selective_jump requires use_jump_index=True")
            return self._delete_jump(user, ts_list, abort=abort)
        if mode in ("full", "suffix", "selective_scan"):
            return self._delete_scan(user, ts_list, mode, abort=abort)
        raise ValueError(f"Unknown mode: {mode}")

    def _delete_log_watch_winners(
        self,
        user: str,
        del_rows: Sequence[Tuple],
    ) -> None:
        db = self.db
        db.executemany("DELETE FROM log WHERE u=? AND t=?", [(user, r[0]) for r in del_rows])
        if self.use_jump_index:
            win_dels = [(user, d, r[0]) for r in del_rows for d in r[3:7]]
            watch_dels = [(user, d, r[0]) for r in del_rows for d in self.row_ids[r[1]]]
            db.executemany("DELETE FROM winners WHERE u=? AND doc_id=? AND t=?", win_dels)
            db.executemany("DELETE FROM watch WHERE u=? AND doc_id=? AND t=?", watch_dels)

    def _delete_scan(
        self,
        user: str,
        ts_list: List[int],
        mode: str,
        *,
        abort: bool = False,
    ) -> DeleteStats:
        """Full, suffix, and sparse selective_scan sharing the same SQLite schema."""
        db = self.db
        del_set = set(ts_list)
        t_min = ts_list[0]
        is_rec = self.policy.kind == "recency_exp"
        is_cap = self.policy.kind == "freq_cap"
        h = self.h

        db.execute("BEGIN IMMEDIATE")
        try:
            ph = ",".join("?" for _ in ts_list)
            del_rows = db.execute(
                f"SELECT t, q, ts, w0, w1, w2, w3 FROM log WHERE u=? AND t IN ({ph}) ORDER BY t",
                (user, *ts_list),
            ).fetchall()
            if not del_rows:
                db.rollback()
                return DeleteStats(0, 0, 0)
            del_set = {int(r[0]) for r in del_rows}
            t_min = int(del_rows[0][0])

            if mode == "full":
                rows = db.execute(
                    "SELECT t, q, ts, w0, w1, w2, w3 FROM log WHERE u=? ORDER BY t",
                    (user,),
                ).fetchall()
                counts: dict = {}
                last_t_map: dict = {}
                last_ts_map: dict = {}
                dirty: set = set()
                old_counts_snapshot = {}
                old_last_snapshot = {}
                rows_scanned = len(rows)
            else:
                # suffix or selective_scan: fetch prefix counts before t_min cleanly.
                # For recency_exp we need exact pre-t_min last_t per candidate, obtained
                # from prefix rows (or SQL); for freq we undo suffix + deleted rows from doc_state.
                rows = db.execute(
                    "SELECT t, q, ts, w0, w1, w2, w3 FROM log WHERE u=? AND t>=? ORDER BY t",
                    (user, t_min),
                ).fetchall()
                rows_scanned = len(rows)
                if is_rec:
                    prefix_rows = db.execute(
                        "SELECT t, q, ts, w0, w1, w2, w3 FROM log WHERE u=? AND t<? ORDER BY t",
                        (user, t_min),
                    ).fetchall()
                    rows_scanned += len(prefix_rows)
                    counts = {}
                    last_t_map = {}
                    last_ts_map = {}
                    for r in prefix_rows:
                        rt, rts = int(r[0]), float(r[2])
                        for d in r[3:7]:
                            counts[d] = counts.get(d, 0) + 1
                            last_t_map[d] = rt
                            last_ts_map[d] = rts
                    # Track pre-deletion last_t progression for selective_scan.
                    old_last_t = dict(last_t_map)
                    old_last_ts = dict(last_ts_map)
                    dirty = set()
                    old_counts_snapshot = {}
                    old_last_snapshot = self.sparse_last(user)
                else:
                    old_counts_snapshot = self.sparse_counts(user)
                    counts = dict(old_counts_snapshot)
                    last_t_map = {}
                    last_ts_map = {}
                    for r in rows:
                        for d in r[3:7]:
                            counts[d] = counts.get(d, 0) - 1
                            if counts[d] == 0:
                                del counts[d]
                    dirty = set()
                    old_last_snapshot = {}

            edits: List[Tuple] = []
            reranks = 0
            skipped_sat = 0
            win_dels = []
            win_adds = []

            for r in rows:
                t, q, ev_ts = int(r[0]), int(r[1]), float(r[2])
                old_w = (int(r[3]), int(r[4]), int(r[5]), int(r[6]))
                if t in del_set:
                    if mode == "selective_scan":
                        if is_rec:
                            for d in old_w:
                                old_last_t[d] = t
                                old_last_ts[d] = ev_ts
                                if last_t_map.get(d) != t:
                                    dirty.add(d)
                        else:
                            for d in old_w:
                                if not is_cap or counts.get(d, 0) < h:
                                    dirty.add(d)
                    continue

                if mode == "selective_scan" and not (dirty & self.row_sets[q]):
                    win = old_w
                    skipped_sat += 1
                else:
                    # For capped selective_scan, even a dirty candidate is inert if
                    # it is already saturated on both old and cf paths at this point.
                    win = self._rank(q, ev_ts, counts, last_ts_map)
                    reranks += 1
                    if win != old_w:
                        edits.append((win[0], win[1], win[2], win[3], user, t))
                        diff = set(old_w) ^ set(win)
                        if mode == "selective_scan":
                            dirty.update(diff)
                        if self.use_jump_index:
                            for d in set(old_w) - set(win):
                                win_dels.append((user, d, t))
                            for d in set(win) - set(old_w):
                                win_adds.append((user, d, t, ev_ts))

                if is_rec:
                    for d in win:
                        counts[d] = counts.get(d, 0) + 1
                        last_t_map[d] = t
                        last_ts_map[d] = ev_ts
                    if mode == "selective_scan":
                        for d in old_w:
                            old_last_t[d] = t
                            old_last_ts[d] = ev_ts
                        # Heal any doc whose last_t now matches pre-deletion history.
                        for d in set(old_w) | set(win):
                            if d in dirty and last_t_map.get(d) == old_last_t.get(d):
                                dirty.discard(d)
                else:
                    for d in win:
                        counts[d] = counts.get(d, 0) + 1

            # Wait: for selective_scan on non-recency, dirty docs are tracked conservatively
            # using prefix counts; if a doc enters dirty before recovery, it stays dirty until
            # delete finishes. That guarantees zero false skips.

            self._delete_log_watch_winners(user, del_rows)
            if edits:
                db.executemany(
                    "UPDATE log SET w0=?, w1=?, w2=?, w3=? WHERE u=? AND t=?",
                    edits,
                )
            if self.use_jump_index:
                if win_dels:
                    db.executemany("DELETE FROM winners WHERE u=? AND doc_id=? AND t=?", win_dels)
                if win_adds:
                    db.executemany("INSERT INTO winners VALUES(?,?,?,?)", win_adds)

            # Update doc_state sparsely (replace tenant rows cleanly).
            db.execute("DELETE FROM doc_state WHERE u=?", (user,))
            state_rows = [
                (
                    user,
                    d,
                    c,
                    last_t_map.get(d) if is_rec else None,
                    last_ts_map.get(d) if is_rec else None,
                )
                for d, c in counts.items()
                if c > 0
            ]
            if state_rows:
                db.executemany("INSERT INTO doc_state VALUES(?,?,?,?,?)", state_rows)

            if abort:
                raise InterruptedError("intentional rollback test")
            db.commit()
            return DeleteStats(
                reranks=reranks,
                edits=len(edits),
                rows_scanned=rows_scanned,
                skipped_sat=skipped_sat,
                deleted_count=len(del_rows),
            )
        except BaseException:
            db.rollback()
            raise

    def _delete_jump(
        self,
        user: str,
        ts_list: List[int],
        *,
        abort: bool = False,
    ) -> DeleteStats:
        """Exact B-tree event-driven selective repair (zero scans of untouched rows)."""
        db = self.db
        is_rec = self.policy.kind == "recency_exp"
        is_cap = self.policy.kind == "freq_cap"
        h = self.h

        db.execute("BEGIN IMMEDIATE")
        try:
            ph = ",".join("?" for _ in ts_list)
            del_rows = db.execute(
                f"SELECT t, q, ts, w0, w1, w2, w3 FROM log WHERE u=? AND t IN ({ph}) ORDER BY t",
                (user, *ts_list),
            ).fetchall()
            if not del_rows:
                db.rollback()
                return DeleteStats(0, 0, 0)

            del_map = {int(r[0]): (int(r[1]), float(r[2]), (int(r[3]), int(r[4]), int(r[5]), int(r[6]))) for r in del_rows}
            heap: List[int] = list(del_map.keys())
            heapq.heapify(heap)
            in_heap: set = set(heap)
            pushed_from: dict = {}

            postings_read = 0
            count_seeks = 0
            rows_scanned = len(del_rows)
            reranks = 0
            skipped_sat = 0
            edits: List[Tuple] = []
            win_dels: List[Tuple] = []
            win_adds: List[Tuple] = []

            def push_watch(doc_id: int, after_t: int) -> None:
                nonlocal postings_read
                prev_bound = pushed_from.get(doc_id)
                if prev_bound is not None and prev_bound <= after_t:
                    return
                pushed_from[doc_id] = after_t
                if prev_bound is None:
                    cur = db.execute(
                        "SELECT t FROM watch WHERE u=? AND doc_id=? AND t>? ORDER BY t",
                        (user, doc_id, after_t),
                    )
                else:
                    cur = db.execute(
                        "SELECT t FROM watch WHERE u=? AND doc_id=? AND t>? AND t<? ORDER BY t",
                        (user, doc_id, after_t, prev_bound),
                    )
                for (wt,) in cur:
                    postings_read += 1
                    wt_i = int(wt)
                    if wt_i not in in_heap:
                        in_heap.add(wt_i)
                        heapq.heappush(heap, wt_i)

            if not is_rec:
                # Frequency policy: exact delta[doc] = c_cf(t) - c_old(t).
                delta: dict = {}
                while heap:
                    t = heapq.heappop(heap)
                    if t in del_map:
                        _, _, old_w = del_map[t]
                        for d in old_w:
                            nv = delta.get(d, 0) - 1
                            if nv == 0:
                                delta.pop(d, None)
                            else:
                                delta[d] = nv
                                push_watch(d, t)
                        continue

                    row = db.execute(
                        "SELECT q, ts, w0, w1, w2, w3 FROM log WHERE u=? AND t=?",
                        (user, t),
                    ).fetchone()
                    if row is None:
                        continue
                    rows_scanned += 1
                    q = int(row[0])
                    ev_ts = float(row[1])
                    old_w = (int(row[2]), int(row[3]), int(row[4]), int(row[5]))

                    affected = [d for d in self.row_ids[q] if d in delta]
                    if not affected:
                        skipped_sat += 1
                        continue

                    # Saturation check: skip reranking if every dirty candidate is saturated
                    # on both old and counterfactual paths at timestamp t.
                    c_old_cache: dict = {}
                    any_effective_change = False
                    for d in affected:
                        dv = delta[d]
                        co = self._count_before(user, d, t, dv)
                        count_seeks += 1
                        c_old_cache[d] = co
                        if not is_cap:
                            any_effective_change = True
                            break
                        cf_c = co + dv
                        if (h if co >= h else co) != (h if cf_c >= h else cf_c):
                            any_effective_change = True
                            break

                    if not any_effective_change:
                        skipped_sat += 1
                        continue

                    cf_counts: dict = {}
                    for d in self.row_ids[q]:
                        dv = delta.get(d, 0)
                        co = c_old_cache.get(d)
                        if co is None:
                            co = self._count_before(user, d, t, dv)
                            count_seeks += 1
                        cf_c = co + dv
                        if cf_c > 0:
                            cf_counts[d] = cf_c

                    win = self._rank_freq(q, cf_counts)
                    reranks += 1
                    if win != old_w:
                        edits.append((win[0], win[1], win[2], win[3], user, t))
                        old_set = set(old_w)
                        new_set = set(win)
                        for d in old_set - new_set:
                            win_dels.append((user, d, t))
                            nv = delta.get(d, 0) - 1
                            if nv == 0:
                                delta.pop(d, None)
                            else:
                                delta[d] = nv
                                push_watch(d, t)
                        for d in new_set - old_set:
                            win_adds.append((user, d, t, ev_ts))
                            nv = delta.get(d, 0) + 1
                            if nv == 0:
                                delta.pop(d, None)
                            else:
                                delta[d] = nv
                                push_watch(d, t)

                # Commit mutations atomically.
                self._delete_log_watch_winners(user, del_rows)
                if edits:
                    db.executemany(
                        "UPDATE log SET w0=?, w1=?, w2=?, w3=? WHERE u=? AND t=?",
                        edits,
                    )
                if win_dels:
                    db.executemany("DELETE FROM winners WHERE u=? AND doc_id=? AND t=?", win_dels)
                if win_adds:
                    db.executemany("INSERT INTO winners VALUES(?,?,?,?)", win_adds)
                for d, dv in delta.items():
                    cur_row = db.execute(
                        "SELECT cnt FROM doc_state WHERE u=? AND doc_id=?",
                        (user, d),
                    ).fetchone()
                    new_c = (int(cur_row[0]) if cur_row else 0) + dv
                    if new_c <= 0:
                        db.execute("DELETE FROM doc_state WHERE u=? AND doc_id=?", (user, d))
                    else:
                        db.execute(
                            """
                            INSERT INTO doc_state(u, doc_id, cnt, last_t, last_ts) VALUES(?,?,?,NULL,NULL)
                            ON CONFLICT(u, doc_id) DO UPDATE SET cnt=excluded.cnt
                            """,
                            (user, d, new_c),
                        )
            else:
                # Recency overwrite-reset policy: dirty_prev[doc] = (cf_last_t, cf_last_ts)
                # only for docs whose counterfactual last access differs from original.
                dirty_prev: dict = {}
                delta_cnt: dict = {}
                while heap:
                    t = heapq.heappop(heap)
                    if t in del_map:
                        _, _, old_w = del_map[t]
                        for d in old_w:
                            delta_cnt[d] = delta_cnt.get(d, 0) - 1
                            if d not in dirty_prev:
                                dirty_prev[d] = self._prev_win_before(user, d, t)
                                count_seeks += 1
                            push_watch(d, t)
                        continue

                    row = db.execute(
                        "SELECT q, ts, w0, w1, w2, w3 FROM log WHERE u=? AND t=?",
                        (user, t),
                    ).fetchone()
                    if row is None:
                        continue
                    rows_scanned += 1
                    q = int(row[0])
                    ev_ts = float(row[1])
                    old_w = (int(row[2]), int(row[3]), int(row[4]), int(row[5]))

                    affected = [d for d in self.row_ids[q] if d in dirty_prev]
                    if not affected:
                        skipped_sat += 1
                        continue

                    old_before: dict = {}
                    cf_before: dict = {}
                    cf_last_ts_map: dict = {}
                    for d in self.row_ids[q]:
                        ob = self._prev_win_before(user, d, t)
                        count_seeks += 1
                        old_before[d] = ob
                        cb = dirty_prev[d] if d in dirty_prev else ob
                        cf_before[d] = cb
                        if cb[1] is not None:
                            cf_last_ts_map[d] = cb[1]

                    win = self._rank_recency(q, ev_ts, cf_last_ts_map)
                    reranks += 1
                    old_set = set(old_w)
                    new_set = set(win)
                    if win != old_w:
                        edits.append((win[0], win[1], win[2], win[3], user, t))
                        for d in old_set - new_set:
                            win_dels.append((user, d, t))
                            delta_cnt[d] = delta_cnt.get(d, 0) - 1
                        for d in new_set - old_set:
                            win_adds.append((user, d, t, ev_ts))
                            delta_cnt[d] = delta_cnt.get(d, 0) + 1

                    # Update dirty_prev (healing occurs automatically when cf_after == old_after).
                    for d in old_set | new_set | set(affected):
                        old_after = (t, ev_ts) if d in old_set else old_before[d]
                        cf_after = (t, ev_ts) if d in new_set else cf_before[d]
                        if cf_after[0] == old_after[0]:
                            dirty_prev.pop(d, None)
                        else:
                            dirty_prev[d] = cf_after
                            push_watch(d, t)

                self._delete_log_watch_winners(user, del_rows)
                if edits:
                    db.executemany(
                        "UPDATE log SET w0=?, w1=?, w2=?, w3=? WHERE u=? AND t=?",
                        edits,
                    )
                if win_dels:
                    db.executemany("DELETE FROM winners WHERE u=? AND doc_id=? AND t=?", win_dels)
                if win_adds:
                    db.executemany("INSERT INTO winners VALUES(?,?,?,?)", win_adds)
                touched_docs = set(delta_cnt.keys()) | set(dirty_prev.keys())
                for d in touched_docs:
                    cur_row = db.execute(
                        "SELECT cnt, last_t, last_ts FROM doc_state WHERE u=? AND doc_id=?",
                        (user, d),
                    ).fetchone()
                    new_c = (int(cur_row[0]) if cur_row else 0) + delta_cnt.get(d, 0)
                    if new_c <= 0:
                        db.execute("DELETE FROM doc_state WHERE u=? AND doc_id=?", (user, d))
                    else:
                        if d in dirty_prev:
                            nlt, nlts = dirty_prev[d]
                        else:
                            nlt = int(cur_row[1]) if (cur_row and cur_row[1] is not None) else None
                            nlts = float(cur_row[2]) if (cur_row and cur_row[2] is not None) else None
                        db.execute(
                            """
                            INSERT INTO doc_state(u, doc_id, cnt, last_t, last_ts) VALUES(?,?,?,?,?)
                            ON CONFLICT(u, doc_id) DO UPDATE SET
                                cnt=excluded.cnt,
                                last_t=excluded.last_t,
                                last_ts=excluded.last_ts
                            """,
                            (user, d, new_c, nlt, nlts),
                        )

            if abort:
                raise InterruptedError("intentional rollback test")
            db.commit()
            return DeleteStats(
                reranks=reranks,
                edits=len(edits),
                rows_scanned=rows_scanned,
                skipped_sat=skipped_sat,
                postings_read=postings_read,
                count_seeks=count_seeks,
                deleted_count=len(del_rows),
            )
        except BaseException:
            db.rollback()
            raise
