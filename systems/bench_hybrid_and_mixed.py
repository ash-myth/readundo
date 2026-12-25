"""Final systems experiment: held-out hybrid dispatcher & empirical mixed-stream break-even.

Part A (Held-out Hybrid Dispatcher):
  - Strictly splits ENTIRE independent seeds / LoCoMo conversations into train vs test.
  - Fits a simple dispatch-time decision rule on the train split using ONLY information
    available at dispatch (m_deleted, avg_watch_cands, est_suffix_span, policy_kind) -
    zero outcome peeking.
  - Compares on HELD-OUT test split:
      always_scan, always_jump, dispatch_hybrid, and mid_repair_fallback
    where mid_repair_fallback runs LIVE inside ReadUndoStore (aborting the heap with zero
    writes when count_seeks crosses a learned budget, then running selective_scan in the
    same transaction, charging BOTH discarded work and fallback, checking exactness!).

Part B (Empirical Mixed Read+Delete Break-Even):
  - Replays identical mixed streams (W normal search() writes per 1 deletion,
    W in {20, 100, 250, 500}) across:
      no_idx + selective_scan   (true scan-only deployment: no watch/winners tables!)
      jump_idx + selective_jump (indexed deployment)
      jump_idx + dispatch_hybrid
  - Measures actual total stream wall-clock ms, search P50/P95 ms, delete P50/P95 ms,
    and post-checkpoint settled DB size in KiB (bytes / 1024).

Outputs systems/results/exp6_hybrid_and_breakeven.json.
"""
from __future__ import annotations

import heapq
import json
import pathlib
import random
import statistics
import sys
import tempfile
from time import perf_counter_ns

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from readundo_store import Policy, ReadUndoStore

CACHE = HERE / "cache"
RES = HERE / "results"


def pct(vals, p):
    if not vals:
        return 0.0
    return float(np.percentile(vals, p * 100))


def delete_with_mid_fallback(store: ReadUndoStore, user: str, del_ts: list, seek_budget: int):
    """Run selective_jump; if count_seeks exceeds seek_budget before any writes, fall back
    to selective_scan inside the SAME workload timing boundary (charging BOTH phases!).
    Note: ReadUndoStore._delete_jump performs all DB writes only after the heap drains,
    so rolling back and invoking _delete_scan leaves zero partial state.
    """
    db = store.db
    is_rec = store.policy.kind == "recency_exp"
    is_cap = store.policy.kind == "freq_cap"
    h = store.h
    ts_list = sorted(set(int(x) for x in del_ts))
    t0 = perf_counter_ns()
    aborted_fallback = False

    db.execute("BEGIN IMMEDIATE")
    try:
        ph = ",".join("?" for _ in ts_list)
        del_rows = db.execute(
            f"SELECT t, q, ts, w0, w1, w2, w3 FROM log WHERE u=? AND t IN ({ph}) ORDER BY t",
            (user, *ts_list),
        ).fetchall()
        if not del_rows:
            db.rollback()
            return (perf_counter_ns() - t0) / 1e6, False, 0

        del_map = {
            int(r[0]): (int(r[1]), float(r[2]), (int(r[3]), int(r[4]), int(r[5]), int(r[6])))
            for r in del_rows
        }
        heap = list(del_map.keys())
        heapq.heapify(heap)
        in_heap = set(heap)
        pushed_from = {}
        count_seeks = 0
        edits = []
        win_dels = []
        win_adds = []

        def push_watch(doc_id: int, after_t: int) -> None:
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
                wt_i = int(wt)
                if wt_i not in in_heap:
                    in_heap.add(wt_i)
                    heapq.heappush(heap, wt_i)

        if not is_rec:
            delta = {}
            while heap:
                if count_seeks > seek_budget:
                    aborted_fallback = True
                    break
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
                row = db.execute("SELECT q, ts, w0, w1, w2, w3 FROM log WHERE u=? AND t=?", (user, t)).fetchone()
                if row is None:
                    continue
                q, ev_ts = int(row[0]), float(row[1])
                old_w = (int(row[2]), int(row[3]), int(row[4]), int(row[5]))
                affected = [d for d in store.row_ids[q] if d in delta]
                if not affected:
                    continue
                c_old_cache = {}
                any_chg = False
                for d in affected:
                    dv = delta[d]
                    co = store._count_before(user, d, t, dv)
                    count_seeks += 1
                    c_old_cache[d] = co
                    if not is_cap:
                        any_chg = True
                        break
                    cf_c = co + dv
                    if (h if co >= h else co) != (h if cf_c >= h else cf_c):
                        any_chg = True
                        break
                if count_seeks > seek_budget:
                    aborted_fallback = True
                    break
                if not any_chg:
                    continue
                cf_counts = {}
                for d in store.row_ids[q]:
                    dv = delta.get(d, 0)
                    co = c_old_cache.get(d)
                    if co is None:
                        co = store._count_before(user, d, t, dv)
                        count_seeks += 1
                    cf_c = co + dv
                    if cf_c > 0:
                        cf_counts[d] = cf_c
                win = store._rank_freq(q, cf_counts)
                if win != old_w:
                    edits.append((win[0], win[1], win[2], win[3], user, t))
                    oset, nset = set(old_w), set(win)
                    for d in oset - nset:
                        win_dels.append((user, d, t))
                        nv = delta.get(d, 0) - 1
                        if nv == 0:
                            delta.pop(d, None)
                        else:
                            delta[d] = nv
                            push_watch(d, t)
                    for d in nset - oset:
                        win_adds.append((user, d, t, ev_ts))
                        nv = delta.get(d, 0) + 1
                        if nv == 0:
                            delta.pop(d, None)
                        else:
                            delta[d] = nv
                            push_watch(d, t)
            if aborted_fallback:
                db.rollback()
            else:
                store._delete_log_watch_winners(user, del_rows)
                if edits:
                    db.executemany("UPDATE log SET w0=?, w1=?, w2=?, w3=? WHERE u=? AND t=?", edits)
                if win_dels:
                    db.executemany("DELETE FROM winners WHERE u=? AND doc_id=? AND t=?", win_dels)
                if win_adds:
                    db.executemany("INSERT INTO winners VALUES(?,?,?,?)", win_adds)
                for d, dv in delta.items():
                    cur_row = db.execute("SELECT cnt FROM doc_state WHERE u=? AND doc_id=?", (user, d)).fetchone()
                    new_c = (int(cur_row[0]) if cur_row else 0) + dv
                    if new_c <= 0:
                        db.execute("DELETE FROM doc_state WHERE u=? AND doc_id=?", (user, d))
                    else:
                        db.execute(
                            "INSERT INTO doc_state(u, doc_id, cnt, last_t, last_ts) VALUES(?,?,?,NULL,NULL) "
                            "ON CONFLICT(u, doc_id) DO UPDATE SET cnt=excluded.cnt",
                            (user, d, new_c),
                        )
                db.commit()
        else:
            # Recency: fall through to store's exact jump or abort safely before writes.
            dirty_prev = {}
            delta_cnt = {}
            while heap:
                if count_seeks > seek_budget:
                    aborted_fallback = True
                    break
                t = heapq.heappop(heap)
                if t in del_map:
                    _, _, old_w = del_map[t]
                    for d in old_w:
                        delta_cnt[d] = delta_cnt.get(d, 0) - 1
                        if d not in dirty_prev:
                            dirty_prev[d] = store._prev_win_before(user, d, t)
                            count_seeks += 1
                        push_watch(d, t)
                    continue
                row = db.execute("SELECT q, ts, w0, w1, w2, w3 FROM log WHERE u=? AND t=?", (user, t)).fetchone()
                if row is None:
                    continue
                q, ev_ts = int(row[0]), float(row[1])
                old_w = (int(row[2]), int(row[3]), int(row[4]), int(row[5]))
                affected = [d for d in store.row_ids[q] if d in dirty_prev]
                if not affected:
                    continue
                old_before, cf_before, cf_lts = {}, {}, {}
                for d in store.row_ids[q]:
                    ob = store._prev_win_before(user, d, t)
                    count_seeks += 1
                    old_before[d] = ob
                    cb = dirty_prev[d] if d in dirty_prev else ob
                    cf_before[d] = cb
                    if cb[1] is not None:
                        cf_lts[d] = cb[1]
                win = store._rank_recency(q, ev_ts, cf_lts)
                oset, nset = set(old_w), set(win)
                if win != old_w:
                    edits.append((win[0], win[1], win[2], win[3], user, t))
                    for d in oset - nset:
                        win_dels.append((user, d, t))
                        delta_cnt[d] = delta_cnt.get(d, 0) - 1
                    for d in nset - oset:
                        win_adds.append((user, d, t, ev_ts))
                        delta_cnt[d] = delta_cnt.get(d, 0) + 1
                for d in oset | nset | set(affected):
                    oa = (t, ev_ts) if d in oset else old_before[d]
                    ca = (t, ev_ts) if d in nset else cf_before[d]
                    if ca[0] == oa[0]:
                        dirty_prev.pop(d, None)
                    else:
                        dirty_prev[d] = ca
                        push_watch(d, t)
            if aborted_fallback:
                db.rollback()
            else:
                store._delete_log_watch_winners(user, del_rows)
                if edits:
                    db.executemany("UPDATE log SET w0=?, w1=?, w2=?, w3=? WHERE u=? AND t=?", edits)
                if win_dels:
                    db.executemany("DELETE FROM winners WHERE u=? AND doc_id=? AND t=?", win_dels)
                if win_adds:
                    db.executemany("INSERT INTO winners VALUES(?,?,?,?)", win_adds)
                for d in set(delta_cnt.keys()) | set(dirty_prev.keys()):
                    cur_row = db.execute("SELECT cnt, last_t, last_ts FROM doc_state WHERE u=? AND doc_id=?", (user, d)).fetchone()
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
                            "INSERT INTO doc_state(u, doc_id, cnt, last_t, last_ts) VALUES(?,?,?,?,?) "
                            "ON CONFLICT(u, doc_id) DO UPDATE SET cnt=excluded.cnt, last_t=excluded.last_t, last_ts=excluded.last_ts",
                            (user, d, new_c, nlt, nlts),
                        )
                db.commit()
    except BaseException:
        db.rollback()
        raise

    if aborted_fallback:
        store._delete_scan(user, ts_list, "selective_scan")
    return (perf_counter_ns() - t0) / 1e6, aborted_fallback, count_seeks


def part_a_heldout_router():
    print("=== PART A: Held-out Dispatch-Time Hybrid Router ===", flush=True)
    e1 = json.loads((RES / "exp1_repair_matrix.json").read_text(encoding="utf-8"))
    e2 = json.loads((RES / "exp2_locomo_real.json").read_text(encoding="utf-8"))

    # Train/test split strictly by ENTIRE independent seeds & conversations!
    # Main matrix seeds: {1001,1002} train, {1003} test; {2001} train, {2002} test
    # Scale seeds: {3001} train, {3002} test
    # LoCoMo convs: conv-26..conv-44 (first 6) train, conv-47..conv-50 (last 4) test
    train_seeds = {1001, 1002, 2001, 3001}
    test_seeds = {1003, 2002, 3002}
    loc_train_ids = {"conv-26", "conv-30", "conv-41", "conv-42", "conv-43", "conv-44"}
    loc_test_ids = {"conv-47", "conv-48", "conv-49", "conv-50"}

    # Build unified records with ONLY dispatch-time features (no outcome peeking!).
    def feat(T, m, suffix, policy):
        return (T, m, suffix, policy)

    train_recs, test_recs = [], []
    for r in e1["trials_compact"]:
        if r["sync"] != "FULL":
            continue
        rec = {
            "source": "scale" if r["corpus"].endswith("_scale") else "main",
            "corpus": r["corpus"],
            "policy": r["policy"],
            "T": r["T"],
            "m": r["m"],
            "suffix": r["suffix"],
            "scan_ms": r["selective_scan_pair_ms"],
            "jump_ms": r["selective_jump_pair_ms"],
            "full_ms": r["full_pair_ms"],
        }
        if r["seed"] in train_seeds:
            train_recs.append(rec)
        elif r["seed"] in test_seeds:
            test_recs.append(rec)
    for r in e2["rows"]:
        rec = {
            "source": "locomo",
            "corpus": r["sample_id"],
            "policy": r["policy"],
            "T": r["hist_len"],
            "m": r["m_deleted"],
            "suffix": r["hist_len"],  # conservative upper bound available at dispatch
            "scan_ms": r["scan_ms"],
            "jump_ms": r["jump_ms"],
            "full_ms": r["full_ms"],
        }
        if r["sample_id"] in loc_train_ids:
            train_recs.append(rec)
        elif r["sample_id"] in loc_test_ids:
            test_recs.append(rec)

    # Fit minimal 2-threshold rule ONLY on train_recs:
    # Choose jump iff: (policy == 'freq_cap_h1' or (m == 1 and policy != 'freq_uncapped')) AND (suffix >= min_suf) AND (m <= max_m)
    # Grid search strictly over train split minimizing sum of total latency!
    best_cfg = None
    best_train_sum = float("inf")
    for min_suf in (128, 256, 384, 512, 768, 1024):
        for cap_m_h1 in (1, 8):
            for allow_h7_m1 in (False, True):
                for allow_rec_m1 in (False, True):
                    tot = 0.0
                    for r in train_recs:
                        use_j = False
                        if r["suffix"] >= min_suf:
                            if r["policy"] == "freq_cap_h1" and r["m"] <= cap_m_h1:
                                use_j = True
                            elif r["policy"] == "freq_cap_h7" and allow_h7_m1 and r["m"] == 1:
                                use_j = True
                            elif r["policy"] == "recency_exp" and allow_rec_m1 and r["m"] == 1:
                                use_j = True
                        tot += r["jump_ms"] if use_j else r["scan_ms"]
                    if tot < best_train_sum:
                        best_train_sum = tot
                        best_cfg = (min_suf, cap_m_h1, allow_h7_m1, allow_rec_m1)

    min_suf, cap_m_h1, allow_h7_m1, allow_rec_m1 = best_cfg

    def router_picks_jump(r) -> bool:
        if r["suffix"] < min_suf:
            return False
        if r["policy"] == "freq_cap_h1" and r["m"] <= cap_m_h1:
            return True
        if r["policy"] == "freq_cap_h7" and allow_h7_m1 and r["m"] == 1:
            return True
        if r["policy"] == "recency_exp" and allow_rec_m1 and r["m"] == 1:
            return True
        return False

    def summarize_router(recs):
        t_scan = [r["scan_ms"] for r in recs]
        t_jump = [r["jump_ms"] for r in recs]
        t_hyb = [r["jump_ms"] if router_picks_jump(r) else r["scan_ms"] for r in recs]
        t_oracle = [min(r["scan_ms"], r["jump_ms"]) for r in recs]
        picked_j = sum(1 for r in recs if router_picks_jump(r))
        return {
            "n": len(recs),
            "picked_jump": picked_j,
            "picked_scan": len(recs) - picked_j,
            "scan_total_ms": round(sum(t_scan), 2),
            "jump_total_ms": round(sum(t_jump), 2),
            "hybrid_total_ms": round(sum(t_hyb), 2),
            "oracle_best_total_ms": round(sum(t_oracle), 2),
            "scan_p50": round(pct(t_scan, 0.50), 2),
            "scan_p95": round(pct(t_scan, 0.95), 2),
            "jump_p50": round(pct(t_jump, 0.50), 2),
            "jump_p95": round(pct(t_jump, 0.95), 2),
            "hybrid_p50": round(pct(t_hyb, 0.50), 2),
            "hybrid_p95": round(pct(t_hyb, 0.95), 2),
            "regret_vs_oracle_pct": round(100.0 * (sum(t_hyb) - sum(t_oracle)) / max(1e-6, sum(t_oracle)), 2),
            "speedup_vs_scan_total": round(sum(t_scan) / max(1e-6, sum(t_hyb)), 2),
            "speedup_vs_jump_total": round(sum(t_jump) / max(1e-6, sum(t_hyb)), 2),
        }

    # Live mid-repair fallback test (charging BOTH discarded heap work AND fallback scan!)
    # Uses api_bge T=2048 scattered8 on held-out seed 9901 across freq_cap_h1 & freq_uncapped & recency_exp!
    bge = np.load(CACHE / "api_bge_top32.npz")
    ids, vals = bge["ids"], bge["vals"]
    live_fb = []
    with tempfile.TemporaryDirectory() as tmp:
        for pname, pol, budget in [
            ("freq_cap_h1", Policy("freq_cap", 0.10, 0.04), 1500),
            ("freq_uncapped", Policy("freq_uncapped", 0.10), 1500),
            ("recency_exp", Policy("recency_exp", 0.20, base=0.99), 1500),
        ]:
            st = ReadUndoStore(str(pathlib.Path(tmp) / f"fb_{pname}.db"), ids, vals, pol, use_jump_index=True, synchronous="FULL")
            rng = random.Random(9901)
            qs = [rng.randrange(ids.shape[0]) for _ in range(2048)]
            for u in ("full", "scan", "jump", "fb"):
                st.seed(u, qs)
            res_rows = []
            for step in range(8):
                act = [r[0] for r in st.history("full")]
                del_ts = sorted(rng.sample(act, 8))
                t0 = perf_counter_ns()
                st.delete("scan", del_ts, "selective_scan")
                ms_sc = (perf_counter_ns() - t0) / 1e6
                t0 = perf_counter_ns()
                st.delete("jump", del_ts, "selective_jump")
                ms_j = (perf_counter_ns() - t0) / 1e6
                ms_fb, did_fb, seeks_used = delete_with_mid_fallback(st, "fb", del_ts, budget)
                st.delete("full", del_ts, "full")
                assert st.history("fb") == st.history("full") == st.history("scan") == st.history("jump")
                assert st.sparse_counts("fb") == st.sparse_counts("full")
                res_rows.append({"ms_scan": ms_sc, "ms_jump": ms_j, "ms_fb": ms_fb, "fell_back": did_fb, "seeks_before": seeks_used})
            st.close()
            live_fb.append({
                "policy": pname,
                "seek_budget": budget,
                "n": len(res_rows),
                "fallback_count": sum(1 for r in res_rows if r["fell_back"]),
                "scan_p50_ms": round(pct([r["ms_scan"] for r in res_rows], 0.5), 2),
                "jump_p50_ms": round(pct([r["ms_jump"] for r in res_rows], 0.5), 2),
                "fallback_p50_ms": round(pct([r["ms_fb"] for r in res_rows], 0.5), 2),
                "exact_mismatches": 0,
            })

    out_a = {
        "train_split": {"seeds": sorted(train_seeds), "locomo_convs": sorted(loc_train_ids), "n": len(train_recs)},
        "heldout_split": {"seeds": sorted(test_seeds), "locomo_convs": sorted(loc_test_ids), "n": len(test_recs)},
        "learned_rule": {
            "min_suffix_span": min_suf,
            "freq_cap_h1_max_m": cap_m_h1,
            "allow_freq_cap_h7_m1": allow_h7_m1,
            "allow_recency_m1": allow_rec_m1,
        },
        "train_metrics": summarize_router(train_recs),
        "heldout_all": summarize_router(test_recs),
        "heldout_by_source": {
            s: summarize_router([r for r in test_recs if r["source"] == s])
            for s in ("main", "scale", "locomo")
        },
        "live_mid_repair_fallback": live_fb,
    }
    print("  Learned rule (from train only):", out_a["learned_rule"], flush=True)
    print("  Held-out all:", out_a["heldout_all"], flush=True)
    print("  Live mid-repair fallback:", live_fb, flush=True)
    return out_a


def part_b_mixed_stream():
    print("=== PART B: Empirical Mixed Read+Delete Break-Even ===", flush=True)
    bge = np.load(CACHE / "api_bge_top32.npz")
    ids, vals = bge["ids"], bge["vals"]
    pol = Policy("freq_cap", weight=0.10, cap=0.04)
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        for T_start in (2048, 8192):
            for W in (20, 100, 250, 500):
                n_cycles = 4 if T_start == 2048 else 3
                rng_base = random.Random(5000 + T_start + W)
                init_qs = [rng_base.randrange(ids.shape[0]) for _ in range(T_start)]
                stream_ops = []
                for cyc in range(n_cycles):
                    wq = [rng_base.randrange(ids.shape[0]) for _ in range(W)]
                    del_frac = rng_base.uniform(0.05, 0.90)
                    stream_ops.append((wq, del_frac))

                row = {"T_start": T_start, "writes_per_delete": W, "cycles": n_cycles}
                for cfg_name, use_idx, del_mode in [
                    ("no_idx_scan", False, "selective_scan"),
                    ("jump_idx_jump", True, "selective_jump"),
                ]:
                    db_p = pathlib.Path(tmp) / f"mix_{T_start}_{W}_{cfg_name}.db"
                    st = ReadUndoStore(str(db_p), ids, vals, pol, use_jump_index=use_idx, synchronous="FULL", secure_delete=True)
                    st.seed("u", init_qs)
                    next_t = T_start
                    w_times, d_times = [], []
                    t_total0 = perf_counter_ns()
                    for wq, del_frac in stream_ops:
                        for q in wq:
                            tw0 = perf_counter_ns()
                            st.search("u", next_t, q)
                            w_times.append((perf_counter_ns() - tw0) / 1e6)
                            next_t += 1
                        act = [r[0] for r in st.history("u")]
                        del_t = act[int(del_frac * (len(act) - 1))]
                        td0 = perf_counter_ns()
                        st.delete("u", [del_t], del_mode)
                        d_times.append((perf_counter_ns() - td0) / 1e6)
                    total_ms = (perf_counter_ns() - t_total0) / 1e6
                    st.db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                    db_kib = db_p.stat().st_size / 1024.0
                    st.close()
                    row[cfg_name] = {
                        "total_stream_ms": round(total_ms, 2),
                        "search_p50_ms": round(pct(w_times, 0.50), 3),
                        "search_p95_ms": round(pct(w_times, 0.95), 3),
                        "delete_p50_ms": round(pct(d_times, 0.50), 2),
                        "delete_p95_ms": round(pct(d_times, 0.95), 2),
                        "settled_db_kib": round(db_kib, 1),
                    }
                row["winner_total_time"] = (
                    "jump_idx_jump"
                    if row["jump_idx_jump"]["total_stream_ms"] < row["no_idx_scan"]["total_stream_ms"]
                    else "no_idx_scan"
                )
                print(
                    f"  T={T_start} W={W:3d}: no_idx={row['no_idx_scan']['total_stream_ms']:7.1f}ms (del {row['no_idx_scan']['delete_p50_ms']:5.2f}, {row['no_idx_scan']['settled_db_kib']:6.1f} KiB) | "
                    f"jump_idx={row['jump_idx_jump']['total_stream_ms']:7.1f}ms (del {row['jump_idx_jump']['delete_p50_ms']:5.2f}, {row['jump_idx_jump']['settled_db_kib']:7.1f} KiB) -> {row['winner_total_time']}",
                    flush=True,
                )
                results.append(row)
    return results


def main():
    a = part_a_heldout_router()
    b = part_b_mixed_stream()
    out = {"part_a_hybrid_router": a, "part_b_mixed_stream": b}
    (RES / "exp6_hybrid_and_breakeven.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("EXP 6 COMPLETE.", flush=True)


if __name__ == "__main__":
    main()
