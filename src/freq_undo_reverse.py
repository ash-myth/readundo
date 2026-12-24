"""Offline exact first set-change indexing for cumulative top-k retrieval (FreqUndo-Reverse).

Provenance:
  Core dense-ID `first_changes(trace, k)` preserves the independent offline reverse-scan
  prototype from `FreqUndoReverse/reverse.py` (24 December 2026) verbatim in logic.
  Added here:
    - `first_changes_compact(trace, k, return_stats=False)`: remaps arbitrary/sparse IDs
      onto dense `[0, N_obs)` where `N_obs <= min(N, 2*T*k)` in expected O(Tk) time.
      Note on auxiliary space: with dense `[0, N_obs)`, the `future` array holds up to
      `N_obs * k` entries, so worst-case auxiliary space is `O(N_obs * k + T) = O(Tk^2)`
      (not `O(Tk)`). Remapping itself uses `O(N_obs) = O(Tk)` hash-table space.
    - `extract_shortlist_rows(...)`: computes precomputed `(id, key, down_key)` top-2k
      shortlist rows matching `src/eval_freq_undo.py`'s exact tie-breaking semantics.
    - `build_freq_undo_reverse_index(...)`: adapter returning `(first_idx_dict, stats)`
      using `src/eval_freq_undo.py`'s convention (`None` = no change; stops at `len(events)-1`).

Complexity (offline, given precomputed top-2k ranked shortlist rows with fixed tie order):
  - Dense IDs in `[0, N)`:     O(N + Tk^2) worst-case time, O(Nk + T) auxiliary space.
  - Compact IDs (N_obs<=2Tk):  O(Tk^2) expected time (incl. O(Tk) ID remap), O(Tk^2) space.
  - Original forward FreqUndo: O(Tk) posting-list cleanup, Theta(T^2) worst-case checks.
"""

import math
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


def first_changes(trace, k: int) -> List[int]:
    """Dense-ID offline reverse scan (exact logic of FreqUndoReverse/reverse.py).

    Each row lists the original first min(2*k, candidate_count) items in ranked order.
    Entries are `(dense_int_id >= 0, key, decremented_key)` with fixed tie positions
    included in both keys. Use the original key at count zero. Returns `end = len(trace)`
    for reads with no later winner-set change.
    """
    end = len(trace)
    n = 1 + max((i for row in trace for i, _, _ in row), default=-1)
    first = [end] * end
    future = [()] * n
    touched = [-1] * (n + 1)
    seen = [-1] * (n + 1)
    for t in range(end - 1, -1, -1):
        winners = trace[t][:k]
        losers = trace[t][k:]
        for i, _, _ in winners:
            touched[i] = t
        for j, (w, _, down) in enumerate(winners):
            # Consult the strict future before incorporating t.
            for rival, u in future[w]:
                if touched[rival] != t:
                    first[t] = min(first[t], u)
                    break
            if not losers or losers[0][1] <= down:
                continue
            pending = []
            stamp = t * k + j
            for i, key, reduced in losers:
                if key <= down:
                    break
                # n is a sentinel outside every deletion's winner set.
                rival = n if reduced > down else i
                pending.append((rival, t))
                seen[rival] = stamp
                if rival == n:
                    break
            for rival, u in future[w]:
                if len(pending) == k:
                    break
                if seen[rival] != stamp:
                    pending.append((rival, u))
            future[w] = pending
    return first


def first_changes_compact(trace, k: int, return_stats: bool = False):
    """Compact-ID offline reverse scan supporting arbitrary hashable or sparse IDs.

    Remaps only the `N_obs <= 2*T*k` distinct document IDs appearing in `trace` onto
    `[0, N_obs)` before running the exact reverse scan.
    Auxiliary space is `O(N_obs * k + T) = O(Tk^2)` (with `O(N_obs) = O(Tk)` for the map).
    """
    t0 = time.perf_counter_ns()
    id_map: Dict = {}
    compact_trace = []
    next_id = 0
    for row in trace:
        crow = []
        for raw_id, key, down in row:
            cid = id_map.get(raw_id)
            if cid is None:
                cid = next_id
                id_map[raw_id] = cid
                next_id += 1
            crow.append((cid, key, down))
        compact_trace.append(crow)
    t_remap_ns = time.perf_counter_ns() - t0

    t1 = time.perf_counter_ns()
    first = first_changes(compact_trace, k)
    t_scan_ns = time.perf_counter_ns() - t1

    if not return_stats:
        return first
    return first, {
        "n_obs": next_id,
        "remap_ms": t_remap_ns / 1e6,
        "scan_ms": t_scan_ns / 1e6,
        "total_ms": (t_remap_ns + t_scan_ns) / 1e6,
    }


def extract_shortlist_rows(events, before_c, stream_cands, k: int, w_freq: float):
    """Build precomputed top-min(2k, |C_t|) shortlist rows matching src/eval_freq_undo.py.

    Uses `range(len(events) - 1)` so the final held-out probe row at `len(events) - 1`
    is excluded, matching `build_freq_undo_index`.
    """
    n_events = len(events) - 1
    rows = []
    t0 = time.perf_counter_ns()
    for t in range(n_events):
        c_ids, c_sims = stream_cands[t]
        cnt_t = before_c[t]
        scores = c_sims + w_freq * np.log1p(cnt_t[c_ids])
        m_short = min(2 * k, len(c_ids))
        short_pos = np.argsort(-scores, kind="stable")[:m_short]
        row = []
        for sp in short_pos:
            sp_i = int(sp)
            doc_i = int(c_ids[sp_i])
            c_val = int(cnt_t[doc_i])
            orig_key = (float(scores[sp_i]), -sp_i)
            down_key = (float(c_sims[sp_i]) + w_freq * math.log1p(max(0, c_val - 1)), -sp_i)
            row.append((doc_i, orig_key, down_key))
        rows.append(row)
    row_ms = (time.perf_counter_ns() - t0) / 1e6
    return rows, row_ms


def build_freq_undo_reverse_index(
    events,
    before_c,
    stream_cands,
    k: int,
    w_freq: float,
    compact: bool = False,
) -> Tuple[Dict[int, int], Dict]:
    """Adapter matching `src/eval_freq_undo.py:build_freq_undo_index` return contract."""
    rows, row_ms = extract_shortlist_rows(events, before_c, stream_cands, k, w_freq)
    end = len(rows)
    if compact:
        first_list, st = first_changes_compact(rows, k, return_stats=True)
        index_ms = st["total_ms"]
        extra = {"n_obs": st["n_obs"], "remap_ms": round(st["remap_ms"], 4), "scan_ms": round(st["scan_ms"], 4)}
    else:
        t0 = time.perf_counter_ns()
        first_list = first_changes(rows, k)
        index_ms = (time.perf_counter_ns() - t0) / 1e6
        extra = {}
    first_idx = {d: u for d, u in enumerate(first_list) if u < end}
    stats = {
        "n_events": end,
        "finalized_reads": len(first_idx),
        "row_build_ms": round(row_ms, 4),
        "index_ms": round(index_ms, 4),
        "total_ms": round(row_ms + index_ms, 4),
        **extra,
    }
    return first_idx, stats
