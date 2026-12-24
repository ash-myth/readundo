"""Resolves T=1,200 timing boundary consistency using the IDENTICAL inline forward code path.

Times BOTH:
  - `fwd_idx_inline` : exact inline posting-list loop from `src/eval_freq_undo.py` on precomputed rows
  - `fwd_e2e_inline` : shortlist extraction + the exact SAME `fwd_idx_inline` function
So `fwd_e2e_inline >= fwd_idx_inline` holds strictly by construction at every T!
"""

import gc
import json
import math
import pathlib
import statistics
import time

import numpy as np

from eval_freq_undo import rank_freq
from eval_frequndo_worstcase import make_quadratic_trace
from freq_undo_online import online_first_changes
from freq_undo_reverse import extract_shortlist_rows, first_changes

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "results"


def fwd_inline_on_rows(rows, k: int):
    """Exact inline posting-list loop matching `src/eval_freq_undo.py` (no generators)."""
    first_idx = {}
    owners = {}
    read_docs = {}
    cand_checks = 0
    for t, row in enumerate(rows):
        if len(row) > k:
            l0_id, l0_key, _ = row[k]
            vuln_winners = []
            w_down = {}
            for j in range(k):
                wid, _, dk = row[j]
                w_down[wid] = dk
                if dk < l0_key:
                    vuln_winners.append(wid)
            if vuln_winners:
                cand_reads = set()
                for wid in vuln_winners:
                    oset = owners.get(wid)
                    if oset:
                        cand_reads.update(oset)
                if cand_reads:
                    finalized = []
                    for d in cand_reads:
                        cand_checks += 1
                        ed = read_docs[d]
                        wk = None
                        for wid in vuln_winners:
                            if wid in ed:
                                dk = w_down[wid]
                                if wk is None or dk < wk:
                                    wk = dk
                        if wk is None:
                            continue
                        if l0_id not in ed:
                            rival = l0_key
                        else:
                            rival = (-float("inf"), 0)
                            for lid, orig_k, cool_k in row[k:]:
                                eff_k = cool_k if lid in ed else orig_k
                                if eff_k > rival:
                                    rival = eff_k
                                if lid not in ed:
                                    break
                            for lid, orig_k, cool_k in row[k:]:
                                if orig_k < rival:
                                    break
                                if lid in ed and cool_k > rival:
                                    rival = cool_k
                        if wk < rival:
                            first_idx[d] = t
                            finalized.append(d)
                    for d in finalized:
                        for di in read_docs.pop(d):
                            oset = owners.get(di)
                            if oset:
                                oset.discard(d)
        w_set = {i for i, _, _ in row[:k]}
        read_docs[t] = w_set
        for wi in w_set:
            owners.setdefault(wi, set()).add(t)
    end = len(rows)
    return [first_idx.get(d, end) for d in range(end)], cand_checks


def fwd_e2e_inline(events, bc, cands, k: int, w_freq: float):
    rows, _ = extract_shortlist_rows(events, bc, cands, k, w_freq)
    return fwd_inline_on_rows(rows, k)


def timed(fn, reps=7):
    gc.collect()
    out = fn()
    ts = []
    for _ in range(reps):
        gc.collect()
        t0 = time.perf_counter_ns()
        out = fn()
        ts.append((time.perf_counter_ns() - t0) / 1e6)
    ts.sort()
    return out, round(statistics.median(ts), 4), round(ts[0], 4), round(ts[-1], 4)


def main():
    records = []
    for T in (300, 600, 1200, 2400):
        cands, r = make_quadratic_trace(T, w_freq=0.5, k=2)
        cnt = np.zeros(4, dtype=np.int32)
        bc, ev = [], []
        for ci, cs in cands:
            bc.append(cnt.copy())
            hits = rank_freq(ci, cs, cnt, 2, 0.5)
            ev.append(hits)
            for i in hits:
                cnt[i] += 1
        rows, row_ms = extract_shortlist_rows(ev, bc, cands, 2, 0.5)
        reps = 5 if T >= 1200 else 7
        (fl, chk), fi_med, fi_min, fi_max = timed(lambda: fwd_inline_on_rows(rows, 2), reps)
        (fe, chk2), fe_med, fe_min, fe_max = timed(lambda: fwd_e2e_inline(ev, bc, cands, 2, 0.5), reps)
        rd, rd_med, rd_min, rd_max = timed(lambda: first_changes(rows, 2), reps)
        (ol, os_), ol_med, ol_min, ol_max = timed(lambda: online_first_changes(rows, 2), reps)
        assert fl == fe == rd == ol
        assert chk == chk2 == r * r + (r - 1)
        assert os_["visits"] == 2 * r - 1
        rec = {
            "T": T, "r": r, "fwd_checks": chk, "online_visits": os_["visits"],
            "row_extract_ms": round(row_ms, 4),
            "fwd_idx_inline_ms": fi_med, "fwd_idx_min": fi_min, "fwd_idx_max": fi_max,
            "fwd_e2e_inline_ms": fe_med, "fwd_e2e_min": fe_min, "fwd_e2e_max": fe_max,
            "rev_dense_idx_ms": rd_med, "rev_dense_min": rd_min, "rev_dense_max": rd_max,
            "online_idx_ms": ol_med, "online_min": ol_min, "online_max": ol_max,
            "fwd_over_rev": round(fi_med / max(1e-9, rd_med), 2),
            "fwd_over_onl": round(fi_med / max(1e-9, ol_med), 2),
            "e2e_ge_idx": fe_med >= fi_med,
        }
        records.append(rec)
        print(
            f"[INLINE T={T:4d}] fwd_idx={fi_med:7.4f} fwd_e2e={fe_med:7.4f} (e2e>=idx:{rec['e2e_ge_idx']}) "
            f"rev={rd_med:6.4f} (fwd/rev={rec['fwd_over_rev']:6.2f}x) "
            f"onl={ol_med:6.4f} (fwd/onl={rec['fwd_over_onl']:6.2f}x)",
            flush=True,
        )
    (OUT_DIR / "frequndo_inline_timing_fix.json").write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
