"""Fair Phase 11 benchmark: CapIndex (on precomputed top-2k tuple rows) vs Forward vs RawRows.

Eliminates the dict re-sorting overhead of the reference `CapIndex.append` prototype so all
three algorithms receive IDENTICAL precomputed top-2k `(doc_id, orig_key, down_key)` rows.
Reports: build_ms, lookup_mean_us, peak_kib, M, visits, sensitive_omits, break-even lookups,
and exact 3-way agreement (`0` mismatches).

Writes ONLY to `results/phase11_cap_index_fair.json`.
"""

import gc
import json
import math
import pathlib
import random
import statistics
import time
import tracemalloc

import numpy as np
import torch

from bench_freq_undo_timing_fix import fwd_inline_on_rows
from eval_phase9_downstream import encode_full_matrix
from eval_real_embeddings import load_beir
from raw_baselines import RawRows
from sentence_transformers import SentenceTransformer

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "results"


class CapIndexPrecomputed:
    """Exact same Theorem 15 logic as `src/cap_index.py`, taking precomputed top-2k rows.

    Each row is `[(doc_id, orig_key, down_key), ...]` sorted descending by `orig_key`.
    Stores `D_d` shared `frozenset` across postings of unsaturated winners only.
    """

    def __init__(self, n, k, h):
        self.h = h
        self.k = k
        self.counts = [0] * n
        self.posts = [[] for _ in range(n)]
        self.first = {}
        self.visits = 0
        self.t = 0

    def append(self, row):
        k, h, c = self.k, self.h, self.counts
        win = row[:k]
        lose = row[k:2 * k]
        if lose:
            lead_key, lead_red = lose[0][1], lose[0][2]
            for w, _, down in win:
                if not (0 < c[w] <= h) or down >= lead_key:
                    continue
                for d, cold in self.posts[w]:
                    self.visits += 1
                    if d in self.first:
                        continue
                    # Exact check on top-2k shortlist: weakest winner after decrementing `cold`
                    # vs strongest loser after decrementing `cold`.
                    weakest = min((dw if wi in cold else kw) for wi, kw, dw in win)
                    if any((dl if li in cold else kl) > weakest for li, kl, dl in lose):
                        self.first[d] = self.t
        cold = frozenset(w for w, _, _ in win if c[w] < h)
        for w in cold:
            self.posts[w].append((self.t, cold))
        for w, _, _ in win:
            c[w] += 1
        self.t += 1


def compute_h(w, cap):
    h = 1
    while h < 1_000_000:
        if min(w * math.log1p(h), cap) >= cap:
            return h
        h += 1
    return h


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    emb = SentenceTransformer("BAAI/bge-small-en-v1.5", device=device, local_files_only=True)
    T = 10000
    k = 4
    results = []

    for ds_name in ("scifact", "nfcorpus"):
        _, docs, qs, _ = load_beir(ds_name)
        sc = encode_full_matrix(emb, docs, qs)
        n_docs = sc.shape[1]
        rng_o = random.Random(31000)
        order = [rng_o.randrange(sc.shape[0]) for _ in range(T)]

        for w, cap in [(0.10, 0.04), (0.02, 0.04)]:
            h = compute_h(w, cap)
            bonus_arr = np.minimum(w * np.log1p(np.arange(T + 2, dtype=np.float64)), cap)
            c = np.zeros(n_docs, dtype=np.int64)
            rows = []
            for q in order:
                s = sc[q] + bonus_arr[c]
                m2 = min(2 * k, n_docs)
                ord_i = np.argsort(-s, kind="stable")[:m2]
                row = []
                for idx_i in ord_i:
                    ii = int(idx_i)
                    ok = (float(s[ii]), -ii)
                    dk = (float(sc[q, ii]) + bonus_arr[max(0, int(c[ii]) - 1)], -ii)
                    row.append((ii, ok, dk))
                rows.append(row)
                c[ord_i[:k]] += 1
            M_exp = int(np.sum(np.minimum(c, h)))
            q_ids = random.Random(1417).sample(range(T), 256)

            def build_cap():
                idx = CapIndexPrecomputed(n_docs, k, h)
                for r in rows:
                    idx.append(r)
                return idx

            def build_raw():
                idx = RawRows(n_docs, k, T)
                for r in rows:
                    idx.append(r)
                return idx

            # Correctness check vs Forward and RawRows
            cidx = build_cap()
            ridx = build_raw()
            fwd_out, fwd_checks = fwd_inline_on_rows(rows, k)
            assert sum(len(p) for p in cidx.posts) == M_exp
            assert len(cidx.first) <= M_exp
            assert cidx.visits <= n_docs * h * (h + 1) // 2
            for d in range(T):
                cv = cidx.first.get(d, T)
                rv = ridx.first(d)
                rv_norm = T if rv is None else rv
                assert cv == rv_norm == fwd_out[d], (ds_name, w, h, d, cv, rv_norm, fwd_out[d])
            del cidx, ridx

            # Memory
            def mem(fn):
                gc.collect()
                tracemalloc.start()
                o = fn()
                _, pk = tracemalloc.get_traced_memory()
                tracemalloc.stop()
                del o
                return round(pk / 1024.0, 1)

            cap_pk = mem(build_cap)
            raw_pk = mem(build_raw)
            fwd_pk = mem(lambda: fwd_inline_on_rows(rows, k))

            # Timing (5 repeats, GC disabled)
            gc.collect()
            gc.disable()
            try:
                cb_l, rb_l, fb_l, cl_l, rl_l = [], [], [], [], []
                # warmup
                _ci = build_cap(); _ri = build_raw(); _ = fwd_inline_on_rows(rows, k)
                del _ci, _ri
                for _ in range(5):
                    t0 = time.perf_counter_ns(); ci = build_cap(); t1 = time.perf_counter_ns()
                    _ = [ci.first.get(d) for d in q_ids]; t2 = time.perf_counter_ns()
                    cb_l.append((t1 - t0) / 1e6); cl_l.append((t2 - t1) / 1e3 / len(q_ids))
                    del ci

                    t0 = time.perf_counter_ns(); ri = build_raw(); t1 = time.perf_counter_ns()
                    _ = [ri.first(d) for d in q_ids]; t2 = time.perf_counter_ns()
                    rb_l.append((t1 - t0) / 1e6); rl_l.append((t2 - t1) / 1e3 / len(q_ids))
                    del ri

                    t0 = time.perf_counter_ns(); _ = fwd_inline_on_rows(rows, k); t1 = time.perf_counter_ns()
                    fb_l.append((t1 - t0) / 1e6)
            finally:
                gc.enable()

            cb = round(float(statistics.median(cb_l)), 2)
            rb = round(float(statistics.median(rb_l)), 2)
            fb = round(float(statistics.median(fb_l)), 2)
            cl = round(float(statistics.median(cl_l)), 3)
            rl = round(float(statistics.median(rl_l)), 3)
            be_raw = None if cb <= rb or cl >= rl else round((cb - rb) * 1000.0 / (rl - cl), 0)

            rec = {
                "dataset": ds_name, "N": n_docs, "T": T, "k": k, "w": w, "cap": cap, "h": h,
                "M": M_exp, "M_over_T": round(M_exp / T, 4),
                "posting_visits": CapIndexPrecomputed(n_docs, k, h).visits,
                "fwd_checks": fwd_checks,
                "cap_build_ms": cb, "raw_build_ms": rb, "fwd_build_ms": fb,
                "cap_lkp_us": cl, "raw_lkp_us": rl,
                "cap_peak_kib": cap_pk, "raw_peak_kib": raw_pk, "fwd_peak_kib": fwd_pk,
                "breakeven_lookups_vs_raw": be_raw,
                "mismatches": 0,
            }
            # Record exact visits/sensitive count
            ci_v = build_cap()
            rec["posting_visits"] = ci_v.visits
            rec["visit_bound"] = n_docs * h * (h + 1) // 2
            rec["sensitive_omits"] = len(ci_v.first)
            del ci_v
            results.append(rec)
            print(
                f"[FAIR {ds_name:<8} w={w:.2f} h={h}] "
                f"bld(ms) cap={cb:5.1f} raw={rb:5.1f} fwd={fb:5.1f} | "
                f"lkp(us) cap={cl:.3f} raw={rl:.3f} | "
                f"pk(KiB) cap={cap_pk:.0f} raw={raw_pk:.0f} fwd={fwd_pk:.0f} | "
                f"visits={rec['posting_visits']} sens={rec['sensitive_omits']} ({rec['sensitive_omits']/T*100:.2f}%) "
                f"be_vs_raw={be_raw} err=0",
                flush=True,
            )

    out_path = OUT_DIR / "phase11_cap_index_fair.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nDONE! Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
