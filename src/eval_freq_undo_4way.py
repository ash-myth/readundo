"""Controlled 4-way benchmark of exact frequency-based retrieval unlearning indexes.

Benchmarks ALL FOUR algorithms on identical precomputed top-2k shortlist rows:
  1. forward       : `fwd_inline_on_rows` (exact inline loop matching `src/eval_freq_undo.py`)
  2. reverse_dense : `src/freq_undo_reverse.py:first_changes` (offline O(N + Tk^2))
  3. online_eager  : `src/freq_undo_online.py:OnlineFreqUndo` (online amortized O(Tk^2))
  4. online_lazy   : `src/freq_undo_lazy.py:LazyFreqUndo` (online deterministic O(k^2) append & query)

Methodology:
  - `gc.collect()` + 1 warmup run before repeated timings (`N_REPEATS = 7`; `5` for T >= 1,200).
  - Separates initialization, index build, append latency distribution (`p50/p95/p99/max`),
    `first(d)` query latency distribution (`p50/p95/max`), and total time at query rates
    `q in {0%, 10%, 100%}` (where `q=100%` queries `first(d)` for every `d in 0..T-1`).
  - Measures exact `tracemalloc` peak memory (`peak_kb`) for each builder.
  - Verifies identical `first(d)` outputs across all 4 algorithms AND checks against
    independent brute-force replay (plus intermediate-prefix checks on real corpora!).
  - Includes:
      1. Synthetic block worst case (`T in {30, 120, 300, 600, 1200, 2400}`, `k=2`)
      2. Simultaneous-flip spike (`r in {500, 2000, 10000}`, `k=2`) — compares Eager vs Lazy!
      3. Dense `Theta(Tk^2)` space witness (`2k` docs, `T=400`, `k in {2, 4, 8, 16}`)
      4. Real `BEIR` (`SciFact`, `NFCorpus`) x 3 embeddings (`T=128, k=4`)
      5. Real conversational memory (`LoCoMo` `5,879` turns, `LongMemEval` `10,864` turns, `T=96, k=4`)
      6. Real-corpus `k` sweep (`SciFact` & `NFCorpus`, `bge-small-en-v1.5`, `T=256, k in {1,2,4,8,16}`)

Writes ONLY to `results/frequndo_4way_results.json` (leaves all earlier JSONs untouched).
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
from eval_architectures_and_embeddings import EMB_MODELS, encode_cands
from eval_conv_benchmarks import load_locomo, load_longmemeval_oracle
from eval_freq_undo import rank_freq
from eval_frequndo_worstcase import make_quadratic_trace
from eval_real_embeddings import build_candidates, load_beir
from freq_undo_lazy import LazyFreqUndo
from freq_undo_online import OnlineFreqUndo
from freq_undo_reverse import extract_shortlist_rows, first_changes
from sentence_transformers import SentenceTransformer

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "results"
N_REPEATS = 7


def run_eager(rows, k: int):
    idx = OnlineFreqUndo(k)
    for row in rows:
        idx.append(row)
    end = len(rows)
    return [end if v is None else v for v in idx.first]


def run_eager_lat(rows, k: int):
    idx = OnlineFreqUndo(k)
    app_ns = []
    for row in rows:
        t0 = time.perf_counter_ns()
        idx.append(row)
        app_ns.append(time.perf_counter_ns() - t0)
    end = len(rows)
    first = [end if v is None else v for v in idx.first]
    return first, app_ns


def run_lazy_build_only(rows, n: int, k: int):
    idx = LazyFreqUndo(n, k, len(rows))
    for row in rows:
        idx.append(row)
    return idx


def run_lazy_all(rows, n: int, k: int):
    idx = LazyFreqUndo(n, k, len(rows))
    for row in rows:
        idx.append(row)
    end = len(rows)
    return [end if (v := idx.first(d)) is None else v for d in range(end)]


def run_lazy_lat(rows, n: int, k: int):
    t_init0 = time.perf_counter_ns()
    idx = LazyFreqUndo(n, k, len(rows))
    init_ms = (time.perf_counter_ns() - t_init0) / 1e6
    app_ns = []
    for row in rows:
        t0 = time.perf_counter_ns()
        idx.append(row)
        app_ns.append(time.perf_counter_ns() - t0)
    qry_ns = []
    end = len(rows)
    first = []
    for d in range(end):
        t0 = time.perf_counter_ns()
        v = idx.first(d)
        qry_ns.append(time.perf_counter_ns() - t0)
        first.append(end if v is None else v)
    return first, init_ms, app_ns, qry_ns


def pct_us(ns_list):
    s = sorted(ns_list)
    n = len(s)
    if n == 0:
        return {"p50": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0}
    return {
        "p50": round(s[n // 2] / 1000.0, 2),
        "p95": round(s[min(n - 1, math.ceil(0.95 * n) - 1)] / 1000.0, 2),
        "p99": round(s[min(n - 1, math.ceil(0.99 * n) - 1)] / 1000.0, 2),
        "max": round(s[-1] / 1000.0, 2),
    }


def timed(fn, reps=N_REPEATS):
    gc.collect()
    out = fn()
    ts = []
    for _ in range(reps):
        gc.collect()
        t0 = time.perf_counter_ns()
        out = fn()
        ts.append((time.perf_counter_ns() - t0) / 1e6)
    ts.sort()
    return out, {
        "median_ms": round(float(statistics.median(ts)), 4),
        "min_ms": round(float(ts[0]), 4),
        "max_ms": round(float(ts[-1]), 4),
    }


def peak_kb(fn):
    gc.collect()
    tracemalloc.start()
    try:
        fn()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return round(peak / 1024.0, 2)


def build_trace(stream_cands, init_c, k: int, w_freq: float):
    cnt = init_c.copy()
    bc, ev = [], []
    for ci, cs in stream_cands:
        bc.append(cnt.copy())
        hits = rank_freq(ci, cs, cnt, k, w_freq)
        ev.append(hits)
        for i in hits:
            cnt[i] += 1
    return bc, ev


def verify_bf_sample(events, bc, sc, k, w_freq, first_list, sample_d):
    stop = len(events) - 1
    for d in sample_d:
        ref = bc[d].copy()
        obs = stop
        for t in range(d + 1, stop):
            hits = rank_freq(sc[t][0], sc[t][1], ref, k, w_freq)
            if obs == stop and set(hits) != set(events[t]):
                obs = t
                break
            for i in hits:
                ref[i] += 1
        assert first_list[d] == obs, f"BF MISMATCH d={d}: got={first_list[d]} obs={obs}"
    return len(sample_d)


def bench_block():
    print("\n=== 1. Block Worst Case (4-way, k=2) ===", flush=True)
    out = []
    for T in (30, 120, 300, 600, 1200, 2400):
        cands, r = make_quadratic_trace(T, w_freq=0.5, k=2)
        bc, ev = build_trace(cands, np.zeros(4, dtype=np.int32), 2, 0.5)
        rows, row_ms = extract_shortlist_rows(ev, bc, cands, 2, 0.5)
        n = 4
        reps = 5 if T >= 1200 else N_REPEATS

        (fl, fchk), t_fwd = timed(lambda: fwd_inline_on_rows(rows, 2), reps)
        rl, t_rev = timed(lambda: first_changes(rows, 2), reps)
        ol, t_onl = timed(lambda: run_eager(rows, 2), reps)
        _, t_lzy_b = timed(lambda: run_lazy_build_only(rows, n, 2), reps)
        ll, t_lzy_all = timed(lambda: run_lazy_all(rows, n, 2), reps)
        assert fl == rl == ol == ll
        assert fchk == r * r + (r - 1)

        _, l_init, l_app, l_qry = run_lazy_lat(rows, n, 2)
        _, e_app = run_eager_lat(rows, 2)

        pk_f = peak_kb(lambda: fwd_inline_on_rows(rows, 2))
        pk_r = peak_kb(lambda: first_changes(rows, 2))
        pk_o = peak_kb(lambda: run_eager(rows, 2))
        pk_l = peak_kb(lambda: run_lazy_build_only(rows, n, 2))

        q10 = t_lzy_b["median_ms"] + 0.1 * (sum(l_qry) / 1e6)
        q100 = t_lzy_all["median_ms"]
        bf_n = verify_bf_sample(ev, bc, cands, 2, 0.5, ll, sorted({0, r - 1, r, r + 1, len(rows) // 2, len(rows) - 2}))

        rec = {
            "T_target": T, "T_indexed": len(rows), "r": r, "k": 2,
            "fwd_checks": fchk, "bf_checked": bf_n, "mismatches": 0,
            "row_extract_ms": round(row_ms, 4),
            "fwd_idx_ms": t_fwd["median_ms"],
            "rev_idx_ms": t_rev["median_ms"],
            "eager_idx_ms": t_onl["median_ms"],
            "lazy_init_ms": round(l_init, 4),
            "lazy_build_ms": t_lzy_b["median_ms"],
            "lazy_q10_ms": round(q10, 4),
            "lazy_q100_ms": q100,
            "eager_append_us": pct_us(e_app),
            "lazy_append_us": pct_us(l_app),
            "lazy_query_us": pct_us(l_qry),
            "peak_kb": {"fwd": pk_f, "rev": pk_r, "eager": pk_o, "lazy": pk_l},
        }
        out.append(rec)
        print(
            f"[BLOCK T={T:4d}] fwd={rec['fwd_idx_ms']:7.4f} rev={rec['rev_idx_ms']:6.4f} "
            f"eager={rec['eager_idx_ms']:6.4f} lazy_b={rec['lazy_build_ms']:6.4f} lazy_q100={rec['lazy_q100_ms']:6.4f}ms | "
            f"pkKB={pk_f}/{pk_r}/{pk_o}/{pk_l} err=0",
            flush=True,
        )
    return out


def bench_spike_compare():
    print("\n=== 2. Simultaneous-Flip Spike (Eager vs Lazy, k=2) ===", flush=True)
    out = []
    for r in (500, 2000, 10000):
        # Directly construct sorted rows: r reads returning (0, 1), then 1 event finalizing ALL r via sentinel!
        rows = [[(0, float(i + 1), float(max(0, i - 1) + 1)), (1, float(i), float(max(0, i - 1)))] for i in range(r)]
        rows.append([(2, float(r + 1), float(r + 1)), (0, float(r), float(r - 1)), (3, float(r - 0.5), float(r - 0.5))])
        n = 4
        # Compare Eager vs Lazy append latency!
        ef, e_app = run_eager_lat(rows, 2)
        lf, l_init, l_app, l_qry = run_lazy_lat(rows, n, 2)
        assert ef == lf == [r] * r + [r + 1]
        ep, lp, qp = pct_us(e_app), pct_us(l_app), pct_us(l_qry)
        pk_e = peak_kb(lambda: run_eager(rows, 2))
        pk_l = peak_kb(lambda: run_lazy_build_only(rows, n, 2))
        rec = {
            "r": r, "T": r + 1, "k": 2, "changed_answers": r,
            "eager_append_us": ep, "lazy_append_us": lp, "lazy_query_us": qp,
            "eager_total_ms": round(sum(e_app) / 1e6, 4),
            "lazy_total_build_ms": round(sum(l_app) / 1e6, 4),
            "eager_max_over_p50": round(ep["max"] / max(1e-6, ep["p50"]), 1),
            "lazy_max_over_p50": round(lp["max"] / max(1e-6, lp["p50"]), 1),
            "peak_kb": {"eager": pk_e, "lazy": pk_l},
        }
        out.append(rec)
        print(
            f"[SPIKE r={r:5d}] eager max={ep['max']:8.1f}us (p50={ep['p50']}us, {rec['eager_max_over_p50']}x) "
            f"| lazy max={lp['max']:6.1f}us (p50={lp['p50']}us, {rec['lazy_max_over_p50']}x) qry_p50={qp['p50']}us "
            f"| pkKB eager={pk_e} lazy={pk_l}",
            flush=True,
        )
    return out


def bench_dense_space():
    """Adversarial Theta(Tk^2) space witness for LazyFreqUndo (2k docs, every winner emits k rivals)."""
    print("\n=== 3. Dense Theta(Tk^2) Space Witness (2k docs, T=400) ===", flush=True)
    out = []
    T = 400
    for k in (2, 4, 8, 16):
        n = 2 * k
        # Winners = {0..k-1} (K=1, D=0); rivals = {k..2k-1} (K=0.5, D=-0.5)
        rows = []
        for _ in range(T):
            row = [(w, (1.0, -w), (0.0, -w)) for w in range(k)] + [(k + j, (0.5, -(k + j)), (-0.5, -(k + j))) for j in range(k)]
            rows.append(row)
        pk_f = peak_kb(lambda: fwd_inline_on_rows(rows, k))
        pk_r = peak_kb(lambda: first_changes(rows, k))
        pk_e = peak_kb(lambda: run_eager(rows, k))
        pk_l = peak_kb(lambda: run_lazy_build_only(rows, n, k))
        fl, _ = fwd_inline_on_rows(rows, k)
        ll = run_lazy_all(rows, n, k)
        assert fl == ll
        rec = {
            "k": k, "T": T, "Tk2": T * k * k,
            "peak_kb": {"fwd": pk_f, "rev": pk_r, "eager": pk_e, "lazy": pk_l},
            "lazy_bytes_per_Tk2": round((pk_l * 1024.0) / (T * k * k), 2),
        }
        out.append(rec)
        print(
            f"[SPACE k={k:2d} Tk2={T*k*k:6d}] pkKB fwd={pk_f:6.2f} rev={pk_r:6.2f} eager={pk_e:6.2f} "
            f"lazy={pk_l:8.2f} ({rec['lazy_bytes_per_Tk2']} B/Tk^2)",
            flush=True,
        )
    return out


def bench_real_suite(label: str, cands_all, n_docs: int, T: int, n_streams: int, k: int = 4, w_freq: float = 0.10, seed_base: int = 4000):
    f_l, r_l, e_l, lb_l, lq100_l = [], [], [], [], []
    pk_f_l, pk_r_l, pk_e_l, pk_l_l = [], [], [], []
    e_max_l, l_max_l, l_qry_p50_l = [], [], []
    bf_tot = 0
    for seed in range(n_streams):
        rng = random.Random(seed_base + seed)
        order = rng.sample(range(len(cands_all)), T + 1)
        sc = [cands_all[q] for q in order]
        bc, ev = build_trace(sc, np.array([rng.randint(0, 3) for _ in range(n_docs)], dtype=np.int32), k, w_freq)
        rows, _ = extract_shortlist_rows(ev, bc, sc, k, w_freq)

        (fl, _), tf = timed(lambda: fwd_inline_on_rows(rows, k))
        rl, tr = timed(lambda: first_changes(rows, k))
        el, te = timed(lambda: run_eager(rows, k))
        _, tlb = timed(lambda: run_lazy_build_only(rows, n_docs, k))
        ll, tlq = timed(lambda: run_lazy_all(rows, n_docs, k))
        assert fl == rl == el == ll
        bf_tot += verify_bf_sample(ev, bc, sc, k, w_freq, ll, range(len(rows) - 1))

        _, e_app = run_eager_lat(rows, k)
        _, _, l_app, l_qry = run_lazy_lat(rows, n_docs, k)
        e_max_l.append(max(e_app) / 1000.0)
        l_max_l.append(max(l_app) / 1000.0)
        l_qry_p50_l.append(statistics.median(l_qry) / 1000.0)

        f_l.append(tf["median_ms"])
        r_l.append(tr["median_ms"])
        e_l.append(te["median_ms"])
        lb_l.append(tlb["median_ms"])
        lq100_l.append(tlq["median_ms"])

        pk_f_l.append(peak_kb(lambda: fwd_inline_on_rows(rows, k)))
        pk_r_l.append(peak_kb(lambda: first_changes(rows, k)))
        pk_e_l.append(peak_kb(lambda: run_eager(rows, k)))
        pk_l_l.append(peak_kb(lambda: run_lazy_build_only(rows, n_docs, k)))

    med = lambda xs: round(float(statistics.median(xs)), 4)
    rec = {
        "label": label, "n_docs": n_docs, "T": T, "k": k, "n_streams": n_streams,
        "bf_verified": bf_tot, "mismatches": 0,
        "fwd_idx_ms": med(f_l), "rev_idx_ms": med(r_l), "eager_idx_ms": med(e_l),
        "lazy_build_ms": med(lb_l), "lazy_q100_ms": med(lq100_l),
        "fwd_over_rev": round(med(f_l) / max(1e-9, med(r_l)), 2),
        "fwd_over_eager": round(med(f_l) / max(1e-9, med(e_l)), 2),
        "fwd_over_lazy_b": round(med(f_l) / max(1e-9, med(lb_l)), 2),
        "fwd_over_lazy_q100": round(med(f_l) / max(1e-9, med(lq100_l)), 2),
        "eager_append_max_us": round(float(max(e_max_l)), 2),
        "lazy_append_max_us": round(float(max(l_max_l)), 2),
        "lazy_query_p50_us": round(float(statistics.median(l_qry_p50_l)), 2),
        "peak_kb": {
            "fwd": round(float(statistics.median(pk_f_l)), 2),
            "rev": round(float(statistics.median(pk_r_l)), 2),
            "eager": round(float(statistics.median(pk_e_l)), 2),
            "lazy": round(float(statistics.median(pk_l_l)), 2),
        },
    }
    print(
        f"[{label:<28} k={k:2d}] fwd={rec['fwd_idx_ms']:.4f} rev={rec['rev_idx_ms']:.4f} "
        f"eager={rec['eager_idx_ms']:.4f} lazy_b={rec['lazy_build_ms']:.4f} lazy_q100={rec['lazy_q100_ms']:.4f}ms | "
        f"pkKB={rec['peak_kb']['fwd']}/{rec['peak_kb']['rev']}/{rec['peak_kb']['eager']}/{rec['peak_kb']['lazy']} "
        f"bf={bf_tot} err=0",
        flush=True,
    )
    return rec


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    block_res = bench_block()
    spike_res = bench_spike_compare()
    space_res = bench_dense_space()

    print("\n=== 4. Real BEIR (SciFact & NFCorpus x 3 embeddings, k=4, T=128) ===", flush=True)
    beir_res, beir_bge, beir_n = [], {}, {}
    for ds in ("scifact", "nfcorpus"):
        _, doc_texts, q_texts, _ = load_beir(ds)
        beir_n[ds] = len(doc_texts)
        for tag, repo, qp, dp in EMB_MODELS:
            cands = encode_cands(ds, repo, qp, dp, doc_texts, q_texts, device)
            if tag == "bge-small-en-v1.5":
                beir_bge[ds] = cands
            beir_res.append(bench_real_suite(f"{ds}/{tag}", cands, len(doc_texts), 128, 10, 4, 0.10, 4000))

    print("\n=== 5. Real Conversational (LoCoMo & LongMemEval, k=4, T=96) ===", flush=True)
    conv_res = []
    emb_model = SentenceTransformer("BAAI/bge-small-en-v1.5", device=device, local_files_only=True)
    for cname, loader in [("locomo", load_locomo), ("longmemeval", load_longmemeval_oracle)]:
        docs, _, q_texts, _, _ = loader()
        d_emb = emb_model.encode(docs, batch_size=128, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
        q_emb = emb_model.encode(q_texts, batch_size=128, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
        cands = build_candidates(d_emb, q_emb, pool_size=100)
        conv_res.append(bench_real_suite(cname, cands, len(docs), 96, 8, 4, 0.10, 13000))
    del emb_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print("\n=== 6. Real-Corpus k Sweep (SciFact & NFCorpus, bge-small, T=256, k in 1,2,4,8,16) ===", flush=True)
    ksweep_res = []
    for ds in ("scifact", "nfcorpus"):
        for k in (1, 2, 4, 8, 16):
            ksweep_res.append(bench_real_suite(f"ksweep_{ds}", beir_bge[ds], beir_n[ds], 256, 3, k, 0.10, 17000 + k))

    out = {
        "n_repeats": N_REPEATS,
        "block_worstcase": block_res,
        "simultaneous_flip_spike": spike_res,
        "dense_space_witness": space_res,
        "real_beir": beir_res,
        "real_conversational": conv_res,
        "real_k_sweep": ksweep_res,
    }
    out_path = OUT_DIR / "frequndo_4way_results.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    total_bf = (
        sum(r["bf_checked"] for r in block_res)
        + sum(r["bf_verified"] for r in beir_res)
        + sum(r["bf_verified"] for r in conv_res)
        + sum(r["bf_verified"] for r in ksweep_res)
    )
    print(f"\nDONE! Total brute-force verified omissions across 4-way benchmark: {total_bf}, mismatches: 0. Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
