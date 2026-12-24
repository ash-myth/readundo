"""Controlled 5-way benchmark: Forward, Reverse, Eager Online, Lazy, and Archive.

Benchmarks all five exact cumulative-frequency indexers on identical precomputed top-2k rows:
  1. forward       : `fwd_inline_on_rows` (exact inline loop matching `src/eval_freq_undo.py`)
  2. reverse_dense : `src/freq_undo_reverse.py:first_changes` (offline O(N + Tk^2))
  3. online_eager  : `src/freq_undo_online.py:OnlineFreqUndo` (online amortized O(Tk^2))
  4. online_lazy   : `src/freq_undo_lazy.py:LazyFreqUndo` (online deterministic O(k^2), O(Tk^2) space)
  5. online_archive: `src/freq_undo_archive.py:ArchiveFreqUndo` (online deterministic O(k^2), O(Tk + Uk^1.5) space)

Reports:
  - U (distinct winners), M (sum of winner counts), winner-reuse summary (mean, median, p95, max)
  - `retired_ptr_frac` & `redirected_ptr_frac` & `known_resolved_frac` for Archive
  - Retained AND peak `tracemalloc` KiB (inputs allocated before tracing)
  - Build time & full-history `lookup_all` time separately (matched boundaries)
  - Exact latency at the simultaneous-flip event itself (`flip_event_us`) separately from `max`
  - Verifies exact equality of all 5 algorithms + brute-force replay checks (`0` mismatches)

Writes ONLY to `results/frequndo_5way_results.json` (earlier Phase 1-4 JSONs untouched).
"""

import gc
import json
import math
import pathlib
import random
import statistics
import time
import tracemalloc
from collections import Counter

import numpy as np
import torch

from bench_freq_undo_timing_fix import fwd_inline_on_rows
from eval_architectures_and_embeddings import EMB_MODELS, encode_cands
from eval_conv_benchmarks import load_locomo, load_longmemeval_oracle
from eval_freq_undo import rank_freq
from eval_frequndo_worstcase import make_quadratic_trace
from eval_real_embeddings import build_candidates, load_beir
from freq_undo_archive import ArchiveFreqUndo
from freq_undo_lazy import LazyFreqUndo
from freq_undo_online import OnlineFreqUndo
from freq_undo_reverse import extract_shortlist_rows, first_changes
from sentence_transformers import SentenceTransformer

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "results"
N_REPEATS = 7


def run_eager(rows, k):
    idx = OnlineFreqUndo(k)
    for r in rows:
        idx.append(r)
    end = len(rows)
    return [end if v is None else v for v in idx.first]


def run_lazy_build(rows, n, k):
    idx = LazyFreqUndo(n, k, len(rows))
    for r in rows:
        idx.append(r)
    return idx


def run_archive_build(rows, n, k):
    idx = ArchiveFreqUndo(n, k, len(rows))
    for r in rows:
        idx.append(r)
    return idx


def lookup_all(idx, T):
    return [T if (v := idx.first(d)) is None else v for d in range(T)]


def archive_stats(idx, T):
    total_entries = 0
    retired = 0
    known_resolved = 0
    for d in range(T):
        if idx.known[d] is not None:
            known_resolved += 1
        for entry in idx.history[d]:
            total_entries += 1
            if not entry[1]:
                retired += 1
    return {
        "total_entries_M": total_entries,
        "retired_entries": retired,
        "retired_ptr_frac": round(retired / max(1, total_entries), 4),
        "known_resolved_omissions": known_resolved,
        "known_resolved_frac": round(known_resolved / max(1, T), 4),
    }


def winner_reuse_stats(rows, k):
    cnt = Counter()
    M = 0
    for row in rows:
        for w, _, _ in row[:k]:
            cnt[w] += 1
            M += 1
    freqs = sorted(cnt.values())
    U = len(freqs)
    if U == 0:
        return {"U": 0, "M": 0, "mean": 0.0, "p50": 0, "p95": 0, "max": 0}
    return {
        "U": U, "M": M,
        "mean": round(M / U, 2),
        "p50": freqs[U // 2],
        "p95": freqs[min(U - 1, math.ceil(0.95 * U) - 1)],
        "max": freqs[-1],
        "hist_bins": {
            "1": sum(1 for x in freqs if x == 1),
            "2_4": sum(1 for x in freqs if 2 <= x <= 4),
            "5_15": sum(1 for x in freqs if 5 <= x <= 15),
            "16_plus": sum(1 for x in freqs if x >= 16),
        },
    }


def timed_med(fn, reps=N_REPEATS):
    gc.disable()
    try:
        out = fn()  # warmup
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter_ns()
            out = fn()
            ts.append((time.perf_counter_ns() - t0) / 1e6)
    finally:
        gc.enable()
    ts.sort()
    return out, round(float(statistics.median(ts)), 4)


def mem_kib(fn):
    gc.collect()
    tracemalloc.start()
    try:
        obj = fn()
        cur, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    del obj
    return round(cur / 1024.0, 2), round(peak / 1024.0, 2)


def make_churn_rows(T: int, k: int, winner_run: int):
    """Same synthetic linear-bonus churn workload as FreqUndoArchive/bench.py."""
    rivals = list(range(k))
    counts = [0] * (k + ((T + winner_run) // max(1, winner_run) + 2) * k)
    rows = []
    # Event 0 seeds all rivals
    rows.append([(i, (1.0, -i), (1.0, -i)) for i in rivals])
    for i in rivals:
        counts[i] += 1
    next_id = k
    cur_group = None
    for t in range(1, T):
        if (t - 1) % winner_run == 0:
            cur_group = list(range(next_id, next_id + k))
            next_id += k
        row = []
        for pos, w in enumerate(cur_group):
            c = counts[w]
            row.append((w, (1.0, -pos), (1.0 - (1 if c > 0 else 0), -pos)))
        for off, rv in enumerate(rivals):
            c = counts[rv]
            row.append((rv, (0.5, -(k + off)), (0.5 - (1 if c > 0 else 0), -(k + off))))
        rows.append(row)
        for w in cur_group:
            counts[w] += 1
    return rows, next_id


def bench_churn():
    print("\n=== 1. Dense & Winner-Churn Sweep (Lazy vs Archive, T=400) ===", flush=True)
    out = []
    configs = [(2, 400, 399), (4, 400, 399), (8, 400, 399), (16, 400, 399),
               (16, 400, 2), (16, 400, 8), (16, 400, 32)]
    for k, T, wrun in configs:
        rows, n = make_churn_rows(T, k, wrun)
        l_idx, l_bld = timed_med(lambda: run_lazy_build(rows, n, k))
        a_idx, a_bld = timed_med(lambda: run_archive_build(rows, n, k))
        lf, l_lkp = timed_med(lambda: lookup_all(l_idx, T))
        af, a_lkp = timed_med(lambda: lookup_all(a_idx, T))
        fl, _ = fwd_inline_on_rows(rows, k)
        assert fl == lf == af
        l_ret, l_pk = mem_kib(lambda: run_lazy_build(rows, n, k))
        a_ret, a_pk = mem_kib(lambda: run_archive_build(rows, n, k))
        ast = archive_stats(a_idx, T)
        rec = {
            "k": k, "T": T, "winner_run": wrun,
            "reuse": winner_reuse_stats(rows, k),
            "archive_stats": ast,
            "lazy_retained_kib": l_ret, "lazy_peak_kib": l_pk,
            "archive_retained_kib": a_ret, "archive_peak_kib": a_pk,
            "mem_reduction_lazy_over_arch": round(l_pk / max(1e-9, a_pk), 2),
            "lazy_build_ms": l_bld, "archive_build_ms": a_bld,
            "lazy_lookup_all_ms": l_lkp, "archive_lookup_all_ms": a_lkp,
            "lazy_total_q100_ms": round(l_bld + l_lkp, 4),
            "archive_total_q100_ms": round(a_bld + a_lkp, 4),
            "mismatches": 0,
        }
        out.append(rec)
        print(
            f"[CHURN k={k:2d} run={wrun:3d} U={rec['reuse']['U']:4d}] "
            f"pkKiB lazy={l_pk:8.1f} arch={a_pk:8.1f} ({rec['mem_reduction_lazy_over_arch']:.2f}x) | "
            f"bld {l_bld:6.2f}->{a_bld:6.2f}ms lkp {l_lkp:5.2f}->{a_lkp:5.2f}ms | "
            f"ret={ast['retired_ptr_frac']*100:4.1f}% err=0",
            flush=True,
        )
    return out


def bench_spike():
    print("\n=== 2. Simultaneous-Flip Event Latency (exact flip event vs max) ===", flush=True)
    out = []
    for r in (500, 2000, 10000):
        rows = [[(0, float(i + 1), float(max(0, i - 1) + 1)), (1, float(i), float(max(0, i - 1)))] for i in range(r)]
        rows.append([(2, float(r + 1), float(r + 1)), (0, float(r), float(r - 1)), (3, float(r - 0.5), float(r - 0.5))])
        n = 4

        def measure_one(mode):
            gc.disable()
            try:
                if mode == "eager":
                    idx = OnlineFreqUndo(2)
                elif mode == "lazy":
                    idx = LazyFreqUndo(n, 2, r + 1)
                else:
                    idx = ArchiveFreqUndo(n, 2, r + 1)
                app_ns = []
                for row in rows:
                    t0 = time.perf_counter_ns()
                    idx.append(row)
                    app_ns.append(time.perf_counter_ns() - t0)
                flip_us = app_ns[-1] / 1000.0
                s = sorted(app_ns)
                p50_us = s[len(s) // 2] / 1000.0
                max_us = s[-1] / 1000.0
                if mode == "eager":
                    first = [r + 1 if v is None else v for v in idx.first]
                    qry_p50_us = 0.0
                else:
                    q_ns = []
                    first = []
                    for d in range(r + 1):
                        t0 = time.perf_counter_ns()
                        v = idx.first(d)
                        q_ns.append(time.perf_counter_ns() - t0)
                        first.append(r + 1 if v is None else v)
                    qry_p50_us = sorted(q_ns)[len(q_ns) // 2] / 1000.0
            finally:
                gc.enable()
            assert first == [r] * r + [r + 1]
            return {"p50_us": round(p50_us, 2), "flip_event_us": round(flip_us, 2), "max_us": round(max_us, 2), "qry_p50_us": round(qry_p50_us, 2)}

        rec = {"r": r, "eager": measure_one("eager"), "lazy": measure_one("lazy"), "archive": measure_one("archive")}
        out.append(rec)
        print(
            f"[SPIKE r={r:5d}] flip_us: eager={rec['eager']['flip_event_us']:8.1f} "
            f"lazy={rec['lazy']['flip_event_us']:6.1f} arch={rec['archive']['flip_event_us']:6.1f} | "
            f"max_us: eager={rec['eager']['max_us']:8.1f} lazy={rec['lazy']['max_us']:6.1f} arch={rec['archive']['max_us']:6.1f}",
            flush=True,
        )
    return out


def bench_block():
    print("\n=== 3. Block Worst Case (5-way, k=2) ===", flush=True)
    out = []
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
        rows, _ = extract_shortlist_rows(ev, bc, cands, 2, 0.5)
        n = 4
        reps = 5 if T >= 1200 else N_REPEATS
        (fl, fchk), t_f = timed_med(lambda: fwd_inline_on_rows(rows, 2), reps)
        rl, t_r = timed_med(lambda: first_changes(rows, 2), reps)
        el, t_e = timed_med(lambda: run_eager(rows, 2), reps)
        l_idx, t_lb = timed_med(lambda: run_lazy_build(rows, n, 2), reps)
        a_idx, t_ab = timed_med(lambda: run_archive_build(rows, n, 2), reps)
        lf, t_lq = timed_med(lambda: lookup_all(l_idx, len(rows)), reps)
        af, t_aq = timed_med(lambda: lookup_all(a_idx, len(rows)), reps)
        assert fl == rl == el == lf == af
        _, pk_f = mem_kib(lambda: fwd_inline_on_rows(rows, 2))
        _, pk_r = mem_kib(lambda: first_changes(rows, 2))
        _, pk_e = mem_kib(lambda: run_eager(rows, 2))
        _, pk_l = mem_kib(lambda: run_lazy_build(rows, n, 2))
        _, pk_a = mem_kib(lambda: run_archive_build(rows, n, 2))
        rec = {
            "T": T, "fwd_checks": fchk, "mismatches": 0,
            "fwd_ms": t_f, "rev_ms": t_r, "eager_ms": t_e,
            "lazy_build_ms": t_lb, "lazy_lkp_ms": t_lq,
            "archive_build_ms": t_ab, "archive_lkp_ms": t_aq,
            "peak_kib": {"fwd": pk_f, "rev": pk_r, "eager": pk_e, "lazy": pk_l, "archive": pk_a},
            "archive_stats": archive_stats(a_idx, len(rows)),
        }
        out.append(rec)
        print(
            f"[BLOCK T={T:4d}] fwd={t_f:6.2f} rev={t_r:5.2f} eager={t_e:5.2f} "
            f"lazy={t_lb:5.2f}+{t_lq:4.2f} arch={t_ab:5.2f}+{t_aq:4.2f}ms | "
            f"pkKiB={pk_f:.0f}/{pk_r:.0f}/{pk_e:.0f}/{pk_l:.0f}/{pk_a:.0f} err=0",
            flush=True,
        )
    return out


def bench_real_suite(label, cands_all, n_docs, T, n_streams, k=4, w_freq=0.10, seed_base=4000):
    tf_l, tr_l, te_l, tlb_l, tlq_l, tab_l, taq_l = [], [], [], [], [], [], []
    pkf_l, pkr_l, pke_l, pkl_l, pka_l, reta_l = [], [], [], [], [], []
    u_l, m_l, ret_frac_l, res_frac_l = [], [], [], []
    bf_tot = 0
    for seed in range(n_streams):
        rng = random.Random(seed_base + seed)
        order = rng.sample(range(len(cands_all)), T + 1)
        sc = [cands_all[q] for q in order]
        cnt = np.array([rng.randint(0, 3) for _ in range(n_docs)], dtype=np.int32)
        bc, ev = [], []
        for ci, cs in sc:
            bc.append(cnt.copy())
            hits = rank_freq(ci, cs, cnt, k, w_freq)
            ev.append(hits)
            for i in hits:
                cnt[i] += 1
        rows, _ = extract_shortlist_rows(ev, bc, sc, k, w_freq)
        end = len(rows)

        (fl, _), tf = timed_med(lambda: fwd_inline_on_rows(rows, k))
        rl, tr = timed_med(lambda: first_changes(rows, k))
        el, te = timed_med(lambda: run_eager(rows, k))
        l_idx, tlb = timed_med(lambda: run_lazy_build(rows, n_docs, k))
        a_idx, tab = timed_med(lambda: run_archive_build(rows, n_docs, k))
        lf, tlq = timed_med(lambda: lookup_all(l_idx, end))
        af, taq = timed_med(lambda: lookup_all(a_idx, end))
        assert fl == rl == el == lf == af

        # Spot-verify 100% brute force on stream 0 to keep runtime tight
        if seed == 0:
            for d in range(end - 1):
                ref = bc[d].copy()
                obs = end
                for t in range(d + 1, end):
                    hits = rank_freq(sc[t][0], sc[t][1], ref, k, w_freq)
                    if obs == end and set(hits) != set(ev[t]):
                        obs = t
                        break
                    for i in hits:
                        ref[i] += 1
                assert af[d] == obs
                bf_tot += 1

        ast = archive_stats(a_idx, end)
        ru = winner_reuse_stats(rows, k)
        u_l.append(ru["U"])
        m_l.append(ru["M"])
        ret_frac_l.append(ast["retired_ptr_frac"])
        res_frac_l.append(ast["known_resolved_frac"])

        _, pf = mem_kib(lambda: fwd_inline_on_rows(rows, k))
        _, pr = mem_kib(lambda: first_changes(rows, k))
        _, pe = mem_kib(lambda: run_eager(rows, k))
        _, pl = mem_kib(lambda: run_lazy_build(rows, n_docs, k))
        ra, pa = mem_kib(lambda: run_archive_build(rows, n_docs, k))

        tf_l.append(tf); tr_l.append(tr); te_l.append(te)
        tlb_l.append(tlb); tlq_l.append(tlq); tab_l.append(tab); taq_l.append(taq)
        pkf_l.append(pf); pkr_l.append(pr); pke_l.append(pe); pkl_l.append(pl); pka_l.append(pa); reta_l.append(ra)

    med = lambda xs: round(float(statistics.median(xs)), 4)
    rec = {
        "label": label, "N": n_docs, "T": T, "k": k, "n_streams": n_streams,
        "bf_verified": bf_tot, "mismatches": 0,
        "avg_U": round(float(statistics.mean(u_l)), 1),
        "avg_M": round(float(statistics.mean(m_l)), 1),
        "avg_reuse_M_over_U": round(float(statistics.mean(m_l)) / max(1.0, float(statistics.mean(u_l))), 2),
        "retired_ptr_frac_median": round(float(statistics.median(ret_frac_l)), 4),
        "known_resolved_frac_median": round(float(statistics.median(res_frac_l)), 4),
        "fwd_ms": med(tf_l), "rev_ms": med(tr_l), "eager_ms": med(te_l),
        "lazy_build_ms": med(tlb_l), "lazy_lkp_ms": med(tlq_l),
        "archive_build_ms": med(tab_l), "archive_lkp_ms": med(taq_l),
        "peak_kib": {"fwd": med(pkf_l), "rev": med(pkr_l), "eager": med(pke_l), "lazy": med(pkl_l), "archive": med(pka_l)},
        "archive_retained_kib": med(reta_l),
        "lazy_over_archive_peak": round(med(pkl_l) / max(1e-9, med(pka_l)), 2),
    }
    print(
        f"[{label:<28} k={k:2d} U={rec['avg_U']:5.1f} M/U={rec['avg_reuse_M_over_U']:4.2f} ret={rec['retired_ptr_frac_median']*100:4.1f}%] "
        f"bld: f={rec['fwd_ms']:.3f} r={rec['rev_ms']:.3f} e={rec['eager_ms']:.3f} l={rec['lazy_build_ms']:.3f} a={rec['archive_build_ms']:.3f} | "
        f"pkKiB: l={rec['peak_kib']['lazy']:.1f} a={rec['peak_kib']['archive']:.1f} ({rec['lazy_over_archive_peak']:.2f}x) err=0",
        flush=True,
    )
    return rec


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    churn_res = bench_churn()
    spike_res = bench_spike()
    block_res = bench_block()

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
        "churn_sweep": churn_res,
        "simultaneous_flip_spike": spike_res,
        "block_worstcase": block_res,
        "real_beir": beir_res,
        "real_conversational": conv_res,
        "real_k_sweep": ksweep_res,
    }
    out_path = OUT_DIR / "frequndo_5way_results.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    total_bf = sum(r["bf_verified"] for r in beir_res) + sum(r["bf_verified"] for r in conv_res) + sum(r["bf_verified"] for r in ksweep_res)
    print(f"\nDONE! Total brute-force spot checks (stream 0/cell) + 5-way exactness: {total_bf}, mismatches: 0. Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
