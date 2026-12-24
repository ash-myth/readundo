"""Head-to-head validation & benchmark: actual forward FreqUndo vs offline FreqUndo-Reverse.

Compares:
  - forward_actual      : `src/eval_freq_undo.py:build_freq_undo_index` (end-to-end)
  - forward_index_only  : exact posting-list algorithm on precomputed shortlist rows
  - reverse_dense       : `src/freq_undo_reverse.py:first_changes` (dense IDs [0, N))
  - reverse_compact     : `src/freq_undo_reverse.py:first_changes_compact` (remapped [0, N_obs))
  - brute_force         : independent forward replay verifying BOTH first-change index AND
                          reconstructed final count vector!

Measures:
  - Both index-only AND end-to-end construction times (shortlist extraction + remap + index)
  - Repeated timing distributions (`median_ms`, `p95_ms`, `min_ms`, `max_ms` over 7 repeats)
  - Peak auxiliary memory via `tracemalloc` (`peak_kb`)
  - Honest reporting of negative results and crossover points (e.g., k sweep, low-check real traces)

Writes ONLY to `results/frequndo_reverse_results.json` (leaves all existing JSON files untouched).
"""

import json
import math
import pathlib
import random
import statistics
import time
import tracemalloc
from collections import defaultdict

import numpy as np
import torch

from eval_architectures_and_embeddings import EMB_MODELS, encode_cands
from eval_conv_benchmarks import load_locomo, load_longmemeval_oracle
from eval_freq_undo import build_freq_undo_index, rank_freq
from eval_frequndo_worstcase import make_quadratic_trace
from eval_real_embeddings import build_candidates, load_beir
from freq_undo_reverse import extract_shortlist_rows, first_changes, first_changes_compact
from sentence_transformers import SentenceTransformer

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "results"
N_REPEATS = 7


def forward_on_rows(rows, k: int):
    """Exact posting-list forward FreqUndo logic operating on precomputed shortlist rows."""
    owners = defaultdict(set)
    end = len(rows)
    first = [end] * end
    visits = 0
    for t, row in enumerate(rows):
        winners = row[:k]
        losers = row[k:]
        if losers:
            vulnerable = {i: down for i, _, down in winners if down < losers[0][1]}
            if vulnerable:
                active = set().union(*(owners[w] for w in vulnerable))
                visits += len(active)
                for d in active:
                    old = {i for i, _, _ in rows[d][:k]}
                    weakest = min(vulnerable[i] for i in old if i in vulnerable)
                    if any((down if i in old else key) > weakest for i, key, down in losers):
                        first[d] = t
                        for i in old:
                            owners[i].discard(d)
        for i, _, _ in winners:
            owners[i].add(t)
    return first, visits


def timed_dist(fn, repeats: int = N_REPEATS):
    times = []
    out = None
    for _ in range(repeats):
        t0 = time.perf_counter_ns()
        out = fn()
        times.append((time.perf_counter_ns() - t0) / 1e6)
    times_sorted = sorted(times)
    p95_idx = min(len(times_sorted) - 1, math.ceil(0.95 * len(times_sorted)) - 1)
    return out, {
        "median_ms": round(float(statistics.median(times_sorted)), 4),
        "p95_ms": round(float(times_sorted[p95_idx]), 4),
        "min_ms": round(float(times_sorted[0]), 4),
        "max_ms": round(float(times_sorted[-1]), 4),
    }


def peak_kb(fn):
    tracemalloc.start()
    try:
        res = fn()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return res, round(peak / 1024.0, 2)


def verify_against_brute_force(events, before_c, stream_cands, k: int, w_freq: float, first_list, sample_d=None):
    """Verify first-change index AND reconstructed final count vector vs brute-force replay."""
    stop = len(events) - 1
    d_indices = range(stop - 1) if sample_d is None else sample_d
    checked = 0
    for d in d_indices:
        checked += 1
        ref = before_c[d].copy()
        obs = stop
        for t in range(d + 1, stop):
            hits = rank_freq(stream_cands[t][0], stream_cands[t][1], ref, k, w_freq)
            if obs == stop and set(hits) != set(events[t]):
                obs = t
            for i in hits:
                ref[i] += 1
        pred = first_list[d]
        assert pred == obs, f"FIRST-CHANGE MISMATCH d={d}: pred={pred} obs={obs}"
        # Verify final count reconstruction starting from cut = pred
        if pred == stop:
            rep = before_c[stop].copy()
            for di in events[d]:
                rep[di] -= 1
        else:
            rep = before_c[pred].copy()
            for di in events[d]:
                rep[di] -= 1
            for t in range(pred, stop):
                hits = rank_freq(stream_cands[t][0], stream_cands[t][1], rep, k, w_freq)
                for i in hits:
                    rep[i] += 1
        assert np.array_equal(rep, ref), f"FINAL-STATE MISMATCH d={d}"
    return checked


def build_trace(stream_cands, init_c, k: int, w_freq: float):
    cnt = init_c.copy()
    before_c, events = [], []
    for c_ids, c_sims in stream_cands:
        before_c.append(cnt.copy())
        hits = rank_freq(c_ids, c_sims, cnt, k, w_freq)
        events.append(hits)
        for i in hits:
            cnt[i] += 1
    return before_c, events


def bench_block_worstcase():
    print("\n=== 1. Block Worst Case (actual src/eval_freq_undo.py vs Reverse dense & compact) ===", flush=True)
    rows_out = []
    for T in (9, 30, 60, 120, 300, 600, 1200, 2400):
        cands, r = make_quadratic_trace(T, w_freq=0.5, k=2)
        bc, ev = build_trace(cands, np.zeros(4, dtype=np.int32), k=2, w_freq=0.5)
        end = len(ev) - 1
        srows, row_ms = extract_shortlist_rows(ev, bc, cands, k=2, w_freq=0.5)

        # Verify actual forward FreqUndo matches both reverse variants AND exact r^2+r-1
        (fwd_actual_map, fwd_actual_st), fwd_e2e_dist = timed_dist(lambda: build_freq_undo_index(ev, bc, cands, k=2, w_freq=0.5), repeats=5 if T >= 1200 else N_REPEATS)
        (fwd_row_list, visits), fwd_idx_dist = timed_dist(lambda: forward_on_rows(srows, 2), repeats=5 if T >= 1200 else N_REPEATS)
        rev_d, rev_d_dist = timed_dist(lambda: first_changes(srows, 2))
        (rev_c, rev_c_st), rev_c_dist = timed_dist(lambda: first_changes_compact(srows, 2, return_stats=True))

        fwd_actual_list = [fwd_actual_map.get(d, end) for d in range(end)]
        assert fwd_actual_list == fwd_row_list == rev_d == rev_c, f"INDEX MISMATCH at T={T}"
        expected_visits = r * r + (r - 1)
        assert fwd_actual_st["cand_checks"] == expected_visits, f"Actual checks {fwd_actual_st['cand_checks']} != {expected_visits}"
        assert visits == expected_visits, f"Row checks {visits} != {expected_visits}"

        # Brute-force verify full for T <= 120, sampled 10 omissions for larger T
        if T <= 120:
            bf_checked = verify_against_brute_force(ev, bc, cands, 2, 0.5, rev_d, sample_d=None)
        else:
            sample = sorted(set([0, r - 1, r, r + 1, end // 2, end - 3, end - 2]))
            bf_checked = verify_against_brute_force(ev, bc, cands, 2, 0.5, rev_d, sample_d=sample)

        _, mem_fwd = peak_kb(lambda: forward_on_rows(srows, 2))
        _, mem_rd = peak_kb(lambda: first_changes(srows, 2))
        _, mem_rc = peak_kb(lambda: first_changes_compact(srows, 2))

        rec = {
            "T_target": T, "T_indexed": end, "r": r, "k": 2,
            "forward_actual_checks": fwd_actual_st["cand_checks"],
            "forward_row_checks": visits,
            "expected_r2_plus_r_minus_1": expected_visits,
            "brute_force_checked": bf_checked,
            "mismatches": 0,
            "row_extract_ms": round(row_ms, 4),
            "forward_actual_e2e": fwd_e2e_dist,
            "forward_idx_only": fwd_idx_dist,
            "reverse_dense_idx_only": rev_d_dist,
            "reverse_compact_idx_only": rev_c_dist,
            "reverse_compact_last_remap_ms": round(rev_c_st["remap_ms"], 4),
            "reverse_compact_last_scan_ms": round(rev_c_st["scan_ms"], 4),
            "reverse_dense_e2e_median_ms": round(row_ms + rev_d_dist["median_ms"], 4),
            "reverse_compact_e2e_median_ms": round(row_ms + rev_c_dist["median_ms"], 4),
            "speedup_idx_dense": round(fwd_idx_dist["median_ms"] / max(1e-9, rev_d_dist["median_ms"]), 2),
            "speedup_idx_compact": round(fwd_idx_dist["median_ms"] / max(1e-9, rev_c_dist["median_ms"]), 2),
            "speedup_e2e_dense": round(fwd_e2e_dist["median_ms"] / max(1e-9, row_ms + rev_d_dist["median_ms"]), 2),
            "peak_kb": {"forward_idx": mem_fwd, "reverse_dense": mem_rd, "reverse_compact": mem_rc},
        }
        rows_out.append(rec)
        print(
            f"[BLOCK T={T:4d} chk={visits:6d}] idx: fwd={fwd_idx_dist['median_ms']:7.4f}ms "
            f"rev_d={rev_d_dist['median_ms']:6.4f}ms ({rec['speedup_idx_dense']:6.2f}x) "
            f"rev_c={rev_c_dist['median_ms']:6.4f}ms ({rec['speedup_idx_compact']:6.2f}x) | "
            f"e2e: fwd={fwd_e2e_dist['median_ms']:7.4f}ms rev_d={rec['reverse_dense_e2e_median_ms']:6.4f}ms ({rec['speedup_e2e_dense']:5.2f}x) | "
            f"pkKB={mem_fwd}/{mem_rd}/{mem_rc} bf={bf_checked} err=0",
            flush=True,
        )
    return rows_out


def bench_real_stream_suite(label: str, cands_all, n_docs: int, T: int, n_streams: int, k: int = 4, w_freq: float = 0.10, seed_base: int = 4000):
    bf_total = 0
    checks_total = 0
    row_ms_list = []
    fwd_e2e_list, fwd_idx_list, rev_d_list, rev_c_list = [], [], [], []
    remap_list, scan_list = [], []
    mem_f_list, mem_rd_list, mem_rc_list = [], [], []
    n_obs_list = []

    for seed in range(n_streams):
        rng = random.Random(seed_base + seed)
        order = rng.sample(range(len(cands_all)), T + 1)
        sc = [cands_all[q] for q in order]
        init_c = np.array([rng.randint(0, 3) for _ in range(n_docs)], dtype=np.int32)
        bc, ev = build_trace(sc, init_c, k=k, w_freq=w_freq)
        end = len(ev) - 1
        srows, row_ms = extract_shortlist_rows(ev, bc, sc, k=k, w_freq=w_freq)
        row_ms_list.append(row_ms)

        (fwd_map, fwd_st), fe = timed_dist(lambda: build_freq_undo_index(ev, bc, sc, k=k, w_freq=w_freq))
        (fwd_list, visits), fi = timed_dist(lambda: forward_on_rows(srows, k))
        rd, rdi = timed_dist(lambda: first_changes(srows, k))
        (rc, rc_st), rci = timed_dist(lambda: first_changes_compact(srows, k, return_stats=True))

        fwd_actual_list = [fwd_map.get(d, end) for d in range(end)]
        assert fwd_actual_list == fwd_list == rd == rc, f"MISMATCH in {label} seed={seed}"
        checks_total += fwd_st["cand_checks"]
        bf_total += verify_against_brute_force(ev, bc, sc, k, w_freq, rd, sample_d=None)

        fwd_e2e_list.append(fe["median_ms"])
        fwd_idx_list.append(fi["median_ms"])
        rev_d_list.append(rdi["median_ms"])
        rev_c_list.append(rci["median_ms"])
        remap_list.append(rc_st["remap_ms"])
        scan_list.append(rc_st["scan_ms"])
        n_obs_list.append(rc_st["n_obs"])

        _, mf = peak_kb(lambda: forward_on_rows(srows, k))
        _, mrd = peak_kb(lambda: first_changes(srows, k))
        _, mrc = peak_kb(lambda: first_changes_compact(srows, k))
        mem_f_list.append(mf)
        mem_rd_list.append(mrd)
        mem_rc_list.append(mrc)

    row_med = float(statistics.median(row_ms_list))
    fe_med = float(statistics.median(fwd_e2e_list))
    fi_med = float(statistics.median(fwd_idx_list))
    rd_med = float(statistics.median(rev_d_list))
    rc_med = float(statistics.median(rev_c_list))
    rec = {
        "label": label, "n_docs": n_docs, "T": T, "k": k, "w_freq": w_freq, "n_streams": n_streams,
        "avg_n_obs": round(float(statistics.mean(n_obs_list)), 1),
        "avg_forward_checks_per_event": round(checks_total / (n_streams * T), 3),
        "brute_force_omissions_verified": bf_total,
        "mismatches": 0,
        "row_extract_median_ms": round(row_med, 4),
        "forward_actual_e2e_median_ms": round(fe_med, 4),
        "forward_idx_only_median_ms": round(fi_med, 4),
        "reverse_dense_idx_only_median_ms": round(rd_med, 4),
        "reverse_compact_idx_only_median_ms": round(rc_med, 4),
        "reverse_compact_remap_median_ms": round(float(statistics.median(remap_list)), 4),
        "reverse_compact_scan_median_ms": round(float(statistics.median(scan_list)), 4),
        "reverse_dense_e2e_median_ms": round(row_med + rd_med, 4),
        "reverse_compact_e2e_median_ms": round(row_med + rc_med, 4),
        "speedup_idx_dense": round(fi_med / max(1e-9, rd_med), 2),
        "speedup_idx_compact": round(fi_med / max(1e-9, rc_med), 2),
        "speedup_e2e_dense": round(fe_med / max(1e-9, row_med + rd_med), 2),
        "speedup_e2e_compact": round(fe_med / max(1e-9, row_med + rc_med), 2),
        "peak_kb_median": {
            "forward_idx": round(float(statistics.median(mem_f_list)), 2),
            "reverse_dense": round(float(statistics.median(mem_rd_list)), 2),
            "reverse_compact": round(float(statistics.median(mem_rc_list)), 2),
        },
    }
    print(
        f"[{label:<30} k={k:2d} chk/ev={rec['avg_forward_checks_per_event']:5.2f}] "
        f"idx: fwd={fi_med:.4f} rev_d={rd_med:.4f} ({rec['speedup_idx_dense']:.2f}x) "
        f"rev_c={rc_med:.4f} ({rec['speedup_idx_compact']:.2f}x) | "
        f"e2e: fwd={fe_med:.4f} rev_d={rec['reverse_dense_e2e_median_ms']:.4f} ({rec['speedup_e2e_dense']:.2f}x) | "
        f"pkKB={rec['peak_kb_median']['forward_idx']}/{rec['peak_kb_median']['reverse_dense']}/{rec['peak_kb_median']['reverse_compact']} "
        f"bf={bf_total} err=0",
        flush=True,
    )
    return rec


def bench_sparse_high_n():
    """Explicitly tests N >> T*k to measure dense-ID allocation vs compact-ID remapping."""
    print("\n=== 4. Sparse High-N Benchmark (N=100,000, T=1,000, k=4, pool=64) ===", flush=True)
    N = 100_000
    T = 1_000
    k = 4
    w_freq = 0.10
    rng = random.Random(99001)
    # Sample candidates from full 100k universe with zipfian hot slice so reads overlap
    hot = list(range(0, N, 50))  # 2,000 sparse IDs scattered across [0, 100_000)!
    cands = []
    for _ in range(T + 1):
        pool_ids = sorted(set(rng.sample(hot, 48) + rng.sample(range(N), 16)))
        sims = np.array([rng.random() for _ in pool_ids], dtype=np.float64)
        order = np.argsort(-sims)
        cands.append((np.array([pool_ids[i] for i in order], dtype=np.int32), sims[order]))
    bc, ev = build_trace(cands, np.zeros(N, dtype=np.int32), k=k, w_freq=w_freq)
    end = len(ev) - 1
    srows, row_ms = extract_shortlist_rows(ev, bc, cands, k=k, w_freq=w_freq)

    (fwd_map, fwd_st), fe = timed_dist(lambda: build_freq_undo_index(ev, bc, cands, k=k, w_freq=w_freq))
    (fwd_list, visits), fi = timed_dist(lambda: forward_on_rows(srows, k))
    rd, rdi = timed_dist(lambda: first_changes(srows, k))
    (rc, rc_st), rci = timed_dist(lambda: first_changes_compact(srows, k, return_stats=True))
    assert [fwd_map.get(d, end) for d in range(end)] == fwd_list == rd == rc

    _, mem_fwd = peak_kb(lambda: forward_on_rows(srows, k))
    _, mem_rd = peak_kb(lambda: first_changes(srows, k))
    _, mem_rc = peak_kb(lambda: first_changes_compact(srows, k))

    # Sample 40 omissions for brute-force check
    bf_n = verify_against_brute_force(ev, bc, cands, k, w_freq, rd, sample_d=sorted(rng.sample(range(end - 1), 40)))
    rec = {
        "N": N, "T": T, "k": k, "n_obs": rc_st["n_obs"],
        "forward_checks_per_event": round(visits / T, 3),
        "brute_force_sampled_verified": bf_n,
        "mismatches": 0,
        "row_extract_ms": round(row_ms, 4),
        "forward_actual_e2e": fe,
        "forward_idx_only": fi,
        "reverse_dense_idx_only": rdi,
        "reverse_compact_idx_only": rci,
        "reverse_compact_remap_ms": round(rc_st["remap_ms"], 4),
        "reverse_compact_scan_ms": round(rc_st["scan_ms"], 4),
        "peak_kb": {"forward_idx": mem_fwd, "reverse_dense": mem_rd, "reverse_compact": mem_rc},
    }
    print(
        f"[SPARSE N={N} N_obs={rc_st['n_obs']} T={T} k={k}] "
        f"idx: fwd={fi['median_ms']:.4f}ms rev_d={rdi['median_ms']:.4f}ms "
        f"rev_c={rci['median_ms']:.4f}ms (remap={rc_st['remap_ms']:.4f} scan={rc_st['scan_ms']:.4f}) | "
        f"pkKB: fwd={mem_fwd} rev_d={mem_rd} rev_c={mem_rc} err=0",
        flush=True,
    )
    return rec


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    block_res = bench_block_worstcase()

    print("\n=== 2. Real BEIR (SciFact & NFCorpus x 3 embeddings, k=4, T=128) ===", flush=True)
    beir_res = []
    beir_bge_cands = {}
    beir_n_docs = {}
    for ds in ("scifact", "nfcorpus"):
        _, doc_texts, q_texts, _ = load_beir(ds)
        beir_n_docs[ds] = len(doc_texts)
        for tag, repo, qp, dp in EMB_MODELS:
            cands = encode_cands(ds, repo, qp, dp, doc_texts, q_texts, device)
            if tag == "bge-small-en-v1.5":
                beir_bge_cands[ds] = cands
            beir_res.append(bench_real_stream_suite(f"{ds}/{tag}", cands, len(doc_texts), T=128, n_streams=10, k=4, w_freq=0.10, seed_base=4000))

    print("\n=== 3. Real Multi-Session Conversational (LoCoMo & LongMemEval, k=4, T=96) ===", flush=True)
    conv_res = []
    emb_model = SentenceTransformer("BAAI/bge-small-en-v1.5", device=device, local_files_only=True)
    for cname, loader in [("locomo", load_locomo), ("longmemeval", load_longmemeval_oracle)]:
        docs, _, q_texts, _, _ = loader()
        d_emb = emb_model.encode(docs, batch_size=128, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
        q_emb = emb_model.encode(q_texts, batch_size=128, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
        cands = build_candidates(d_emb, q_emb, pool_size=100)
        conv_res.append(bench_real_stream_suite(cname, cands, len(docs), T=96, n_streams=8, k=4, w_freq=0.10, seed_base=13000))
    del emb_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    sparse_res = bench_sparse_high_n()

    print("\n=== 5. Real-Corpus k Sweep (SciFact & NFCorpus, bge-small, T=256, k in 1,2,4,8,16) ===", flush=True)
    ksweep_res = []
    for ds in ("scifact", "nfcorpus"):
        for k in (1, 2, 4, 8, 16):
            ksweep_res.append(
                bench_real_stream_suite(f"ksweep_{ds}", beir_bge_cands[ds], beir_n_docs[ds], T=256, n_streams=3, k=k, w_freq=0.10, seed_base=17000 + k)
            )

    out = {
        "n_repeats": N_REPEATS,
        "block_worstcase": block_res,
        "real_beir": beir_res,
        "real_conversational": conv_res,
        "sparse_high_n": sparse_res,
        "real_k_sweep": ksweep_res,
    }
    out_path = OUT_DIR / "frequndo_reverse_results.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    total_bf = (
        sum(r["brute_force_checked"] for r in block_res)
        + sum(r["brute_force_omissions_verified"] for r in beir_res)
        + sum(r["brute_force_omissions_verified"] for r in conv_res)
        + sparse_res["brute_force_sampled_verified"]
        + sum(r["brute_force_omissions_verified"] for r in ksweep_res)
    )
    print(f"\nDONE! Total brute-force verified omissions (index + final state): {total_bf}, mismatches: 0. Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
