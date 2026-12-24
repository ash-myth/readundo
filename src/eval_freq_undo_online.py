"""Controlled 3-way benchmark: actual forward FreqUndo vs offline FreqUndo-Reverse vs OnlineFreqUndo.

Fixes the Phase 2 timing inconsistency (`forward_on_rows` previously rebuilt `old = set(...)`
inside the inner `for d in active:` loop, making it slower than end-to-end `build_freq_undo_index`):
  - `forward_idx_fair` pre-builds `read_docs[t]` ONCE per event (exact match to `src/eval_freq_undo.py`).
  - Runs `gc.collect()` + 1 warmup call before repeated timings (`N_REPEATS = 7`).
  - Reports BOTH index-only AND end-to-end construction costs (including shortlist extraction).
  - Reports `min / median / p95 / max`, `tracemalloc` peak KB, AND `append_us_p50/p95/max` for Online.
  - Verifies exact equality of all 3 builders AND checks first-change index + final counts vs brute force.

Writes ONLY to `results/frequndo_online_results.json` (leaves all earlier Phase 1 & 2 JSONs untouched).
"""

import gc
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
from freq_undo_online import online_first_changes
from freq_undo_reverse import extract_shortlist_rows, first_changes, first_changes_compact
from sentence_transformers import SentenceTransformer

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "results"
N_REPEATS = 7


def forward_idx_fair(rows, k: int):
    """Exact posting-list forward FreqUndo with pre-cached `read_docs[d]` (matches eval_freq_undo.py)."""
    owners = defaultdict(set)
    read_docs = {}
    end = len(rows)
    first = [end] * end
    visits = 0
    for t, row in enumerate(rows):
        winners = row[:k]
        losers = row[k:]
        if losers:
            vuln = {i: down for i, _, down in winners if down < losers[0][1]}
            if vuln:
                active = set().union(*(owners[w] for w in vuln))
                visits += len(active)
                for d in active:
                    old = read_docs[d]
                    weakest = min(vuln[i] for i in old if i in vuln)
                    if any((down if i in old else key) > weakest for i, key, down in losers):
                        first[d] = t
                        for i in old:
                            owners[i].discard(d)
                        del read_docs[d]
        w_set = {i for i, _, _ in winners}
        read_docs[t] = w_set
        for i in w_set:
            owners[i].add(t)
    return first, visits


def timed_controlled(fn, repeats: int = N_REPEATS):
    gc.collect()
    out = fn()  # warmup
    times = []
    for _ in range(repeats):
        gc.collect()
        t0 = time.perf_counter_ns()
        out = fn()
        times.append((time.perf_counter_ns() - t0) / 1e6)
    ts = sorted(times)
    p95_idx = min(len(ts) - 1, math.ceil(0.95 * len(ts)) - 1)
    return out, {
        "median_ms": round(float(statistics.median(ts)), 4),
        "p95_ms": round(float(ts[p95_idx]), 4),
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
    for c_ids, c_sims in stream_cands:
        bc.append(cnt.copy())
        hits = rank_freq(c_ids, c_sims, cnt, k, w_freq)
        ev.append(hits)
        for i in hits:
            cnt[i] += 1
    return bc, ev


def verify_bf(events, before_c, stream_cands, k: int, w_freq: float, first_list, sample_d=None):
    stop = len(events) - 1
    d_iter = range(stop - 1) if sample_d is None else sample_d
    checked = 0
    for d in d_iter:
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
        assert np.array_equal(rep, ref), f"FINAL COUNT MISMATCH d={d}"
    return checked


def bench_block():
    print("\n=== 1. Block Worst Case (controlled GC + pre-cached forward_idx_fair) ===", flush=True)
    out = []
    for T in (9, 30, 60, 120, 300, 600, 1200, 2400):
        cands, r = make_quadratic_trace(T, w_freq=0.5, k=2)
        bc, ev = build_trace(cands, np.zeros(4, dtype=np.int32), 2, 0.5)
        end = len(ev) - 1
        srows, row_ms = extract_shortlist_rows(ev, bc, cands, 2, 0.5)
        reps = 5 if T >= 1200 else N_REPEATS

        (fwd_map, fwd_st), fe = timed_controlled(lambda: build_freq_undo_index(ev, bc, cands, 2, 0.5), repeats=reps)
        (fwd_list, f_vis), fi = timed_controlled(lambda: forward_idx_fair(srows, 2), repeats=reps)
        rev_d, rd = timed_controlled(lambda: first_changes(srows, 2), repeats=reps)
        (onl_list, onl_st), oi = timed_controlled(lambda: online_first_changes(srows, 2, track_append_ns=False), repeats=reps)
        _, onl_lat = online_first_changes(srows, 2, track_append_ns=True)

        assert [fwd_map.get(d, end) for d in range(end)] == fwd_list == rev_d == onl_list
        assert fwd_st["cand_checks"] == f_vis == r * r + (r - 1)
        assert onl_st["visits"] == 2 * r - 1
        assert onl_st["visits"] <= onl_st["bound_tight"]

        if T <= 120:
            bf = verify_bf(ev, bc, cands, 2, 0.5, onl_list)
        else:
            bf = verify_bf(ev, bc, cands, 2, 0.5, onl_list, sample_d=sorted({0, r - 1, r, r + 1, end // 2, end - 3, end - 2}))

        pk_f = peak_kb(lambda: forward_idx_fair(srows, 2))
        pk_r = peak_kb(lambda: first_changes(srows, 2))
        pk_o = peak_kb(lambda: online_first_changes(srows, 2))

        rec = {
            "T_target": T, "T_indexed": end, "r": r, "k": 2,
            "fwd_checks": f_vis, "online_visits": onl_st["visits"],
            "online_bound_tight": onl_st["bound_tight"],
            "brute_force_checked": bf, "mismatches": 0,
            "row_extract_ms": round(row_ms, 4),
            "fwd_actual_e2e": fe, "fwd_idx_fair": fi,
            "rev_dense_idx": rd, "online_idx": oi,
            "online_append_us": {k2: onl_lat[k2] for k2 in ("append_us_p50", "append_us_p95", "append_us_max")},
            "speedup_idx_rev_vs_fwd": round(fi["median_ms"] / max(1e-9, rd["median_ms"]), 2),
            "speedup_idx_onl_vs_fwd": round(fi["median_ms"] / max(1e-9, oi["median_ms"]), 2),
            "fwd_e2e_ge_fwd_idx_check": fe["median_ms"] >= fi["median_ms"],
            "peak_kb": {"forward_idx": pk_f, "reverse_dense": pk_r, "online_idx": pk_o},
        }
        out.append(rec)
        print(
            f"[BLOCK T={T:4d} fchk={f_vis:6d} ovis={onl_st['visits']:4d}] "
            f"idx: fwd={fi['median_ms']:7.4f} rev={rd['median_ms']:6.4f} ({rec['speedup_idx_rev_vs_fwd']:6.2f}x) "
            f"onl={oi['median_ms']:6.4f} ({rec['speedup_idx_onl_vs_fwd']:6.2f}x) | "
            f"e2e_fwd={fe['median_ms']:7.4f} (e2e>=idx:{rec['fwd_e2e_ge_fwd_idx_check']}) | "
            f"pkKB={pk_f}/{pk_r}/{pk_o} err=0",
            flush=True,
        )
    return out


def bench_real_suite(label: str, cands_all, n_docs: int, T: int, n_streams: int, k: int = 4, w_freq: float = 0.10, seed_base: int = 4000):
    bf_tot = f_chk_tot = o_vis_tot = o_bound_tot = 0
    row_ms_l, fe_l, fi_l, rd_l, rc_l, oi_l = [], [], [], [], [], []
    pk_f_l, pk_rd_l, pk_rc_l, pk_o_l = [], [], [], []
    ap_p50, ap_p95, ap_max = [], [], []
    for seed in range(n_streams):
        rng = random.Random(seed_base + seed)
        order = rng.sample(range(len(cands_all)), T + 1)
        sc = [cands_all[q] for q in order]
        bc, ev = build_trace(sc, np.array([rng.randint(0, 3) for _ in range(n_docs)], dtype=np.int32), k, w_freq)
        end = len(ev) - 1
        srows, row_ms = extract_shortlist_rows(ev, bc, sc, k, w_freq)
        row_ms_l.append(row_ms)

        (fwd_map, fwd_st), fe = timed_controlled(lambda: build_freq_undo_index(ev, bc, sc, k, w_freq))
        (fwd_list, f_vis), fi = timed_controlled(lambda: forward_idx_fair(srows, k))
        rev_d, rd = timed_controlled(lambda: first_changes(srows, k))
        rev_c, rc = timed_controlled(lambda: first_changes_compact(srows, k))
        (onl_list, onl_st), oi = timed_controlled(lambda: online_first_changes(srows, k, track_append_ns=False))
        _, onl_lat = online_first_changes(srows, k, track_append_ns=True)

        assert [fwd_map.get(d, end) for d in range(end)] == fwd_list == rev_d == rev_c == onl_list
        assert onl_st["visits"] <= onl_st["bound_tight"]
        f_chk_tot += f_vis
        o_vis_tot += onl_st["visits"]
        o_bound_tot += onl_st["bound_tight"]
        bf_tot += verify_bf(ev, bc, sc, k, w_freq, onl_list)

        fe_l.append(fe["median_ms"])
        fi_l.append(fi["median_ms"])
        rd_l.append(rd["median_ms"])
        rc_l.append(rc["median_ms"])
        oi_l.append(oi["median_ms"])
        ap_p50.append(onl_lat["append_us_p50"])
        ap_p95.append(onl_lat["append_us_p95"])
        ap_max.append(onl_lat["append_us_max"])

        pk_f_l.append(peak_kb(lambda: forward_idx_fair(srows, k)))
        pk_rd_l.append(peak_kb(lambda: first_changes(srows, k)))
        pk_rc_l.append(peak_kb(lambda: first_changes_compact(srows, k)))
        pk_o_l.append(peak_kb(lambda: online_first_changes(srows, k)))

    med = lambda xs: round(float(statistics.median(xs)), 4)
    rm, fem, fim, rdm, rcm, oim = med(row_ms_l), med(fe_l), med(fi_l), med(rd_l), med(rc_l), med(oi_l)
    rec = {
        "label": label, "n_docs": n_docs, "T": T, "k": k, "w_freq": w_freq, "n_streams": n_streams,
        "fwd_checks_per_event": round(f_chk_tot / (n_streams * T), 3),
        "online_visits_per_event": round(o_vis_tot / (n_streams * T), 3),
        "online_max_bound_ratio": round(o_vis_tot / max(1, o_bound_tot), 4),
        "brute_force_verified": bf_tot, "mismatches": 0,
        "row_extract_ms": rm,
        "fwd_actual_e2e_ms": fem,
        "fwd_idx_fair_ms": fim,
        "rev_dense_idx_ms": rdm,
        "rev_compact_idx_ms": rcm,
        "online_idx_ms": oim,
        "speedup_idx_rev_vs_fwd": round(fim / max(1e-9, rdm), 2),
        "speedup_idx_onl_vs_fwd": round(fim / max(1e-9, oim), 2),
        "speedup_idx_onl_vs_rev": round(rdm / max(1e-9, oim), 2),
        "online_append_us_median": {
            "p50": round(float(statistics.median(ap_p50)), 2),
            "p95": round(float(statistics.median(ap_p95)), 2),
            "max": round(float(max(ap_max)), 2),
        },
        "peak_kb_median": {
            "forward_idx": round(float(statistics.median(pk_f_l)), 2),
            "reverse_dense": round(float(statistics.median(pk_rd_l)), 2),
            "reverse_compact": round(float(statistics.median(pk_rc_l)), 2),
            "online_idx": round(float(statistics.median(pk_o_l)), 2),
        },
    }
    print(
        f"[{label:<29} k={k:2d} fchk={rec['fwd_checks_per_event']:4.2f} ovis={rec['online_visits_per_event']:4.2f}] "
        f"idx: fwd={fim:.4f} rev={rdm:.4f} ({rec['speedup_idx_rev_vs_fwd']:.2f}x) "
        f"onl={oim:.4f} ({rec['speedup_idx_onl_vs_fwd']:.2f}x vs fwd, {rec['speedup_idx_onl_vs_rev']:.2f}x vs rev) | "
        f"pkKB={rec['peak_kb_median']['forward_idx']}/{rec['peak_kb_median']['reverse_dense']}/{rec['peak_kb_median']['online_idx']} "
        f"bf={bf_tot} err=0",
        flush=True,
    )
    return rec


def bench_spike():
    print("\n=== 4. Single-Append Latency Spike Test (T=2,000, k=2) ===", flush=True)
    T = 2000
    w_sp = 0.1
    f_hi = w_sp * math.log1p(T - 1)
    f_lo = w_sp * math.log1p(T - 2)
    s2 = 1.0 + 0.5 * (f_hi + f_lo)
    cands = [
        (np.array([0, 1], dtype=np.int32), np.array([1.0, 1.0], dtype=np.float64))
    ] * (T - 1) + [
        (np.array([0, 1, 2], dtype=np.int32), np.array([1.0, 1.0, s2], dtype=np.float64)),
        (np.array([2, 1], dtype=np.int32), np.array([100.0, 1.0], dtype=np.float64)),
    ]
    bc, ev = build_trace(cands, np.zeros(3, dtype=np.int32), 2, w_sp)
    srows, _ = extract_shortlist_rows(ev, bc, cands, 2, w_sp)
    first_o, st_o = online_first_changes(srows, 2, track_append_ns=True)
    assert st_o["visits"] == T - 1, f"got visits={st_o['visits']}"
    assert first_o[:-1] == [T - 1] * (T - 1)
    print(
        f"[SPIKE T={T}] total_visits={st_o['visits']} (bound={st_o['bound_tight']}) | "
        f"append_us p50={st_o['append_us_p50']} p95={st_o['append_us_p95']} max={st_o['append_us_max']} "
        f"(ratio max/p50={st_o['append_us_max']/max(1e-6, st_o['append_us_p50']):.1f}x)",
        flush=True,
    )
    return {"T": T, "k": 2, **st_o, "max_over_p50": round(st_o["append_us_max"] / max(1e-6, st_o["append_us_p50"]), 1)}


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    block_res = bench_block()

    print("\n=== 2. Real BEIR (SciFact & NFCorpus x 3 embeddings, k=4, T=128) ===", flush=True)
    beir_res = []
    beir_bge = {}
    beir_n = {}
    for ds in ("scifact", "nfcorpus"):
        _, doc_texts, q_texts, _ = load_beir(ds)
        beir_n[ds] = len(doc_texts)
        for tag, repo, qp, dp in EMB_MODELS:
            cands = encode_cands(ds, repo, qp, dp, doc_texts, q_texts, device)
            if tag == "bge-small-en-v1.5":
                beir_bge[ds] = cands
            beir_res.append(bench_real_suite(f"{ds}/{tag}", cands, len(doc_texts), 128, 10, 4, 0.10, 4000))

    print("\n=== 3. Real Multi-Session Conversational (LoCoMo & LongMemEval, k=4, T=96) ===", flush=True)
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

    spike_res = bench_spike()

    print("\n=== 5. Real-Corpus k Sweep (SciFact & NFCorpus, bge-small, T=256, k in 1,2,4,8,16) ===", flush=True)
    ksweep_res = []
    for ds in ("scifact", "nfcorpus"):
        for k in (1, 2, 4, 8, 16):
            ksweep_res.append(bench_real_suite(f"ksweep_{ds}", beir_bge[ds], beir_n[ds], 256, 3, k, 0.10, 17000 + k))

    out = {
        "n_repeats": N_REPEATS,
        "block_worstcase": block_res,
        "real_beir": beir_res,
        "real_conversational": conv_res,
        "single_append_spike": spike_res,
        "real_k_sweep": ksweep_res,
    }
    out_path = OUT_DIR / "frequndo_online_results.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    total_bf = (
        sum(r["brute_force_checked"] for r in block_res)
        + sum(r["brute_force_verified"] for r in beir_res)
        + sum(r["brute_force_verified"] for r in conv_res)
        + sum(r["brute_force_verified"] for r in ksweep_res)
    )
    print(f"\nDONE! Total brute-force verified omissions (index + final state): {total_bf}, mismatches: 0. Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
