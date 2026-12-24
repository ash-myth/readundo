"""Phase 6 Audit: Checkpoint ablation (NoCheckpoint, RawRows) on real corpora, T=10k-100k,
checkpoint-activation sweep, deletion-frequency crossovers, and retained vs incremental memory.

Compares six exact cumulative-frequency algorithms on identical precomputed top-2k rows:
  - forward       : `fwd_inline_on_rows` (posting-list online baseline)
  - reverse_dense : `src/freq_undo_reverse.py:first_changes` (offline baseline)
  - budget_k      : `QuadraticTimeFreqUndo` (B=k)
  - budget_k2     : `BudgetFreqUndo` (B=k^2)
  - no_checkpoint : `NoCheckpoint` (identical code to Budget, threshold disabled)
  - raw_rows      : `RawRows` (defer loser comparisons to lookup; retains row[k:] references)

Reports BOTH:
  - `peak_kib` (incremental tracemalloc during build with rows already resident)
  - `reachable_kib` (distinct reachable Python object bytes, incl. retained row[k:] triples!)
  - `distinct_checkpoints` (deduplicated by id(link) where p[0][-1] is not None)
  - `links_traversed`, `cond_label_tests`, `terminals_uncond`, `terminals_k_cond`, `P`
  - `lookup_mean_us`, `lookup_p95_us`, `lookup_max_us` over identical sampled query IDs
  - Total cost `build_ms + f * T * lookup_mean_us / 1000` for f in {0.001, 0.01, 0.05, 0.25, 1.0}

Writes ONLY to `results/phase6_audit_results.json` (Phases 1-6 files untouched).
"""

import gc
import json
import math
import pathlib
import random
import statistics
import sys
import time
import tracemalloc
from collections import Counter

import numpy as np
import torch

from bench_freq_undo_timing_fix import fwd_inline_on_rows
from eval_architectures_and_embeddings import EMB_MODELS, encode_cands
from eval_conv_benchmarks import load_locomo, load_longmemeval_oracle
from eval_freq_undo import rank_freq
from eval_real_embeddings import build_candidates, load_beir
from freq_undo_budget import BudgetFreqUndo, QuadraticTimeFreqUndo
from freq_undo_reverse import extract_shortlist_rows, first_changes
from raw_baselines import NoCheckpoint, RawRows
from sentence_transformers import SentenceTransformer

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "results"
DEL_FREQS = (0.001, 0.01, 0.05, 0.25, 1.0)


def pct(vals, p):
    if not vals:
        return 0.0
    i = min(len(vals) - 1, max(0, math.ceil(p * len(vals)) - 1))
    return vals[i]


def object_footprint_kib(obj):
    """Iterative distinct reachable Python data-object footprint (matches Phase6Audit/retained.py)."""
    total = sys.getsizeof(obj) + sys.getsizeof(vars(obj))
    stack = list(vars(obj).values())
    seen = set()
    while stack:
        item = stack.pop()
        iid = id(item)
        if iid in seen:
            continue
        seen.add(iid)
        total += sys.getsizeof(item)
        if isinstance(item, (list, tuple)):
            stack.extend(item)
        elif isinstance(item, dict):
            stack.extend(item.keys())
            stack.extend(item.values())
    return round(total / 1024.0, 2)


def budget_stats(idx, T, queries):
    """Distinct checkpoints, terminals, links traversed, and conditional label tests."""
    distinct_ckpts = len({
        id(p) for ev in idx.history[:T] for _, p in ev
        if p[0] is not None and p[0][-1] is not None
    })
    links_seen = set()
    term_count = 0
    P_est = 0
    for ev in idx.history[:T]:
        for _, p in ev:
            cur = p
            while cur is not None and cur[0] is not None:
                cid = id(cur)
                if cid in links_seen:
                    break
                links_seen.add(cid)
                t, ids, size, a, b, nxt, ckpt = cur[0]
                if size == 0:
                    term_count += 1
                    break
                P_est += max(1, b - a)
                cur = nxt

    # Measure per-query traversal counts on `queries`
    link_counts, label_counts = [], []
    for d in queries:
        winners = idx.history[d]
        for w, _ in winners:
            idx.mark[w] = True
        best = idx.t
        l_vis = 0
        c_lbl = 0
        for _, link in winners:
            initial = True
            while link[0] is not None:
                t, ids, size, a, b, nxt, checkpoint = link[0]
                if t >= best:
                    break
                l_vis += 1
                if initial:
                    a, b = 0, size
                    initial = False
                if not size:
                    best = t
                    break
                hit = False
                for i in range(a, b):
                    c_lbl += 1
                    if not idx.mark[ids[i]]:
                        hit = True
                        break
                if hit:
                    best = t
                    break
                if checkpoint is not None:
                    for _, cell in checkpoint:
                        if cell[0] is not None:
                            x, t2 = cell[0]
                            c_lbl += 1
                            if t2 < best and not idx.mark[x]:
                                best = t2
                    break
                link = nxt
        for w, _ in winners:
            idx.mark[w] = False
        link_counts.append(l_vis)
        label_counts.append(c_lbl)

    link_counts.sort()
    label_counts.sort()
    return {
        "distinct_checkpoints": distinct_ckpts,
        "terminal_records": term_count,
        "P_dedup": P_est,
        "links_per_query_mean": round(sum(link_counts) / max(1, len(link_counts)), 2),
        "links_per_query_max": link_counts[-1] if link_counts else 0,
        "labels_per_query_mean": round(sum(label_counts) / max(1, len(label_counts)), 2),
        "labels_per_query_max": label_counts[-1] if label_counts else 0,
    }


def eval_stream_6way(rows, n_docs, k, queries, reps=7, measure_reachable=True, check_fwd_rev=True, bc=None, sc=None, ev=None, w_freq=None):
    T = len(rows)
    rng = random.Random(1417)
    algos = [
        ("budget_k", QuadraticTimeFreqUndo),
        ("budget_k2", BudgetFreqUndo),
        ("no_checkpoint", NoCheckpoint),
        ("raw_rows", RawRows),
    ]

    def build(cls):
        idx = cls(n_docs, k, T)
        for row in rows:
            idx.append(row)
        return idx

    # Reference answers & correctness check across all 6
    ref_idx = build(BudgetFreqUndo)
    truth = [ref_idx.first(d) for d in queries]
    truth_norm = [T if v is None else v for v in truth]
    bk2_diag = budget_stats(ref_idx, T, queries)
    del ref_idx

    bk_idx_d = build(QuadraticTimeFreqUndo)
    bk_diag = budget_stats(bk_idx_d, T, queries)
    assert [bk_idx_d.first(d) for d in queries] == truth
    del bk_idx_d

    fwd_ms, fwd_pk, rev_ms, rev_pk, fwd_checks = None, None, None, None, None
    if check_fwd_rev:
        gc.disable()
        try:
            fwd_out, fwd_checks = fwd_inline_on_rows(rows, k)
            ts = []
            for _ in range(min(reps, 5)):
                t0 = time.perf_counter_ns()
                fwd_out, fwd_checks = fwd_inline_on_rows(rows, k)
                ts.append((time.perf_counter_ns() - t0) / 1e6)
            fwd_ms = round(float(statistics.median(ts)), 4)

            rev_out = first_changes(rows, k)
            ts = []
            for _ in range(min(reps, 5)):
                t0 = time.perf_counter_ns()
                rev_out = first_changes(rows, k)
                ts.append((time.perf_counter_ns() - t0) / 1e6)
            rev_ms = round(float(statistics.median(ts)), 4)
        finally:
            gc.enable()
        assert [fwd_out[d] for d in queries] == truth_norm
        assert [rev_out[d] for d in queries] == truth_norm

        gc.collect(); tracemalloc.start()
        _tmp = fwd_inline_on_rows(rows, k)
        _, fp = tracemalloc.get_traced_memory()
        tracemalloc.stop(); del _tmp
        fwd_pk = round(fp / 1024.0, 2)

        gc.collect(); tracemalloc.start()
        _tmp = first_changes(rows, k)
        _, rp = tracemalloc.get_traced_memory()
        tracemalloc.stop(); del _tmp
        rev_pk = round(rp / 1024.0, 2)

    # Optional brute-force spot verification on first query subset
    bf_checked = 0
    if bc is not None and sc is not None and ev is not None:
        for d in queries[:32]:
            if d >= T - 1:
                continue
            ref = bc[d].copy()
            obs = T
            for t in range(d + 1, T):
                hits = rank_freq(sc[t][0], sc[t][1], ref, k, w_freq)
                if obs == T and set(hits) != set(ev[t]):
                    obs = t
                    break
                for i in hits:
                    ref[i] += 1
            assert truth_norm[queries.index(d)] == obs
            bf_checked += 1

    # Memory (incremental peak + optional reachable footprint)
    peaks, rets, reach = {}, {}, {}
    for name, cls in algos:
        gc.collect()
        tracemalloc.start()
        idx = build(cls)
        cur, pk = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        peaks[name] = round(pk / 1024.0, 2)
        rets[name] = round(cur / 1024.0, 2)
        assert [idx.first(d) for d in queries] == truth
        if measure_reachable:
            reach[name] = object_footprint_kib(idx)
        del idx

    # Timed rounds (randomized order, GC disabled, separate build & lookup)
    bld_ts = {name: [] for name, _ in algos}
    lkp_mean_ts = {name: [] for name, _ in algos}
    q_lat_last = {}
    gc.collect()
    gc.disable()
    try:
        for rep in range(reps + 1):
            for name, cls in rng.sample(algos, len(algos)):
                t0 = time.perf_counter_ns()
                idx = build(cls)
                t1 = time.perf_counter_ns()
                if rep == reps:
                    ql = []
                    ans = []
                    for d in queries:
                        qa = time.perf_counter_ns()
                        ans.append(idx.first(d))
                        ql.append((time.perf_counter_ns() - qa) / 1000.0)
                    t2 = t1 + int(sum(ql) * 1000)
                    ql.sort()
                    q_lat_last[name] = {
                        "p50_us": round(pct(ql, 0.50), 2),
                        "p95_us": round(pct(ql, 0.95), 2),
                        "max_us": round(ql[-1] if ql else 0.0, 2),
                    }
                else:
                    ans = [idx.first(d) for d in queries]
                    t2 = time.perf_counter_ns()
                assert ans == truth
                if rep > 0:
                    bld_ts[name].append((t1 - t0) / 1e6)
                    lkp_mean_ts[name].append((t2 - t1) / 1e3 / max(1, len(queries)))
                del idx
    finally:
        gc.enable()

    build_ms = {nm: round(float(statistics.median(bld_ts[nm])), 4) for nm, _ in algos}
    lookup_mean_us = {nm: round(float(statistics.median(lkp_mean_ts[nm])), 4) for nm, _ in algos}
    if check_fwd_rev:
        build_ms["fwd"] = fwd_ms
        build_ms["rev"] = rev_ms
        peaks["fwd"] = fwd_pk
        peaks["rev"] = rev_pk
        lookup_mean_us["fwd"] = 0.0
        lookup_mean_us["rev"] = 0.0

    # Total cost = build_ms + f * T * lookup_mean_us / 1000
    total_cost = {}
    for f in DEL_FREQS:
        fk = str(f)
        total_cost[fk] = {
            nm: round(build_ms[nm] + f * T * lookup_mean_us[nm] / 1000.0, 4)
            for nm in build_ms
        }

    return {
        "T": T, "k": k, "n_queries": len(queries), "bf_checked": bf_checked,
        "fwd_checks": fwd_checks,
        "build_ms": build_ms,
        "lookup_mean_us": lookup_mean_us,
        "lookup_last_dist_us": q_lat_last,
        "peak_kib": peaks,
        "retained_kib": rets,
        "reachable_kib": reach,
        "diag_budget_k": bk_diag,
        "diag_budget_k2": bk2_diag,
        "total_cost_ms_by_del_freq": total_cost,
        "mismatches": 0,
    }


def make_rows_from_cands(cands_all, n_docs, T, k, w_freq, seed, sampling="without_replacement", pool_limit=None, keep_bc=True):
    rng = random.Random(seed)
    m = len(cands_all) if pool_limit is None else min(pool_limit, len(cands_all))
    n_events = T + 1  # extract_shortlist_rows emits len(sc) - 1 rows
    if sampling == "without_replacement":
        order = rng.sample(range(m), n_events)
    elif sampling == "uniform_replace":
        order = [rng.randrange(m) for _ in range(n_events)]
    elif sampling == "zipf_1.2":
        weights = [1.0 / ((i + 1) ** 1.2) for i in range(m)]
        order = rng.choices(range(m), weights=weights, k=n_events)
    elif sampling == "zipf_1.8":
        weights = [1.0 / ((i + 1) ** 1.8) for i in range(m)]
        order = rng.choices(range(m), weights=weights, k=n_events)
    else:
        raise ValueError(sampling)
    cnt = np.array([rng.randint(0, 3) for _ in range(n_docs)], dtype=np.int32)
    if not keep_bc:
        # Streaming path avoids storing O(T * N) count copies at T=10k-100k.
        rows = []
        for idx_ev in range(T):
            ci, cs = cands_all[order[idx_ev]]
            scores = cs + w_freq * np.log1p(cnt[ci])
            m_short = min(2 * k, len(ci))
            short_pos = np.argsort(-scores, kind="stable")[:m_short]
            row = []
            for sp in short_pos:
                sp_i = int(sp)
                doc_i = int(ci[sp_i])
                c_val = int(cnt[doc_i])
                orig_key = (float(scores[sp_i]), -sp_i)
                down_key = (float(cs[sp_i]) + w_freq * math.log1p(max(0, c_val - 1)), -sp_i)
                row.append((doc_i, orig_key, down_key))
            rows.append(row)
            for doc_i, _, _ in row[:k]:
                cnt[doc_i] += 1
        return rows, None, None, None
    sc = [cands_all[q] for q in order]
    bc, ev = [], []
    for ci, cs in sc:
        bc.append(cnt.copy())
        hits = rank_freq(ci, cs, cnt, k, w_freq)
        ev.append(hits)
        for i in hits:
            cnt[i] += 1
    rows, _ = extract_shortlist_rows(ev, bc, sc, k, w_freq)
    return rows, bc, sc, ev


def bench_real_cell(label, cands_all, n_docs, T, k, n_streams, w_freq=0.10, seed_base=4000, sampling="without_replacement"):
    med_b, med_l, med_pk, med_rc, ck_k, ck_k2 = [], [], [], [], [], []
    lbl_k, lbl_k2, fchk_l, u_l, m_l = [], [], [], [], []
    bf_tot = 0
    reps = 5 if T <= 256 else 3
    for s in range(n_streams):
        rows, bc, sc, ev = make_rows_from_cands(cands_all, n_docs, T, k, w_freq, seed_base + s, sampling)
        rng_q = random.Random(1417 + s)
        queries = rng_q.sample(range(T), min(T, 128))
        cnt = Counter(w for r in rows for w, _, _ in r[:k])
        u_l.append(len(cnt)); m_l.append(sum(cnt.values()))
        res = eval_stream_6way(
            rows, n_docs, k, queries, reps=reps, measure_reachable=(s == 0),
            check_fwd_rev=True, bc=(bc if s == 0 else None), sc=(sc if s == 0 else None),
            ev=(ev if s == 0 else None), w_freq=w_freq,
        )
        bf_tot += res["bf_checked"]
        med_b.append(res["build_ms"]); med_l.append(res["lookup_mean_us"])
        med_pk.append(res["peak_kib"])
        if res["reachable_kib"]:
            med_rc.append(res["reachable_kib"])
        ck_k.append(res["diag_budget_k"]["distinct_checkpoints"])
        ck_k2.append(res["diag_budget_k2"]["distinct_checkpoints"])
        lbl_k.append(res["diag_budget_k"]["labels_per_query_mean"])
        lbl_k2.append(res["diag_budget_k2"]["labels_per_query_mean"])
        fchk_l.append(res["fwd_checks"])

    def med_dict(ds):
        keys = ds[0].keys()
        return {k0: round(float(statistics.median(d[k0] for d in ds)), 4) for k0 in keys}

    rec = {
        "label": label, "N": n_docs, "T": T, "k": k, "w_freq": w_freq,
        "sampling": sampling, "n_streams": n_streams, "bf_checked": bf_tot,
        "avg_U": round(float(statistics.mean(u_l)), 1),
        "avg_M_over_U": round(float(statistics.mean(m_l)) / max(1.0, float(statistics.mean(u_l))), 2),
        "fwd_checks_med": round(float(statistics.median(fchk_l)), 1),
        "build_ms": med_dict(med_b),
        "lookup_mean_us": med_dict(med_l),
        "peak_kib": med_dict(med_pk),
        "reachable_kib": med_dict(med_rc),
        "ckpt_k_med": round(float(statistics.median(ck_k)), 1),
        "ckpt_k2_med": round(float(statistics.median(ck_k2)), 1),
        "labels_mean_k_med": round(float(statistics.median(lbl_k)), 2),
        "labels_mean_k2_med": round(float(statistics.median(lbl_k2)), 2),
    }
    b, l, pk, rc = rec["build_ms"], rec["lookup_mean_us"], rec["peak_kib"], rec["reachable_kib"]
    print(
        f"[{label:<28} k={k:2d} ck={rec['ckpt_k_med']:.0f}/{rec['ckpt_k2_med']:.0f}] "
        f"lkp(us) bk2={l['budget_k2']:.2f} nock={l['no_checkpoint']:.2f} raw={l['raw_rows']:.2f} | "
        f"pkKiB bk2={pk['budget_k2']:.0f} raw={pk['raw_rows']:.0f} | "
        f"rchKiB bk2={rc['budget_k2']:.0f} raw={rc['raw_rows']:.0f} err=0",
        flush=True,
    )
    return rec


def bench_synthetic_repeated():
    print("\n=== 1. Synthetic Repeated-Rival Control Check (T=128..4096, k=2) ===", flush=True)
    out = []
    for T in (128, 512, 2048, 4096):
        seed = [(0, (1.0, 0), (1.0, 0)), (1, (0.0, -1), (0.0, -1))]
        rows = [seed] * (T // 2) + [
            [(2, (3.0, -2), (3.0 if i == 0 else 2.0, -2)), (0, (1.0, 0), (0.0, 0)), (1, (0.5, -1), (-0.5, -1))]
            for i in range(T - T // 2)
        ]
        rng = random.Random(1417)
        queries = rng.sample(range(T), min(T, 128))
        res = eval_stream_6way(rows, 3, 2, queries, reps=15, measure_reachable=True, check_fwd_rev=True)
        assert res["diag_budget_k2"]["distinct_checkpoints"] == T // 8
        out.append(res)
        l = res["lookup_mean_us"]
        print(
            f"[REPEAT T={T:4d} ck={res['diag_budget_k2']['distinct_checkpoints']:3d}] "
            f"lkp(us): bk2={l['budget_k2']:.2f} nock={l['no_checkpoint']:.2f} raw={l['raw_rows']:.2f} "
            f"({l['no_checkpoint']/max(1e-9, l['budget_k2']):.1f}x vs nock, {l['raw_rows']/max(1e-9, l['budget_k2']):.1f}x vs raw) err=0",
            flush=True,
        )
    return out


def bench_long_scale(beir_bge, beir_n):
    print("\n=== 4. Long Real-Corpus Scale (T=10,000, 50,000, 100,000, k=4) ===", flush=True)
    out = []
    configs = [
        ("scifact", 10000, "uniform_replace", 0.10, True),
        ("scifact", 10000, "zipf_1.2", 0.10, True),
        ("scifact", 10000, "zipf_1.2", 0.30, True),
        ("nfcorpus", 10000, "uniform_replace", 0.10, True),
        ("nfcorpus", 10000, "zipf_1.2", 0.10, True),
        ("scifact", 50000, "uniform_replace", 0.10, False),
        ("scifact", 50000, "zipf_1.2", 0.10, False),
        ("nfcorpus", 50000, "zipf_1.2", 0.10, False),
        ("scifact", 100000, "uniform_replace", 0.10, False),
        ("scifact", 100000, "zipf_1.2", 0.10, False),
    ]
    for ds, T, sampling, wf, meas_reach in configs:
        rows, _, _, _ = make_rows_from_cands(beir_bge[ds], beir_n[ds], T, 4, wf, 31000, sampling, keep_bc=False)
        rng_q = random.Random(1417)
        queries = rng_q.sample(range(T), 256)
        reps = 3 if T <= 50000 else 2
        res = eval_stream_6way(
            rows, beir_n[ds], 4, queries, reps=reps,
            measure_reachable=meas_reach, check_fwd_rev=(T <= 50000),
        )
        res.update({"dataset": ds, "sampling": sampling, "w_freq": wf})
        out.append(res)
        b, l, pk = res["build_ms"], res["lookup_mean_us"], res["peak_kib"]
        rc = res["reachable_kib"]
        rc_str = f"rch(bk2/raw)={rc['budget_k2']:.0f}/{rc['raw_rows']:.0f}" if meas_reach else "rch=skipped"
        print(
            f"[LONG {ds:<8} T={T:6d} {sampling:<15} w={wf:.2f}] "
            f"ck={res['diag_budget_k']['distinct_checkpoints']}/{res['diag_budget_k2']['distinct_checkpoints']} | "
            f"bld(ms) f={b.get('fwd','-')} r={b.get('rev','-')} bk2={b['budget_k2']:.1f} nock={b['no_checkpoint']:.1f} raw={b['raw_rows']:.1f} | "
            f"lkp(us) bk2={l['budget_k2']:.2f} nock={l['no_checkpoint']:.2f} raw={l['raw_rows']:.2f} | "
            f"pk(bk2/raw)={pk['budget_k2']:.0f}/{pk['raw_rows']:.0f} {rc_str} err=0",
            flush=True,
        )
    return out


def bench_activation_sweep(beir_bge, beir_n):
    print("\n=== 5. Checkpoint Activation Sweep (SciFact & NFCorpus, T=10,000, pool/w_freq) ===", flush=True)
    out = []
    configs = [
        ("scifact", 4, 16, "zipf_1.2", 0.10),
        ("scifact", 4, 16, "zipf_1.8", 0.30),
        ("scifact", 4, 16, "zipf_1.8", 1.00),
        ("scifact", 4, 16, "zipf_1.8", 3.00),
        ("scifact", 4, 64, "zipf_1.2", 1.00),
        ("scifact", 4, 300, "zipf_1.2", 1.00),
        ("scifact", 16, 16, "zipf_1.2", 0.10),
        ("scifact", 16, 16, "zipf_1.2", 1.00),
        ("nfcorpus", 4, 16, "zipf_1.2", 0.10),
        ("nfcorpus", 4, 16, "zipf_1.8", 1.00),
        ("nfcorpus", 4, 16, "zipf_1.8", 3.00),
        ("nfcorpus", 16, 16, "zipf_1.2", 1.00),
    ]
    for ds, k, pool_lim, sampling, wf in configs:
        rows, _, _, _ = make_rows_from_cands(beir_bge[ds], beir_n[ds], 10000, k, wf, 42000, sampling, pool_limit=pool_lim, keep_bc=False)
        rng_q = random.Random(1417)
        queries = rng_q.sample(range(10000), 256)
        res = eval_stream_6way(
            rows, beir_n[ds], k, queries, reps=3,
            measure_reachable=True, check_fwd_rev=True,
        )
        res.update({"dataset": ds, "pool_limit": pool_lim, "sampling": sampling, "w_freq": wf})
        out.append(res)
        b, l, pk = res["build_ms"], res["lookup_mean_us"], res["peak_kib"]
        ck1 = res["diag_budget_k"]["distinct_checkpoints"]
        ck2 = res["diag_budget_k2"]["distinct_checkpoints"]
        print(
            f"[ACT {ds:<8} k={k:2d} Q={pool_lim:3d} {sampling} w={wf:.2f}] "
            f"ck={ck1}/{ck2} P={res['diag_budget_k2']['P_dedup']:6d} | "
            f"lkp(us) bk={l['budget_k']:.2f} bk2={l['budget_k2']:.2f} nock={l['no_checkpoint']:.2f} raw={l['raw_rows']:.2f} | "
            f"bld(ms) f={b['fwd']:.1f} bk2={b['budget_k2']:.1f} nock={b['no_checkpoint']:.1f} raw={b['raw_rows']:.1f} | "
            f"pk(f/bk2/raw)={pk['fwd']:.0f}/{pk['budget_k2']:.0f}/{pk['raw_rows']:.0f} err=0",
            flush=True,
        )
    return out


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    rep_res = bench_synthetic_repeated()

    print("\n=== 2. Real BEIR & Conversational Controls (T=128/96, k=4) ===", flush=True)
    beir_res, beir_bge, beir_n = [], {}, {}
    for ds in ("scifact", "nfcorpus"):
        _, doc_texts, q_texts, _ = load_beir(ds)
        beir_n[ds] = len(doc_texts)
        for tag, repo, qp, dp in EMB_MODELS:
            cands = encode_cands(ds, repo, qp, dp, doc_texts, q_texts, device)
            if tag == "bge-small-en-v1.5":
                beir_bge[ds] = cands
            beir_res.append(bench_real_cell(f"{ds}/{tag}", cands, len(doc_texts), 128, 4, 10, 0.10, 4000))

    conv_res = []
    emb_model = SentenceTransformer("BAAI/bge-small-en-v1.5", device=device, local_files_only=True)
    for cname, loader in [("locomo", load_locomo), ("longmemeval", load_longmemeval_oracle)]:
        docs, _, q_texts, _, _ = loader()
        d_emb = emb_model.encode(docs, batch_size=128, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
        q_emb = emb_model.encode(q_texts, batch_size=128, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
        cands = build_candidates(d_emb, q_emb, pool_size=100)
        conv_res.append(bench_real_cell(cname, cands, len(docs), 96, 4, 8, 0.10, 13000))
    del emb_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print("\n=== 3. Real-Corpus k Sweep Controls (T=256, k in 1,2,4,8,16) ===", flush=True)
    ksweep_res = []
    for ds in ("scifact", "nfcorpus"):
        for k in (1, 2, 4, 8, 16):
            ksweep_res.append(bench_real_cell(f"ksweep_{ds}", beir_bge[ds], beir_n[ds], 256, k, 3, 0.10, 17000 + k))

    long_res = bench_long_scale(beir_bge, beir_n)
    act_res = bench_activation_sweep(beir_bge, beir_n)

    out = {
        "synthetic_repeated": rep_res,
        "real_beir": beir_res,
        "real_conversational": conv_res,
        "real_k_sweep": ksweep_res,
        "long_scale_10k_100k": long_res,
        "activation_sweep": act_res,
    }
    out_path = OUT_DIR / "phase6_audit_results.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    bf_tot = sum(r["bf_checked"] for r in beir_res + conv_res + ksweep_res)
    print(f"\nDONE! Total brute-force spot checks + 6-way exactness: {bf_tot}, mismatches: 0. Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
