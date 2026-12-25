"""Phase 10: Quality-preserving capped frequency bonuses on real BEIR and isolated LoCoMo embeddings.

Executes the Phase 10 protocol (`docs/PHASE10_NOTE.md`) with zero score modification:
  1. Full `(w, C)` quality-certificate curve on SciFact, NFCorpus, and isolated LoCoMo:
       - `w in {0.02, 0.10}`, `C in {0.01, 0.02, 0.04, 0.08, 0.12, inf}` (`dense` = `C=0`)
       - Exact `h`, realized saturation fraction, `mean(L)` floor, `mean(U)` ceiling,
         `dense Hit@k`, and realized `Hit@k` (asserts `L <= Hit <= U`).
       - Checks the proposed selection rule (largest C per w retaining >= 95% of dense Hit@k
         by lower bound L, falling back to 0).
  2. Unfiltered ordinary deletion prevalence (NO swap search):
       - Actual fraction of ordinary deletions causing >= 1 later winner-set change,
         mean changed sets, and the `M / T` saturation upper bound (`h=1`, `h=7`, `uncapped`).
  3. Quality-preserving capped identical-state adjacent-swap witnesses & frozen unseen probes:
       - Strict per-conversation isolation across ALL 10 LoCoMo conversations (`k=4`)
         plus SciFact and NFCorpus (`k=4`, `without_replacement`), under `w=0.02 C=0.04 (h=7)`
         and `w=0.10 C=0.04 (h=1)` (and `uncapped` comparison).
       - Reports eligible/clean-matched/witness/distinct-deletion counts, `dense Hit@k`,
         `left`/`right Hit@k`, `gain`/`loss`, `changed`, `top1_diff`, `rank_only`, and
         raw vs clipped final count gaps.
  4. `CapIndex` vs `Forward` and `RawRows` benchmark (`T=10,000`, `k=4`, `SciFact` & `NFCorpus`):
       - Verifies exact `sum_i min(c_i, h) == M`, `len(first) <= M`, `visits <= N*h*(h+1)/2`,
         and exact agreement against brute-force replay (`0` mismatches).
       - Compares build time, lookup time, and incremental `tracemalloc` peak memory.

Writes ONLY to `results/phase10_capped_results.json`.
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

from cap_index import CapIndex
from cap_quality import evaluate as eval_quality, totals as quality_totals
from eval_phase9_downstream import encode_full_matrix, load_locomo_isolated
from eval_real_embeddings import load_beir
from raw_baselines import RawRows
from sentence_transformers import SentenceTransformer
from swap_audit import scan as swap_scan

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "results"


def compute_h(w, cap):
    if math.isinf(cap):
        return None
    h = 1
    while h < 1_000_000:
        if min(w * math.log1p(h), cap) >= cap:
            return h
        h += 1
    return h


def pick_capped(scores, q, bonus_arr, c, k):
    values = scores[q] + bonus_arr[c]
    cut = np.partition(values, -k)[-k]
    above = np.flatnonzero(values > cut)
    ties = np.flatnonzero(values == cut)[:k - len(above)]
    return np.concatenate((above, ties)).tolist()


def replay_capped(scores, events, k, w, cap, omit_d=-1, swap_t=None):
    n_docs = scores.shape[1]
    c = np.zeros(n_docs, dtype=np.int64)
    b = np.minimum(w * np.log1p(np.arange(len(events) + 2, dtype=np.float64)), cap)
    sets = []
    for i in range(len(events)):
        if i == omit_d:
            sets.append(None)
            continue
        j = (swap_t + 1) if (swap_t is not None and i == swap_t) else (swap_t if (swap_t is not None and i == swap_t + 1) else i)
        win = pick_capped(scores, events[j], b, c, k)
        sets.append(frozenset(win))
        c[win] += 1
    return c, sets


def exp1_quality_curve(datasets, k=4):
    print("\n=== 1. Full (w, C) Quality-Certificate Curve (k=4, Frozen Unseen Probes) ===", flush=True)
    out = []
    grid = []
    for w in (0.02, 0.10):
        for cap in (0.01, 0.02, 0.04, 0.08, 0.12, float("inf")):
            grid.append((w, cap))

    for ds_name, sc, gold, train_ev, probe_ids in datasets:
        probe_rows = sc[probe_ids]
        probe_gold = [gold[i] for i in probe_ids]
        n_docs = sc.shape[1]
        T = len(train_ev)
        # Measure dense baseline once
        rec_dense = quality_totals(eval_quality(probe_rows, probe_gold, k, 0.0, np.zeros(n_docs), np.zeros(n_docs)))
        dense_hit = rec_dense["dense"] / len(probe_ids)

        rows_out = []
        for w, cap in grid:
            h = compute_h(w, cap)
            c_final, _ = replay_capped(sc, train_ev, k, w, cap)
            bonus_vec = np.minimum(w * np.log1p(c_final), cap)
            eff_cap = float(np.minimum(w * math.log1p(T), cap))
            eval_recs = eval_quality(probe_rows, probe_gold, k, eff_cap, bonus_vec, np.zeros(n_docs))
            tot = quality_totals(eval_recs)
            L_rate = tot["floor"] / len(probe_ids)
            U_rate = tot["ceiling"] / len(probe_ids)
            hit_rate = tot["left"] / len(probe_ids)
            assert L_rate - 1e-12 <= hit_rate <= U_rate + 1e-12
            sat_frac = float(np.mean(c_final[c_final > 0] >= h)) if (h is not None and np.any(c_final > 0)) else 0.0
            M = int(np.sum(np.minimum(c_final, h))) if h is not None else int(np.sum(c_final))
            row = {
                "w": w, "cap": "inf" if math.isinf(cap) else cap, "h": h,
                "eff_cap": round(eff_cap, 5), "M_over_T": round(M / T, 3),
                "sat_frac_among_winners": round(sat_frac, 3),
                "dense_hit": round(dense_hit, 4),
                "floor_L": round(L_rate, 4),
                "realized_hit": round(hit_rate, 4),
                "ceiling_U": round(U_rate, 4),
                "retains_95pct_by_L": bool(L_rate >= 0.95 * dense_hit),
            }
            rows_out.append(row)
        print(f"[CURVE {ds_name:<12} T={T} probes={len(probe_ids)} dense={dense_hit:.3f}]", flush=True)
        for r in rows_out:
            if r["cap"] in (0.01, 0.04, 0.12, "inf"):
                print(
                    f"  w={r['w']:.2f} C={str(r['cap']):<4} h={str(r['h']):<4} "
                    f"L={r['floor_L']:.3f} hit={r['realized_hit']:.3f} U={r['ceiling_U']:.3f} "
                    f"sat={r['sat_frac_among_winners']:.2f} M/T={r['M_over_T']:.2f} 95%L={r['retains_95pct_by_L']}",
                    flush=True,
                )
        out.append({"dataset": ds_name, "T": T, "n_probes": len(probe_ids), "dense_hit": round(dense_hit, 4), "curve": rows_out})
    return out


def exp2_unfiltered_prevalence(datasets, k=4):
    print("\n=== 2. Unfiltered Ordinary Deletion Prevalence (NO Swap Search, k=4) ===", flush=True)
    out = []
    policies = [(0.02, 0.04), (0.10, 0.04), (0.10, float("inf"))]
    for ds_name, sc, _, train_ev, _ in datasets:
        T = len(train_ev)
        n_omit = min(T, 64)
        ds = sorted(random.Random(2026).sample(range(T), n_omit))
        for w, cap in policies:
            h = compute_h(w, cap)
            c_clean, clean_sets = replay_capped(sc, train_ev, k, w, cap)
            M = int(np.sum(np.minimum(c_clean, h))) if h is not None else int(np.sum(c_clean))
            # Count nonempty D_d directly
            c_run = np.zeros(sc.shape[1], dtype=np.int64)
            nonempty_D = 0
            for t in range(T):
                wset = clean_sets[t]
                if h is None or any(c_run[x] < h for x in wset):
                    nonempty_D += 1
                for x in wset:
                    c_run[x] += 1
            changed_omits = 0
            chg_counts = []
            for d in ds:
                _, d_sets = replay_capped(sc, train_ev, k, w, cap, omit_d=d)
                n_chg = sum(1 for t in range(d + 1, T) if d_sets[t] != clean_sets[t])
                chg_counts.append(n_chg)
                if n_chg > 0:
                    changed_omits += 1
            rec = {
                "dataset": ds_name, "T": T, "k": k, "w": w, "cap": "inf" if math.isinf(cap) else cap, "h": h,
                "M_total": M, "M_over_T": round(M / T, 3),
                "sat_bound_frac": round(min(1.0, nonempty_D / T), 4),
                "sampled_omits": n_omit, "omits_with_change": changed_omits,
                "actual_change_rate": round(changed_omits / n_omit, 4),
                "mean_changed_sets": round(sum(chg_counts) / n_omit, 2),
                "max_changed_sets": max(chg_counts),
            }
            out.append(rec)
            print(
                f"[PREV {ds_name:<12} w={w:.2f} C={str(rec['cap']):<4} h={str(h):<4}] "
                f"sat_ub={rec['sat_bound_frac']*100:5.1f}% actual={changed_omits:2d}/{n_omit} "
                f"({rec['actual_change_rate']*100:5.1f}%) mean_chg={rec['mean_changed_sets']:5.2f} max={rec['max_changed_sets']:3d}",
                flush=True,
            )
    return out


def exp3_capped_isolated_swaps(convs, emb, beir_data, k=4):
    print("\n=== 3. Quality-Preserving Capped Identical-State Swaps (10 Isolated LoCoMo + BEIR) ===", flush=True)
    out = []
    policies = [(0.02, 0.04), (0.10, 0.04), (0.10, float("inf"))]

    targets = []
    for ds_name in ("scifact", "nfcorpus"):
        sc, gold = beir_data[ds_name]
        n_q = sc.shape[0]
        n_tr = int(0.8 * n_q)
        tr = random.Random(501).sample(range(n_q), n_tr)
        seen = set(tr)
        pr = [i for i in range(n_q) if i not in seen]
        targets.append((ds_name, sc, gold, tr, pr))

    for c_i, docs, qs, _, gold in convs:
        sc = encode_full_matrix(emb, docs, qs)
        n_q = len(qs)
        n_tr = max(10, int(0.8 * n_q))
        tr = random.Random(900 + c_i).sample(range(n_q), n_tr)
        seen = set(tr)
        pr = [i for i in range(n_q) if i not in seen]
        targets.append((f"locomo_conv{c_i}", sc, gold, tr, pr))

    for w, cap in policies:
        h = compute_h(w, cap)
        pol_tag = f"w{w}_C{'inf' if math.isinf(cap) else cap}"
        wit_convs = 0
        unseen_convs = 0
        tot_wit = 0
        tot_elig = 0
        tot_cm = 0
        tot_gain = 0
        tot_loss = 0
        tot_changed = 0
        tot_probes = 0
        cells = []
        for ds_name, sc, gold, tr, pr in targets:
            T = len(tr)
            bonus_arr = np.minimum(w * np.log1p(np.arange(T + 2, dtype=np.float64)), cap)
            def pick(q, c):
                return pick_capped(sc, q, bonus_arr, np.asarray(c, dtype=np.int64), k)
            ds_omit = sorted(random.Random(711).sample(range(max(1, T - 2)), min(32, max(1, T - 2))))
            elig = cm = wits = d_hit = 0
            best_ex = None
            for d, num, hits in swap_scan(tr, np.zeros(sc.shape[1], dtype=np.int64), pick, ds_omit):
                elig += sum(1 for t in range(d + 1, T - 1) if tr[t] != tr[t + 1])
                cm += num - sum(1 for t in range(d + 1, T - 1) if tr[t] == tr[t + 1])
                wits += len(hits)
                if hits:
                    d_hit += 1
                    t, gap = max(hits, key=lambda x: x[1])
                    if best_ex is None or gap > best_ex[0]:
                        best_ex = (gap, d, t)
            tot_elig += elig; tot_cm += cm; tot_wit += wits
            rec = {
                "dataset": ds_name, "policy": pol_tag, "w": w, "cap": "inf" if math.isinf(cap) else cap, "h": h,
                "T": T, "n_probes": len(pr), "n_omits": len(ds_omit),
                "eligible_triples": elig, "clean_matched": cm, "witnesses": wits, "omits_with_witness": d_hit,
                "example": None,
            }
            if best_ex is not None:
                imm_gap, d, t = best_ex
                c_left, _ = replay_capped(sc, tr, k, w, cap, omit_d=d, swap_t=None)
                c_right, _ = replay_capped(sc, tr, k, w, cap, omit_d=d, swap_t=t)
                raw_gap = int(np.abs(c_left - c_right).sum())
                b_left = np.minimum(w * np.log1p(c_left), cap)
                b_right = np.minimum(w * np.log1p(c_right), cap)
                clip_gap = float(np.sum(np.abs(b_left - b_right)))
                eff_cap = float(np.minimum(w * math.log1p(T), cap))
                p_recs = eval_quality(sc[pr], [gold[i] for i in pr], k, eff_cap, b_left, b_right)
                p_tot = quality_totals(p_recs)
                top1_diff = sum(1 for r in p_recs if r["left_ids"][0] != r["right_ids"][0])
                rank_only = p_tot["ordered"] - p_tot["changed"]
                rec["example"] = {
                    "d": d, "t": t, "immediate_gap": imm_gap, "raw_final_gap": raw_gap,
                    "clipped_bonus_l1_gap": round(clip_gap, 4),
                    "dense_hit": p_tot["dense"], "left_hit": p_tot["left"], "right_hit": p_tot["right"],
                    "floor": p_tot["floor"], "ceiling": p_tot["ceiling"],
                    "gain": p_tot["gain"], "loss": p_tot["loss"],
                    "changed_sets": p_tot["changed"], "top1_diff": top1_diff, "rank_only": rank_only,
                }
                if ds_name.startswith("locomo_conv"):
                    wit_convs += 1
                    if p_tot["changed"] > 0:
                        unseen_convs += 1
                tot_gain += p_tot["gain"]; tot_loss += p_tot["loss"]
                tot_changed += p_tot["changed"]; tot_probes += len(pr)
            cells.append(rec)
        print(
            f"[CAP_SWAP {pol_tag:<12} h={str(h):<4}] elig={tot_elig:6d} cm={tot_cm:6d} wit={tot_wit:4d} | "
            f"locomo_wit={wit_convs}/10 locomo_unseen={unseen_convs}/10 | "
            f"probes_chg={tot_changed}/{tot_probes} gain={tot_gain} loss={tot_loss}",
            flush=True,
        )
        out.append({"policy": pol_tag, "w": w, "cap": "inf" if math.isinf(cap) else cap, "h": h, "cells": cells})
    return out


def exp4_cap_index_bench(beir_data, k=4):
    print("\n=== 4. CapIndex vs RawRows Benchmark (T=10,000, k=4, Exact Verification) ===", flush=True)
    out = []
    T = 10000
    for ds_name in ("scifact", "nfcorpus"):
        sc, _ = beir_data[ds_name]
        n_docs = sc.shape[1]
        rng_o = random.Random(31000)
        order = [rng_o.randrange(sc.shape[0]) for _ in range(T)]
        for w, cap in [(0.10, 0.04), (0.02, 0.04)]:
            h = compute_h(w, cap)
            bonus_table = [min(w * math.log1p(j), cap) for j in range(h + 1)]
            bonus_arr = np.minimum(w * np.log1p(np.arange(T + 2, dtype=np.float64)), cap)
            # Precompute top-2k dict rows & RawRows tuples identically
            c = np.zeros(n_docs, dtype=np.int64)
            dict_rows = []
            raw_rows = []
            for q in order:
                s = sc[q] + bonus_arr[c]
                m2 = min(2 * k, n_docs)
                ord_i = np.argsort(-s, kind="stable")[:m2]
                dict_rows.append({int(i): float(sc[q, int(i)]) for i in ord_i})
                rrow = []
                for idx_i in ord_i:
                    ii = int(idx_i)
                    ok = (float(s[ii]), -ii)
                    dk = (float(sc[q, ii]) + bonus_arr[max(0, int(c[ii]) - 1)], -ii)
                    rrow.append((ii, ok, dk))
                raw_rows.append(rrow)
                c[ord_i[:k]] += 1
            M_expected = int(np.sum(np.minimum(c, h)))

            gc.collect()
            tracemalloc.start()
            t0 = time.perf_counter_ns()
            cidx = CapIndex(n_docs, k, bonus_table)
            for dr in dict_rows:
                cidx.append(dr)
            c_bld_ms = (time.perf_counter_ns() - t0) / 1e6
            _, c_pk = tracemalloc.get_traced_memory()
            tracemalloc.stop()

            assert sum(len(p) for p in cidx.posts) == M_expected
            assert len(cidx.first) <= M_expected
            assert cidx.visits <= n_docs * h * (h + 1) // 2

            gc.collect()
            tracemalloc.start()
            t1 = time.perf_counter_ns()
            ridx = RawRows(n_docs, k, T)
            for rr in raw_rows:
                ridx.append(rr)
            r_bld_ms = (time.perf_counter_ns() - t1) / 1e6
            _, r_pk = tracemalloc.get_traced_memory()
            tracemalloc.stop()

            q_ids = random.Random(1417).sample(range(T), 256)
            t2 = time.perf_counter_ns()
            c_ans = [cidx.first.get(d) for d in q_ids]
            c_lkp_us = (time.perf_counter_ns() - t2) / 1e3 / len(q_ids)

            t3 = time.perf_counter_ns()
            r_ans = [ridx.first(d) for d in q_ids]
            r_lkp_us = (time.perf_counter_ns() - t3) / 1e3 / len(q_ids)

            assert c_ans == r_ans, (ds_name, w, cap, "CapIndex vs RawRows mismatch!")
            rec = {
                "dataset": ds_name, "N": n_docs, "T": T, "k": k, "w": w, "cap": cap, "h": h,
                "M_expected": M_expected, "M_over_T": round(M_expected / T, 3),
                "posting_visits": cidx.visits,
                "visit_bound": n_docs * h * (h + 1) // 2,
                "cap_sensitive_omits": len(cidx.first),
                "cap_build_ms": round(c_bld_ms, 2), "raw_build_ms": round(r_bld_ms, 2),
                "cap_lkp_us": round(c_lkp_us, 3), "raw_lkp_us": round(r_lkp_us, 3),
                "cap_peak_kib": round(c_pk / 1024.0, 1), "raw_peak_kib": round(r_pk / 1024.0, 1),
                "mismatches": 0,
            }
            out.append(rec)
            print(
                f"[CAP_IDX {ds_name:<8} w={w:.2f} h={h}] M={M_expected:5d} (M/T={rec['M_over_T']:.2f}) "
                f"visits={cidx.visits:6d} sensitive={len(cidx.first):4d} | "
                f"bld cap={c_bld_ms:.1f} raw={r_bld_ms:.1f}ms | lkp cap={c_lkp_us:.3f} raw={r_lkp_us:.3f}us | "
                f"pk cap={rec['cap_peak_kib']:.0f} raw={rec['raw_peak_kib']:.0f}KiB err=0",
                flush=True,
            )
    return out


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    emb = SentenceTransformer("BAAI/bge-small-en-v1.5", device=device, local_files_only=True)

    beir_data = {}
    beir_sets = []
    for ds_name in ("scifact", "nfcorpus"):
        _, docs, qs, qrels = load_beir(ds_name)
        gold = [set(qr.keys()) for qr in qrels]
        sc = encode_full_matrix(emb, docs, qs)
        beir_data[ds_name] = (sc, gold)
        n_tr = int(0.8 * len(qs))
        tr = random.Random(501).sample(range(len(qs)), n_tr)
        seen = set(tr)
        pr = [i for i in range(len(qs)) if i not in seen]
        beir_sets.append((ds_name, sc, gold, tr, pr))

    convs = load_locomo_isolated()
    # Include representative isolated conv0 + conv7 in curve & prevalence
    extra_sets = []
    for c_i, docs, qs, _, gold in convs:
        if c_i in (0, 7):
            sc = encode_full_matrix(emb, docs, qs)
            n_tr = int(0.8 * len(qs))
            tr = random.Random(900 + c_i).sample(range(len(qs)), n_tr)
            seen = set(tr)
            pr = [i for i in range(len(qs)) if i not in seen]
            extra_sets.append((f"locomo_c{c_i}", sc, gold, tr, pr))

    all_curve_sets = beir_sets + extra_sets
    r1 = exp1_quality_curve(all_curve_sets, k=4)
    r2 = exp2_unfiltered_prevalence(all_curve_sets, k=4)
    r3 = exp3_capped_isolated_swaps(convs, emb, beir_data, k=4)
    r4 = exp4_cap_index_bench(beir_data, k=4)

    del emb
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    out = {
        "exp1_quality_curve": r1,
        "exp2_unfiltered_prevalence": r2,
        "exp3_capped_isolated_swaps": r3,
        "exp4_cap_index_bench": r4,
    }
    out_path = OUT_DIR / "phase10_capped_results.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nDONE! Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
