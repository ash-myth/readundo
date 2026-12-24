"""Order sensitivity of exact deletion on REAL BEIR and conversational embeddings.

Follows `docs/ORDER_EFFECT_NOTE.md` strictly:
  - Preserves original cosine relevance scores untouched (no score tuning).
  - Recomputes dynamic rankings `sim + w_freq * log1p(count)` after EVERY reordering.
  - Compares identical query multisets across:
      * `grouped`     : q_0^R q_1^R ... q_{Q-1}^R
      * `interleaved` : (q_0 q_1 ... q_{Q-1})^R
      * `shuffles`    : 20 seeded random permutations of the exact same multiset
  - Reports for each schedule:
      * Original final-count equality (exact L1 distance between schedules, identical-state collisions)
      * Conditional vs forced events, Budget checkpoints (`B=k` and `B=k^2`)
      * RawRows links visited per query & lookup latency (Budget, NoCheckpoint, RawRows)
      * Exact counterfactual deletion replay (32 sampled omissions): % non-empty cascade,
        mean/max changed winner sets, oracle-local-repair L1 count error, next held-out flip
      * Separate Experiment B selecting naturally close real queries by pure-cosine margin <= 0.015

Writes ONLY to `results/real_order_sensitivity_results.json`.
"""

import gc
import json
import math
import pathlib
import random
import statistics
import time

import numpy as np
import torch

from eval_architectures_and_embeddings import EMB_MODELS, encode_cands
from eval_conv_benchmarks import load_locomo, load_longmemeval_oracle
from eval_real_embeddings import build_candidates, load_beir
from freq_undo_budget import BudgetFreqUndo, QuadraticTimeFreqUndo
from raw_baselines import NoCheckpoint, RawRows
from sentence_transformers import SentenceTransformer

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "results"


def simulate_order(order, cands_all, n_docs, k, w_freq):
    cnt = np.zeros(n_docs, dtype=np.int32)
    rows = []
    orig_sets = []
    conditional = 0
    forced = 0
    for q_idx in order:
        ci, cs = cands_all[q_idx]
        scores = cs + w_freq * np.log1p(cnt[ci])
        m_short = min(2 * k, len(ci))
        short_pos = np.argsort(-scores, kind="stable")[:m_short]
        row = []
        for sp in short_pos:
            sp_i = int(sp)
            doc_i = int(ci[sp_i])
            c_val = int(cnt[doc_i])
            ok = (float(scores[sp_i]), -sp_i)
            dk = (float(cs[sp_i]) + w_freq * math.log1p(max(0, c_val - 1)), -sp_i)
            row.append((doc_i, ok, dk))
        if len(row) > k:
            lead_key, lead_red = row[k][1], row[k][2]
            for _, _, down in row[:k]:
                if down < lead_key:
                    if down < lead_red:
                        forced += 1
                    else:
                        conditional += 1
        rows.append(row)
        ws = tuple(w for w, _, _ in row[:k])
        orig_sets.append(frozenset(ws))
        for w in ws:
            cnt[w] += 1
    return rows, cnt.copy(), orig_sets, conditional, forced


def replay_omission(order, cands_all, n_docs, k, w_freq, orig_sets, d):
    cnt = np.zeros(n_docs, dtype=np.int32)
    changed = 0
    first_chg = None
    for t, q_idx in enumerate(order):
        if t == d:
            continue
        ci, cs = cands_all[q_idx]
        scores = cs + w_freq * np.log1p(cnt[ci])
        top = np.argsort(-scores, kind="stable")[:k]
        ws = [int(ci[int(p)]) for p in top]
        if frozenset(ws) != orig_sets[t]:
            changed += 1
            if first_chg is None:
                first_chg = t
        for w in ws:
            cnt[w] += 1
    return changed, first_chg, cnt


def count_checkpoints(idx, T):
    return len({
        id(p) for ev in idx.history[:T] for _, p in ev
        if p[0] is not None and p[0][-1] is not None
    })


def raw_links_visited(idx, queries):
    tot = []
    for d in queries:
        links = idx.history[d]
        vis = 0
        for link in links:
            while link[1] is not None:
                vis += 1
                _, _, link = link[1]
        tot.append(vis)
    tot.sort()
    return round(sum(tot) / max(1, len(tot)), 2), tot[-1] if tot else 0


def eval_schedule(name, order, cands_all, n_docs, k, w_freq, eval_omissions=True, n_omit=32, seed=42):
    T = len(order)
    rows, final_cnt, orig_sets, cond, forced = simulate_order(order, cands_all, n_docs, k, w_freq)
    rng = random.Random(seed)
    q_ids = rng.sample(range(T), min(T, 128))

    def build_and_time(cls):
        idx = cls(n_docs, k, T)
        for r in rows:
            idx.append(r)
        return idx

    gc.collect()
    gc.disable()
    try:
        idx_bk = build_and_time(QuadraticTimeFreqUndo)
        ck_bk = count_checkpoints(idx_bk, T)
        ans_ref = [idx_bk.first(d) for d in q_ids]

        t0 = time.perf_counter_ns()
        idx_bk2 = build_and_time(BudgetFreqUndo)
        bk2_bld_ms = (time.perf_counter_ns() - t0) / 1e6
        ck_bk2 = count_checkpoints(idx_bk2, T)
        t1 = time.perf_counter_ns()
        ans_bk2 = [idx_bk2.first(d) for d in q_ids]
        bk2_lkp_us = (time.perf_counter_ns() - t1) / 1e3 / len(q_ids)

        idx_nc = build_and_time(NoCheckpoint)
        t2 = time.perf_counter_ns()
        ans_nc = [idx_nc.first(d) for d in q_ids]
        nc_lkp_us = (time.perf_counter_ns() - t2) / 1e3 / len(q_ids)

        t3 = time.perf_counter_ns()
        idx_raw = build_and_time(RawRows)
        raw_bld_ms = (time.perf_counter_ns() - t3) / 1e6
        t4 = time.perf_counter_ns()
        ans_raw = [idx_raw.first(d) for d in q_ids]
        raw_lkp_us = (time.perf_counter_ns() - t4) / 1e3 / len(q_ids)
    finally:
        gc.enable()

    assert ans_ref == ans_bk2 == ans_nc == ans_raw
    raw_vis_mean, raw_vis_max = raw_links_visited(idx_raw, q_ids)

    omit_stats = {}
    if eval_omissions:
        # Match omissions on first occurrence rank across schedules when possible
        o_ids = sorted(rng.sample(range(T), min(T, n_omit)))
        cascades, l1_local_errs = [], []
        nz = 0
        for d in o_ids:
            chg, fc, exact_cnt = replay_omission(order, cands_all, n_docs, k, w_freq, orig_sets, d)
            exp_fc = None if fc is None else fc
            assert idx_bk2.first(d) == exp_fc, (name, d, idx_bk2.first(d), exp_fc)
            cascades.append(chg)
            if chg > 0:
                nz += 1
            touched = set(orig_sets[d])
            local_cnt = final_cnt.copy()
            for doc in touched:
                local_cnt[doc] = exact_cnt[doc]
            l1_local_errs.append(int(np.sum(np.abs(exact_cnt - local_cnt))))
        omit_stats = {
            "n_omissions": len(o_ids),
            "pct_nonzero_cascade": round(100.0 * nz / max(1, len(o_ids)), 1),
            "mean_changed_sets": round(sum(cascades) / max(1, len(cascades)), 2),
            "max_changed_sets": max(cascades) if cascades else 0,
            "mean_oracle_local_l1_err": round(sum(l1_local_errs) / max(1, len(l1_local_errs)), 2),
            "max_oracle_local_l1_err": max(l1_local_errs) if l1_local_errs else 0,
        }

    # Hash final count vector for exact same-state collision detection
    final_hash = hash(final_cnt.tobytes())
    return {
        "schedule": name,
        "T": T,
        "conditional": cond,
        "forced": forced,
        "ckpt_budget_k": ck_bk,
        "ckpt_budget_k2": ck_bk2,
        "bk2_build_ms": round(bk2_bld_ms, 3),
        "raw_build_ms": round(raw_bld_ms, 3),
        "bk2_lkp_us": round(bk2_lkp_us, 3),
        "nock_lkp_us": round(nc_lkp_us, 3),
        "raw_lkp_us": round(raw_lkp_us, 3),
        "raw_links_mean": raw_vis_mean,
        "raw_links_max": raw_vis_max,
        "omission": omit_stats,
        "_final_cnt": final_cnt,
        "_final_hash": final_hash,
    }


def run_multiset_experiment(label, cands_all, n_docs, q_indices, R, k, w_freq, n_shuffles=20):
    Q = len(q_indices)
    grouped = [q for q in q_indices for _ in range(R)]
    interleaved = list(q_indices) * R

    g_res = eval_schedule("grouped", grouped, cands_all, n_docs, k, w_freq, eval_omissions=True, n_omit=32, seed=101)
    i_res = eval_schedule("interleaved", interleaved, cands_all, n_docs, k, w_freq, eval_omissions=True, n_omit=32, seed=102)

    cnt_l1_g_vs_i = int(np.sum(np.abs(g_res["_final_cnt"] - i_res["_final_cnt"])))
    same_state_g_i = bool(np.array_equal(g_res["_final_cnt"], i_res["_final_cnt"]))

    shuf_results = []
    seen_hashes = {
        g_res["_final_hash"]: ["grouped"],
        i_res["_final_hash"]: ["interleaved"] if not same_state_g_i else ["grouped", "interleaved"],
    }
    if same_state_g_i:
        seen_hashes[g_res["_final_hash"]] = ["grouped", "interleaved"]
    seen_cnts = [("grouped", g_res["_final_cnt"]), ("interleaved", i_res["_final_cnt"])]
    exact_collisions = [("grouped", "interleaved")] if same_state_g_i else []

    for s in range(n_shuffles):
        shuf = list(grouped)
        random.Random(2000 + s).shuffle(shuf)
        sr = eval_schedule(f"shuffle_{s}", shuf, cands_all, n_docs, k, w_freq, eval_omissions=(s < 5), n_omit=24, seed=300 + s)
        for nm, fc in seen_cnts:
            if np.array_equal(fc, sr["_final_cnt"]):
                exact_collisions.append((nm, sr["schedule"]))
                break
        seen_cnts.append((sr["schedule"], sr["_final_cnt"]))
        sr.pop("_final_cnt"); sr.pop("_final_hash")
        shuf_results.append(sr)

    g_res.pop("_final_cnt"); g_res.pop("_final_hash")
    i_res.pop("_final_cnt"); i_res.pop("_final_hash")

    shuf_cond = [r["conditional"] for r in shuf_results]
    shuf_raw_lkp = [r["raw_lkp_us"] for r in shuf_results]
    shuf_ck_k = [r["ckpt_budget_k"] for r in shuf_results]
    shuf_ck_k2 = [r["ckpt_budget_k2"] for r in shuf_results]
    shuf_chg = [r["omission"]["mean_changed_sets"] for r in shuf_results if r["omission"]]

    rec = {
        "label": label, "Q": Q, "R": R, "T": Q * R, "k": k, "w_freq": w_freq,
        "same_final_counts_grouped_vs_interleaved": same_state_g_i,
        "final_counts_l1_grouped_vs_interleaved": cnt_l1_g_vs_i,
        "exact_final_state_collisions": exact_collisions,
        "grouped": g_res,
        "interleaved": i_res,
        "shuffles_summary": {
            "n_shuffles": n_shuffles,
            "cond_min_med_max": [min(shuf_cond), round(float(statistics.median(shuf_cond)), 1), max(shuf_cond)],
            "ckpt_k_min_med_max": [min(shuf_ck_k), round(float(statistics.median(shuf_ck_k)), 1), max(shuf_ck_k)],
            "ckpt_k2_min_med_max": [min(shuf_ck_k2), round(float(statistics.median(shuf_ck_k2)), 1), max(shuf_ck_k2)],
            "raw_lkp_us_med_max": [round(float(statistics.median(shuf_raw_lkp)), 3), round(max(shuf_raw_lkp), 3)],
            "mean_changed_sets_5shuf": [round(min(shuf_chg), 2), round(float(statistics.median(shuf_chg)), 2), round(max(shuf_chg), 2)],
        },
    }
    print(
        f"[{label:<30} k={k} w={w_freq:.2f}] "
        f"cond G={g_res['conditional']:4d} I={i_res['conditional']:4d} Smed={rec['shuffles_summary']['cond_min_med_max'][1]:5.1f} | "
        f"ck(k) G={g_res['ckpt_budget_k']:2d} I={i_res['ckpt_budget_k']:2d} | "
        f"raw_us G={g_res['raw_lkp_us']:.2f} I={i_res['raw_lkp_us']:.2f} | "
        f"chg G={g_res['omission']['mean_changed_sets']:4.2f} I={i_res['omission']['mean_changed_sets']:4.2f} | "
        f"same_cnt={same_state_g_i} L1={cnt_l1_g_vs_i} coll={len(exact_collisions)}",
        flush=True,
    )
    return rec


def select_margin_queries(cands_all, k, max_margin, max_q):
    scored = []
    for idx, (ci, cs) in enumerate(cands_all):
        if len(cs) > k:
            margin = float(cs[k - 1] - cs[k])
            if margin <= max_margin:
                scored.append((margin, idx))
    scored.sort()
    return [idx for _, idx in scored[:max_q]], len(scored)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    beir_bge, beir_n = {}, {}
    for ds in ("scifact", "nfcorpus"):
        _, doc_texts, q_texts, _ = load_beir(ds)
        beir_n[ds] = len(doc_texts)
        beir_bge[ds] = encode_cands(ds, "BAAI/bge-small-en-v1.5", EMB_MODELS[0][2], EMB_MODELS[0][3], doc_texts, q_texts, device)

    conv_cands, conv_n = {}, {}
    emb_model = SentenceTransformer("BAAI/bge-small-en-v1.5", device=device, local_files_only=True)
    for cname, loader in [("locomo", load_locomo), ("longmemeval", load_longmemeval_oracle)]:
        docs, _, q_texts, _, _ = loader()
        d_emb = emb_model.encode(docs, batch_size=128, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
        q_emb = emb_model.encode(q_texts, batch_size=128, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
        conv_cands[cname] = build_candidates(d_emb, q_emb, pool_size=100)
        conv_n[cname] = len(docs)
    del emb_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print("\n=== A. Random Real-Query Multisets (Grouped vs Interleaved vs 20 Shuffles) ===", flush=True)
    exp_a = []
    for ds, cdict, ndict, Q, R in [
        ("scifact", beir_bge, beir_n, 64, 8),
        ("nfcorpus", beir_bge, beir_n, 64, 8),
        ("locomo", conv_cands, conv_n, 48, 8),
        ("longmemeval", conv_cands, conv_n, 48, 8),
    ]:
        q_sel = random.Random(77).sample(range(len(cdict[ds])), Q)
        for k, wf in [(2, 0.10), (4, 0.10), (4, 0.30)]:
            exp_a.append(run_multiset_experiment(f"A_{ds}", cdict[ds], ndict[ds], q_sel, R, k, wf, n_shuffles=20))

    print("\n=== B. Natural Near-Margin Real Queries (pure cosine gap <= 0.015, no score tuning) ===", flush=True)
    exp_b = []
    margin_counts = {}
    for ds, cdict, ndict in [
        ("scifact", beir_bge, beir_n),
        ("nfcorpus", beir_bge, beir_n),
        ("locomo", conv_cands, conv_n),
        ("longmemeval", conv_cands, conv_n),
    ]:
        for k in (2, 4):
            q_sel, n_found = select_margin_queries(cdict[ds], k, 0.015, 32)
            margin_counts[f"{ds}_k{k}"] = n_found
            if len(q_sel) >= 8:
                for wf in (0.10, 0.30):
                    exp_b.append(run_multiset_experiment(f"B_{ds}_margin015", cdict[ds], ndict[ds], q_sel, 16, k, wf, n_shuffles=20))

    out = {
        "exp_a_random_multisets": exp_a,
        "exp_b_near_margin_multisets": exp_b,
        "near_margin_015_counts": margin_counts,
    }
    out_path = OUT_DIR / "real_order_sensitivity_results.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nDONE! Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
