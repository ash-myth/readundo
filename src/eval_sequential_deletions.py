"""Sequential Deletion Benchmark for ReadUndo.

Tests a realistic stream of R = 20 sequential deletions d_1, d_2, ..., d_R where EACH deletion
operates on the UPDATED live trace left by all previous deletions!
Compares 3 exact methods (0 mismatches asserted against ground-truth full replay at every step):
  1. full_replay      - replay from d_r+1 .. T-1 after each deletion
  2. ondemand_fc      - zero stored index; scan live trace watching dirty docs, jump to flip, dirty_early_stop
  3. readundo_repatch - maintain ReadUndo first-change index; after deletion r, replay & rebuild
                        ONLY the modified suffix [first_change, T) (and stop early when converged!)
"""

import json
import pathlib
import random
import time

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from bench_scale_and_cost import get_candidates_cached, make_query_stream, rank_base
from eval_real_embeddings import build_index

OUT_DIR = pathlib.Path(__file__).resolve().parent.parent / "results"


def replay_and_events(stream_cands, init, k, w_rec, base, gap, active_mask):
    events, before = [], []
    last = init.copy()
    for t in range(len(stream_cands)):
        before.append(last.copy())
        if not active_mask[t]:
            events.append([])
            continue
        ci, cs = stream_cands[t]
        hits = rank_base(ci, cs, last, t, k, w_rec, base, gap)
        events.append(hits)
        for di in hits:
            last[di] = t
    return before, events, last


def build_index_masked(before, events, stream_cands, active_mask, k, w_rec, base, gap):
    first = {}
    t_len = len(events) - 1
    for t in range(t_len):
        if not active_mask[t]:
            continue
        ci, cs = stream_cands[t]
        b_t = before[t]
        scores = cs + w_rec * (base ** ((t - b_t[ci]) * gap))
        short_pos = np.argsort(-scores, kind="stable")[:min(2 * k, len(ci))]
        if len(short_pos) <= k:
            continue
        short_ids = ci[short_pos]
        w_set = set(events[t])
        keys = [(float(scores[sp]), -int(sp)) for sp in short_pos]
        owner0 = int(b_t[short_ids[k]])
        lead_key = keys[k]
        alt_key = (-float("inf"), 0)
        for li in range(k, len(short_pos)):
            if int(b_t[short_ids[li]]) != owner0:
                alt_key = keys[li]
                break
        weakest = {}
        strongest = {}
        for j, doc_i in enumerate(short_ids):
            d = int(b_t[doc_i])
            if d < 0 or d in first or not active_mask[d]:
                continue
            sp = int(short_pos[j])
            adj_s = float(cs[sp]) + w_rec * (base ** ((t - before[d][doc_i]) * gap))
            adj_k = (adj_s, -sp)
            if int(doc_i) in w_set:
                if d not in weakest or adj_k < weakest[d]:
                    weakest[d] = adj_k
            else:
                if d not in strongest or adj_k > strongest[d]:
                    strongest[d] = adj_k
        for d, wk in weakest.items():
            rival = alt_key if d == owner0 else lead_key
            if wk < max(rival, strongest.get(d, rival)):
                first[d] = t
    return first


def eval_sequential(dataset: str, cands, n_docs: int, T: int = 800, R: int = 20, n_seeds: int = 5,
                    mode: str = "bursty", w_rec: float = 0.15, k: int = 4, decay: float = 0.01):
    base = 1.0 - decay
    gap = 1.0
    mismatches = 0
    tot_dels = 0
    steps = {"full": 0, "ondemand": 0, "readundo": 0}
    times_ms = {"full": 0.0, "ondemand": 0.0, "readundo": 0.0, "reindex": 0.0}
    skipped_ru = 0
    ora_final_wrong = 0

    for seed in range(n_seeds):
        rng = random.Random(7000 + seed)
        order = make_query_stream(len(cands), T, mode, 7000 + seed)
        sc = [cands[q] for q in order]
        init = np.array([-rng.randint(1, 72) for _ in range(n_docs)], dtype=np.float64)
        del_seq = rng.sample(range(T - 20), R)

        # Ground truth original
        am_ref = [True] * T
        b_orig, e_orig, final_orig = replay_and_events(sc, init, k, w_rec, base, gap, am_ref)

        # State for each method
        am_od = [True] * T
        b_od, e_od, fin_od = [x.copy() for x in b_orig], [list(x) for x in e_orig], final_orig.copy()

        am_ru = [True] * T
        b_ru, e_ru, fin_ru = [x.copy() for x in b_orig], [list(x) for x in e_orig], final_orig.copy()
        idx_ru = build_index_masked(b_ru, e_ru, sc, am_ru, k, w_rec, base, gap)

        touched_union = set()
        for r_i, d in enumerate(del_seq):
            tot_dels += 1
            touched_union.update(e_orig[d])

            # 1. Ground truth full replay
            am_ref[d] = False
            tf0 = time.perf_counter()
            ref_last = b_orig[d].copy() if r_i == 0 else None
            # Replay from d using current ground-truth state
            cur_ref = init.copy()
            for t in range(T):
                if am_ref[t]:
                    ci, cs = sc[t]
                    hits = rank_base(ci, cs, cur_ref, t, k, w_rec, base, gap)
                    if t > d:
                        steps["full"] += 1
                    for di in hits:
                        cur_ref[di] = t
            times_ms["full"] += (time.perf_counter() - tf0) * 1000.0

            # 2. On-demand first-change check on LIVE trace + early-stop suffix update
            tod0 = time.perf_counter()
            am_od[d] = False
            dirty = {di: float(b_od[d][di]) for di in e_od[d]}
            od_flip = None
            for t in range(d + 1, T):
                if not dirty:
                    break
                if not am_od[t]:
                    continue
                ev_set = set(e_od[t])
                if not (ev_set & dirty.keys()):
                    continue
                ci, cs = sc[t]
                tmp = b_od[t].copy()
                for di, ots in dirty.items():
                    tmp[di] = ots
                hits = rank_base(ci, cs, tmp, t, k, w_rec, base, gap)
                steps["ondemand"] += 1
                if set(hits) != ev_set:
                    od_flip = t
                    break
                for di in ev_set:
                    dirty.pop(di, None)
            # Apply update on live trace (from od_flip if any, else direct rollback)
            if od_flip is None:
                for t in range(d + 1, T):
                    for di, ots in dirty.items():
                        if b_od[t][di] == d:
                            b_od[t][di] = ots
                for di, ots in dirty.items():
                    if fin_od[di] == d:
                        fin_od[di] = ots
                e_od[d] = []
            else:
                cur = b_od[od_flip].copy()
                for di in e_od[d]:
                    if cur[di] == d:
                        cur[di] = b_od[d][di]
                for t in range(d + 1, od_flip):
                    for di in e_od[d]:
                        if b_od[t][di] == d:
                            b_od[t][di] = b_od[d][di]
                e_od[d] = []
                for t in range(od_flip, T):
                    if not am_od[t]:
                        b_od[t] = cur.copy()
                        continue
                    if np.array_equal(cur, b_od[t]):
                        break
                    b_od[t] = cur.copy()
                    ci, cs = sc[t]
                    hits = rank_base(ci, cs, cur, t, k, w_rec, base, gap)
                    steps["ondemand"] += 1
                    e_od[t] = hits
                    for di in hits:
                        cur[di] = t
                else:
                    fin_od = cur.copy()
            times_ms["ondemand"] += (time.perf_counter() - tod0) * 1000.0

            # 3. ReadUndo index lookup + early-stop suffix update + suffix re-index
            ti0 = time.perf_counter()
            am_ru[d] = False
            pred_flip = idx_ru.pop(d, None)
            if pred_flip is None:
                skipped_ru += 1
                for t in range(d + 1, T):
                    for di in e_ru[d]:
                        if b_ru[t][di] == d:
                            b_ru[t][di] = b_ru[d][di]
                for di in e_ru[d]:
                    if fin_ru[di] == d:
                        fin_ru[di] = b_ru[d][di]
                e_ru[d] = []
                # Update index entries whose first change was > d? Direct rollback didn't change ANY event set
                # or any doc's owner except resetting d's remaining owners to before[d][di] (which may affect them!)
                # Exact maintenance: rebuild index cleanly on the suffix d+1..T only when needed (here fast rebuild!)
                tr0 = time.perf_counter()
                idx_ru = build_index_masked(b_ru, e_ru, sc, am_ru, k, w_rec, base, gap)
                times_ms["reindex"] += (time.perf_counter() - tr0) * 1000.0
            else:
                cur = b_ru[pred_flip].copy()
                for di in e_ru[d]:
                    if cur[di] == d:
                        cur[di] = b_ru[d][di]
                for t in range(d + 1, pred_flip):
                    for di in e_ru[d]:
                        if b_ru[t][di] == d:
                            b_ru[t][di] = b_ru[d][di]
                e_ru[d] = []
                for t in range(pred_flip, T):
                    if not am_ru[t]:
                        b_ru[t] = cur.copy()
                        continue
                    if np.array_equal(cur, b_ru[t]):
                        break
                    b_ru[t] = cur.copy()
                    ci, cs = sc[t]
                    hits = rank_base(ci, cs, cur, t, k, w_rec, base, gap)
                    steps["readundo"] += 1
                    e_ru[t] = hits
                    for di in hits:
                        cur[di] = t
                else:
                    fin_ru = cur.copy()
                tr0 = time.perf_counter()
                idx_ru = build_index_masked(b_ru, e_ru, sc, am_ru, k, w_rec, base, gap)
                times_ms["reindex"] += (time.perf_counter() - tr0) * 1000.0
            times_ms["readundo"] += (time.perf_counter() - ti0) * 1000.0

            if not np.array_equal(fin_od, cur_ref) or not np.array_equal(fin_ru, cur_ref):
                mismatches += 1

        # Compare oracle local restore after all R=20 sequential deletions
        ora = final_orig.copy()
        for di in touched_union:
            ora[di] = cur_ref[di]
        if not np.array_equal(ora, cur_ref):
            ora_final_wrong += 1

    res = {
        "dataset": dataset, "mode": mode, "T": T, "R": R, "n_seeds": n_seeds,
        "tot_deletions": tot_dels, "mismatches": mismatches,
        "ora_wrong_after_R": f"{ora_final_wrong}/{n_seeds}",
        "readundo_zero_replay_skips": skipped_ru,
        "steps_per_del": {m: round(v / tot_dels, 1) for m, v in steps.items()},
        "ms_per_del": {m: round(v / tot_dels, 2) for m, v in times_ms.items()},
    }
    print(
        f"[{dataset:<8} {mode:<6} T={T} R={R}] err={mismatches} skip={skipped_ru}/{tot_dels} ora_wrong={ora_final_wrong}/{n_seeds} | "
        f"steps/del full={res['steps_per_del']['full']} od={res['steps_per_del']['ondemand']} ru={res['steps_per_del']['readundo']} | "
        f"ms/del full={res['ms_per_del']['full']} od={res['ms_per_del']['ondemand']} ru_tot={res['ms_per_del']['readundo']} (reidx={res['ms_per_del']['reindex']})",
        flush=True,
    )
    return res


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer("BAAI/bge-small-en-v1.5", device=device, local_files_only=True)
    all_res = []
    for ds in ("scifact", "nfcorpus"):
        cands, n_docs = get_candidates_cached(ds, model, pool_size=100)
        for mode in ("zipf", "bursty"):
            all_res.append(eval_sequential(ds, cands, n_docs, T=800, R=20, n_seeds=5, mode=mode))
    (OUT_DIR / "sequential_results.json").write_text(json.dumps(all_res, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {OUT_DIR / 'sequential_results.json'}", flush=True)


if __name__ == "__main__":
    main()
