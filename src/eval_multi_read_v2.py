"""ReadUndo Priority 3 (v2): Expanded Multi-Read (Conversation) Deletion.

Expands eval_multi_read.py:
  - n_trials = 50 per cell (up from 20)
  - w_rec in {0.10, 0.20}
  - Two adaptive architectures:
      * langchain_tw       (sim + w_rec * decay**age)
      * generative_agents  (sim + 0.15 * imp + w_rec * decay**age)
  - Layouts: contiguous & scattered, m in {1, 2, 4, 8, 16}
  - Datasets: BeIR/scifact & BeIR/nfcorpus (bge-small-en-v1.5)
  - Fast hybrid algorithm (multi_hybrid):
      Single forward scan tracking dirty docs owned by any d in D to find the exact
      first changed event `flip`. If none, apply dirty rollback directly (0 replay steps).
      If `flip` exists, switch immediately to vectorized NumPy replay with early-stop
      convergence (`np.array_equal(cur, before_snaps[t])` -> copy final_orig and stop).
Asserts 0 mismatches against ground-truth full_replay_multi across all trials.
"""

import json
import pathlib
import random
import time

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from bench_scale_and_cost import get_candidates_cached, make_query_stream, rank_base

OUT_DIR = pathlib.Path(__file__).resolve().parent.parent / "results"


def eval_multi_read_v2(
    dataset: str,
    arch: str,
    cands,
    n_docs: int,
    w_rec: float,
    w_imp: float = 0.0,
    T: int = 500,
    k: int = 4,
    decay: float = 0.01,
    gap: float = 1.0,
    n_trials: int = 50,
    seed: int = 101,
):
    base = 1.0 - decay
    rng = random.Random(seed)
    if w_imp > 0:
        imp_rng = random.Random(9001 if dataset == "scifact" else 9002)
        imp_vec = np.array([imp_rng.random() for _ in range(n_docs)], dtype=np.float32)
        eff_cands = [(ci, cs + w_imp * imp_vec[ci]) for ci, cs in cands]
    else:
        eff_cands = cands

    order = make_query_stream(len(eff_cands), T, "bursty", seed)
    stream_cands = [eff_cands[q] for q in order]
    initial = np.array([-rng.randint(1, 72) for _ in range(n_docs)], dtype=np.float64)

    # Record original trace + deltas
    last = initial.copy()
    events = []
    deltas = []
    before_snaps = []
    for t in range(T):
        before_snaps.append(last.copy())
        c_ids, c_sims = stream_cands[t]
        hits = rank_base(c_ids, c_sims, last, t, k, w_rec, base, gap)
        events.append(hits)
        deltas.append([(int(di), float(last[di])) for di in hits])
        for di in hits:
            last[di] = t
    final_orig = last.copy()

    # Per-doc access history for instant rollback skipping D_set
    doc_hist = {}
    for t, dlist in enumerate(deltas):
        for di, ots in dlist:
            doc_hist.setdefault(di, []).append((t, ots))

    def clean_ts_before(doc_i: int, before_t: int, D_set: set):
        hist = doc_hist.get(doc_i, [])
        for idx in range(len(hist) - 1, -1, -1):
            ht, h_old = hist[idx]
            if ht < before_t:
                if ht not in D_set:
                    return float(ht)
                if idx == 0 or hist[idx - 1][0] not in D_set:
                    return h_old
        return float(initial[doc_i])

    out = []
    for layout in ("contiguous", "scattered"):
        for m in (1, 2, 4, 8, 16):
            mismatches = 0
            ora_state = 0
            ora_set = 0
            zero_replay_skips = 0
            early_stops = 0
            steps_full = 0
            steps_hybrid = 0
            steps_scan = 0
            t_full = 0.0
            t_hybrid = 0.0

            for tr in range(n_trials):
                if layout == "contiguous":
                    start_d = rng.randint(0, T - m - 20)
                    D = list(range(start_d, start_d + m))
                else:
                    D = sorted(rng.sample(range(T - 20), m))
                D_set = set(D)
                d_min = D[0]
                d_max = D[-1]

                # 1. Ground-truth full replay skipping all d in D
                tf0 = time.perf_counter()
                ref = before_snaps[d_min].copy()
                obs_flip = None
                for t in range(d_min, T):
                    if t in D_set:
                        continue
                    c_ids, c_sims = stream_cands[t]
                    hits = rank_base(c_ids, c_sims, ref, t, k, w_rec, base, gap)
                    steps_full += 1
                    if obs_flip is None and set(hits) != set(events[t]):
                        obs_flip = t
                    for di in hits:
                        ref[di] = t
                t_full += (time.perf_counter() - tf0)

                # 2. Multi-read exact first-change scan + fast vectorized replay w/ early stop
                th0 = time.perf_counter()
                dirty = {}
                flip = None
                for t in range(d_min, T):
                    if t in D_set:
                        for di, _ in deltas[t]:
                            dirty[di] = clean_ts_before(di, t, D_set)
                        continue
                    ev_set = set(events[t])
                    if not (ev_set & dirty.keys()):
                        continue
                    c_ids, c_sims = stream_cands[t]
                    # Fast vectorized candidate slice copy (only pool_size=100, no full N-copy)
                    la = before_snaps[t][c_ids].copy()
                    for pos_i, di in enumerate(c_ids):
                        dv = dirty.get(int(di))
                        if dv is not None:
                            la[pos_i] = dv
                    scores = c_sims + w_rec * (base ** ((t - la) * gap))
                    hits = c_ids[np.argsort(-scores, kind="stable")[:k]].tolist()
                    steps_scan += 1
                    steps_hybrid += 1
                    if set(hits) != ev_set:
                        flip = t
                        break
                    for di in ev_set:
                        dirty.pop(di, None)
                    if not dirty and t > d_max:
                        break

                if flip is None:
                    zero_replay_skips += 1
                    rep = final_orig.copy()
                    for di, cts in dirty.items():
                        rep[di] = cts
                else:
                    # Vectorized NumPy replay starting at `flip` with exact convergence early stop
                    rep = before_snaps[flip].copy()
                    for di, cts in dirty.items():
                        rep[di] = cts
                    for t in range(flip, T):
                        if t in D_set:
                            continue
                        if t > d_max and np.array_equal(rep, before_snaps[t]):
                            early_stops += 1
                            rep = final_orig.copy()
                            break
                        c_ids, c_sims = stream_cands[t]
                        hits = rank_base(c_ids, c_sims, rep, t, k, w_rec, base, gap)
                        steps_hybrid += 1
                        for di in hits:
                            rep[di] = t
                t_hybrid += (time.perf_counter() - th0)

                if flip != obs_flip or not np.array_equal(rep, ref):
                    mismatches += 1

                # Oracle local restore (perfectly fix every doc touched by ANY d in D)
                touched_D = {di for d in D for di in events[d]}
                ora = final_orig.copy()
                for di in touched_D:
                    ora[di] = ref[di]
                if not np.array_equal(ora, ref):
                    ora_state += 1
                pc, ps = stream_cands[-1]
                if set(rank_base(pc, ps, ora, T, k, w_rec, base, gap)) != set(rank_base(pc, ps, ref, T, k, w_rec, base, gap)):
                    ora_set += 1

            assert mismatches == 0, f"MISMATCH {dataset} {arch} w={w_rec} {layout} m={m}: {mismatches}"
            row = {
                "dataset": dataset,
                "arch": arch,
                "w_rec": w_rec,
                "w_imp": w_imp,
                "layout": layout,
                "m": m,
                "n_trials": n_trials,
                "mismatches": mismatches,
                "zero_replay_skips": zero_replay_skips,
                "early_stops": early_stops,
                "ora_state_wrong": ora_state,
                "ora_set_wrong": ora_set,
                "steps_full": round(steps_full / n_trials, 1),
                "steps_scan": round(steps_scan / n_trials, 1),
                "steps_hybrid": round(steps_hybrid / n_trials, 1),
                "speedup_steps": round(steps_full / max(1, steps_hybrid), 2),
                "ms_full": round((t_full * 1000.0) / n_trials, 2),
                "ms_hybrid": round((t_hybrid * 1000.0) / n_trials, 2),
                "speedup_ms": round(t_full / max(1e-9, t_hybrid), 2),
            }
            out.append(row)
            print(
                f"[{dataset:<8} {arch:<17} w={w_rec:.2f} {layout:<10} m={m:2d}] "
                f"err={mismatches} skip={zero_replay_skips:2d} es={early_stops:2d} "
                f"ora_st={ora_state:2d}/{n_trials} ora_set={ora_set:2d}/{n_trials} | "
                f"steps {row['steps_full']:>5.1f}->{row['steps_hybrid']:>5.1f} ({row['speedup_steps']}x) | "
                f"ms {row['ms_full']:>5.2f}->{row['ms_hybrid']:>5.2f} ({row['speedup_ms']}x)",
                flush=True,
            )
    return out


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer("BAAI/bge-small-en-v1.5", device=device, local_files_only=True)
    all_res = []
    configs = [
        ("langchain_tw", 0.0),
        ("generative_agents", 0.15),
    ]
    for ds in ("scifact", "nfcorpus"):
        cands, n_docs = get_candidates_cached(ds, model, pool_size=100)
        for arch, w_imp in configs:
            for w_rec in (0.10, 0.20):
                all_res.extend(
                    eval_multi_read_v2(ds, arch, cands, n_docs, w_rec=w_rec, w_imp=w_imp, T=500, n_trials=50)
                )
    out_path = OUT_DIR / "multi_read_v2_results.json"
    out_path.write_text(json.dumps(all_res, indent=2) + "\n", encoding="utf-8")
    total_trials = sum(r["n_trials"] for r in all_res)
    total_err = sum(r["mismatches"] for r in all_res)
    print(f"DONE: {total_trials} trials, {total_err} mismatches. Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
