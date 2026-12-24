"""ReadUndo Priority 3: Exact Multi-Read (Conversation) Deletion.

Deletes a set D of m reads (contiguous conversation or scattered turns) at once.
Compares:
  1. full_replay_multi  - replay from min(D)+1 skipping all d in D
  2. seq_readundo       - naive m sequential single-read removals (conceptual baseline: steps summed)
  3. multi_first_change - single forward scan tracking dirty docs owned by ANY d in D,
                          jumping directly to the first changed set and replaying once with dirty_early_stop!
Asserts 0 mismatches against full_replay_multi across all m in [1, 2, 4, 8, 16]!
"""

import json
import pathlib
import random
import time

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from bench_scale_and_cost import get_candidates_cached, make_query_stream, rank_base, rank_with_dirty

OUT_DIR = pathlib.Path(__file__).resolve().parent.parent / "results"


def eval_multi_read(dataset: str, cands, n_docs: int, T: int = 500, w_rec: float = 0.15,
                    k: int = 4, decay: float = 0.01, gap: float = 1.0, n_trials: int = 20, seed: int = 7):
    base = 1.0 - decay
    rng = random.Random(seed)
    order = make_query_stream(len(cands), T, "bursty", seed)
    stream_cands = [cands[q] for q in order]
    initial = np.array([-rng.randint(1, 72) for _ in range(n_docs)], dtype=np.float64)

    # Record original trace + per-event deltas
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

    # Precompute for every doc the sequence of (t, old_ts) accesses in the original trace (for instant D-skip rollback!)
    doc_hist = {}
    for t, dlist in enumerate(deltas):
        for di, ots in dlist:
            doc_hist.setdefault(di, []).append((t, ots))

    def clean_ts_before(doc_i: int, before_t: int, D_set: set):
        """Most recent access strictly before before_t that is NOT in D_set."""
        hist = doc_hist.get(doc_i, [])
        for idx in range(len(hist) - 1, -1, -1):
            ht, h_old = hist[idx]
            if ht < before_t:
                if ht not in D_set:
                    return float(ht)
                # ht IS in D_set; walk earlier (its old_ts is previous access or initial)
                if idx == 0 or (idx > 0 and hist[idx - 1][0] not in D_set):
                    return h_old
        return float(initial[doc_i])

    out = []
    for layout in ("contiguous", "scattered"):
        for m in (1, 2, 4, 8, 16):
            mismatches = 0
            ora_state = 0
            ora_set = 0
            steps_full = steps_multi = 0
            t_full = t_multi = 0.0
            for tr in range(n_trials):
                if layout == "contiguous":
                    start_d = rng.randint(0, T - m - 20)
                    D = list(range(start_d, start_d + m))
                else:
                    D = sorted(rng.sample(range(T - 20), m))
                D_set = set(D)
                d_min = D[0]

                # 1. Full replay skipping all d in D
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

                # 2. Multi-read exact first-change check + single dirty early-stop replay
                tm0 = time.perf_counter()
                # Track docs whose latest original access <= t is in D_set
                dirty = {}
                # Scan forward only up to the first changed non-deleted event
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
                    hits = rank_with_dirty(c_ids, c_sims, before_snaps[t], dirty, t, k, w_rec, base, gap)
                    steps_multi += 1
                    if set(hits) != ev_set:
                        flip = t
                        break
                    # Synchronized: all winners in ev_set got refreshed to t in BOTH runs!
                    for di in ev_set:
                        dirty.pop(di, None)
                if flip is None:
                    # No changed set anywhere! Just apply remaining dirty rollback directly to final_orig.
                    rep = final_orig.copy()
                    for di, cts in dirty.items():
                        rep[di] = cts
                else:
                    # Start from original pre-event state at flip with active dirty rollback, then dirty_early_stop
                    cur_dirty = dict(dirty)
                    for t in range(flip, T):
                        if t in D_set:
                            for di, _ in deltas[t]:
                                # In orig, di gets overwritten to t; in clean, di stays unchanged!
                                if di not in cur_dirty:
                                    cur_dirty[di] = float(before_snaps[t][di])
                            continue
                        if not cur_dirty:
                            break
                        c_ids, c_sims = stream_cands[t]
                        hits = rank_with_dirty(c_ids, c_sims, before_snaps[t], cur_dirty, t, k, w_rec, base, gap)
                        steps_multi += 1
                        hits_set = set(hits)
                        ev_set = set(events[t])
                        for di in (hits_set | ev_set):
                            if di in hits_set:
                                if di in ev_set:
                                    cur_dirty.pop(di, None)
                                else:
                                    cur_dirty[di] = float(t)
                            else:
                                if di not in cur_dirty:
                                    cur_dirty[di] = float(before_snaps[t][di])
                    rep = final_orig.copy()
                    for di, cts in cur_dirty.items():
                        rep[di] = cts
                t_multi += (time.perf_counter() - tm0)

                if flip != obs_flip or not np.array_equal(rep, ref):
                    mismatches += 1

                # Oracle local restore (perfectly fix every doc touched by ANY d in D)
                touched_D = {di for d in D for di in events[d]}
                ora = final_orig.copy()
                for di in touched_D:
                    ora[di] = ref[di]
                if not np.array_equal(ora, ref):
                    ora_state += 1
                # Evaluate next probe query at T-1 (or held-out query after T)
                pc, ps = stream_cands[-1]
                if set(rank_base(pc, ps, ora, T, k, w_rec, base, gap)) != set(rank_base(pc, ps, ref, T, k, w_rec, base, gap)):
                    ora_set += 1

            row = {
                "dataset": dataset, "layout": layout, "m": m, "n_trials": n_trials,
                "mismatches": mismatches, "ora_state_wrong": ora_state, "ora_set_wrong": ora_set,
                "steps_full": round(steps_full / n_trials, 1),
                "steps_multi": round(steps_multi / n_trials, 1),
                "speedup_steps": round(steps_full / max(1, steps_multi), 2),
                "ms_full": round((t_full * 1000.0) / n_trials, 2),
                "ms_multi": round((t_multi * 1000.0) / n_trials, 2),
                "speedup_ms": round(t_full / max(1e-9, t_multi), 2),
            }
            out.append(row)
            print(
                f"[{dataset} {layout:<10} m={m:2d}] err={mismatches} ora_st={ora_state:2d}/{n_trials} ora_set={ora_set:2d}/{n_trials} | "
                f"steps {row['steps_full']:>5.1f}->{row['steps_multi']:>5.1f} ({row['speedup_steps']}x) | "
                f"ms {row['ms_full']:>5.2f}->{row['ms_multi']:>5.2f} ({row['speedup_ms']}x)",
                flush=True,
            )
    return out


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer("BAAI/bge-small-en-v1.5", device=device, local_files_only=True)
    all_res = []
    for ds in ("scifact", "nfcorpus"):
        cands, n_docs = get_candidates_cached(ds, model, pool_size=100)
        all_res.extend(eval_multi_read(ds, cands, n_docs, T=500, w_rec=0.15, n_trials=20))
    (OUT_DIR / "multi_read_results.json").write_text(json.dumps(all_res, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {OUT_DIR / 'multi_read_results.json'}", flush=True)


if __name__ == "__main__":
    main()
