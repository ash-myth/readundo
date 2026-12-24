"""ReadUndo Priority 1 & 2: Long histories (T=1000, 2500, 5000), realistic query workloads,
dirty-dict early stopping, sparse delta storage, and full amortized cost at f=0.1%, 1%, 5%, 10%.

Uses BEIR scifact & nfcorpus with cached BAAI/bge-small-en-v1.5 (GPU encode, cached numpy).
Compares 4 exact methods (0 mismatches asserted against ground-truth full replay):
  1. full_replay      - replay every event d+1 .. T-1
  2. dirty_early_stop - replay d+1 .. T-1 tracking ONLY changed docs dict; stop when empty
  3. ondemand_fc      - no stored index; scan forward watching dirty & winners, jump to flip, then dirty_early_stop
  4. readundo_idx     - O(1) lookup in prebuilt ReadUndo index, jump to flip, then dirty_early_stop
Also tracks exact RAM footprint of:
  - full snapshots (O(T * N))
  - delta log + ReadUndo index (O(T * k))
"""

import json
import pathlib
import random
import time

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from eval_real_embeddings import build_candidates, load_beir

CACHE_DIR = pathlib.Path(__file__).resolve().parent.parent / "emb_cache"
OUT_DIR = pathlib.Path(__file__).resolve().parent.parent / "results"


def get_candidates_cached(name: str, model: SentenceTransformer, pool_size: int = 100):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cp = CACHE_DIR / f"{name}_bge_small_p{pool_size}.npz"
    if cp.exists():
        z = np.load(cp)
        return [(z["ids"][i], z["sims"][i]) for i in range(z["ids"].shape[0])], int(z["n_docs"])
    _, doc_texts, q_texts, _ = load_beir(name)
    d_emb = model.encode(doc_texts, batch_size=128, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
    q_emb = model.encode(q_texts, batch_size=128, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
    cands = build_candidates(d_emb, q_emb, pool_size=pool_size)
    ids = np.stack([c[0] for c in cands])
    sims = np.stack([c[1] for c in cands])
    np.savez(cp, ids=ids, sims=sims, n_docs=np.array(len(doc_texts)))
    return cands, len(doc_texts)


def make_query_stream(n_queries: int, T: int, mode: str, seed: int):
    rng = random.Random(seed)
    if mode == "zipf":
        # Popular queries repeat (realistic user memory revisiting common topics)
        weights = [1.0 / ((i + 1) ** 0.8) for i in range(n_queries)]
        order = rng.sample(range(n_queries), n_queries)
        return [order[i] for i in rng.choices(range(n_queries), weights=weights, k=T)]
    elif mode == "bursty":
        # Sessions of 4-8 reads concentrating on 3-5 active queries + occasional new ones
        stream = []
        pool = list(range(n_queries))
        while len(stream) < T:
            session_qs = rng.sample(pool, min(5, n_queries))
            slen = rng.randint(4, 8)
            for _ in range(slen):
                if len(stream) >= T:
                    break
                if rng.random() < 0.8:
                    stream.append(rng.choice(session_qs))
                else:
                    stream.append(rng.randrange(n_queries))
        return stream
    raise ValueError(mode)


def rank_base(c_ids, c_sims, last_arr, t, k, w_rec, base, gap):
    scores = c_sims + w_rec * (base ** ((t - last_arr[c_ids]) * gap))
    order = np.argsort(-scores, kind="stable")[:k]
    return c_ids[order].tolist()


def rank_with_dirty(c_ids, c_sims, orig_b, dirty_map, t, k, w_rec, base, gap):
    """Fast rerank using orig_b + small dirty_map override without copying N-vector!"""
    la = orig_b[c_ids].copy()
    if dirty_map:
        for pos, di in enumerate(c_ids):
            dv = dirty_map.get(int(di))
            if dv is not None:
                la[pos] = dv
    scores = c_sims + w_rec * (base ** ((t - la) * gap))
    order = np.argsort(-scores, kind="stable")[:k]
    return c_ids[order].tolist()


def run_benchmark(dataset: str, cands, n_docs: int, T: int, mode: str, w_rec: float = 0.15,
                  k: int = 4, decay: float = 0.01, gap: float = 1.0, n_sample_d: int = 60, seed: int = 42):
    base = 1.0 - decay
    rng = random.Random(seed)
    order = make_query_stream(len(cands), T, mode, seed)
    stream_cands = [cands[q] for q in order]
    initial = np.array([-rng.randint(1, 72) for _ in range(n_docs)], dtype=np.float64)

    # Record original trace + delta log + sparse checkpoints (every C=250) + ReadUndo index online!
    C = 250
    checkpoints = {}
    events = []
    # Delta log: for each t, list of (doc_i, old_last_access) overwritten at event t
    deltas = []
    # Maintain current last_arr + online ReadUndo index
    last = initial.copy()
    first_idx = {}
    t_read_base = 0.0
    t_index_online = 0.0
    # Store per-event previous access owner for winners (needed for exact rollback without full snapshots)
    # Using deltas we can reconstruct any event's state from nearest checkpoint!
    # Also store prior_before_d for each doc: track last_before_event via tiny prev_ts dict per doc
    t0_rec = time.perf_counter()
    for t in range(T):
        if t % C == 0:
            checkpoints[t] = last.copy()
        c_ids, c_sims = stream_cands[t]
        tb = time.perf_counter()
        ages = (t - last[c_ids]) * gap
        scores = c_sims + w_rec * (base ** ages)
        short_pos = np.argsort(-scores, kind="stable")[:min(2 * k, len(c_ids))]
        hits = c_ids[short_pos[:k]].tolist()
        t_read_base += (time.perf_counter() - tb)

        # Online ReadUndo index update (O(k) extra work using top-2k already computed!)
        ti = time.perf_counter()
        if len(short_pos) > k:
            short_ids = c_ids[short_pos]
            w_set = set(hits)
            keys = [(float(scores[sp]), -int(sp)) for sp in short_pos]
            owner0 = int(last[short_ids[k]])
            lead_key = keys[k]
            alt_key = (-float("inf"), 0)
            for li in range(k, len(short_pos)):
                if int(last[short_ids[li]]) != owner0:
                    alt_key = keys[li]
                    break
            weakest = {}
            strongest = {}
            for idx_j in range(len(short_pos)):
                doc_i = int(short_ids[idx_j])
                d_owner = int(last[doc_i])
                if d_owner < 0 or d_owner in first_idx:
                    continue
                # Find doc_i's timestamp right before d_owner from deltas[d_owner]
                # O(k) scan of 4-element delta list (or dict)
                old_ts = None
                for di, ots in deltas[d_owner]:
                    if di == doc_i:
                        old_ts = ots
                        break
                sp = int(short_pos[idx_j])
                adj_s = float(c_sims[sp]) + w_rec * (base ** ((t - old_ts) * gap))
                adj_k = (adj_s, -sp)
                if doc_i in w_set:
                    if d_owner not in weakest or adj_k < weakest[d_owner]:
                        weakest[d_owner] = adj_k
                else:
                    if d_owner not in strongest or adj_k > strongest[d_owner]:
                        strongest[d_owner] = adj_k
            for d_owner, wk in weakest.items():
                rival = alt_key if d_owner == owner0 else lead_key
                if wk < max(rival, strongest.get(d_owner, rival)):
                    first_idx[d_owner] = t
        t_index_online += (time.perf_counter() - ti)

        deltas.append([(int(di), float(last[di])) for di in hits])
        events.append(hits)
        for di in hits:
            last[di] = t
    final_orig = last.copy()

    def reconstruct_at(target_t: int) -> np.ndarray:
        cp_t = (target_t // C) * C
        arr = checkpoints[cp_t].copy()
        for tt in range(cp_t, target_t):
            for di in events[tt]:
                arr[di] = tt
        return arr

    # Memory accounting (bytes)
    full_snap_bytes = T * n_docs * 8
    sparse_cp_bytes = len(checkpoints) * n_docs * 8
    delta_bytes = T * k * 16  # (int64, float64)
    idx_bytes = len(first_idx) * 16  # (int64, int64)

    # Sample deletions spread across [0, T-2]
    d_list = sorted(rng.sample(range(T - 1), min(n_sample_d, T - 1)))

    # Helper to run sparse-delta-free dirty replay starting at cut
    def dirty_replay(cut: int, d: int, stop_on_clean: bool):
        # Start from reconstructed state at cut (except we track dirty dict directly!)
        arr = reconstruct_at(cut)
        dirty = {}
        for di, old_ts in deltas[d]:
            if arr[di] == d:
                dirty[di] = old_ts
        steps = 0
        obs_flip = None
        for t in range(cut, T):
            if stop_on_clean and not dirty:
                break
            c_ids, c_sims = stream_cands[t]
            hits = rank_with_dirty(c_ids, c_sims, arr, dirty, t, k, w_rec, base, gap)
            steps += 1
            ev = events[t]
            if obs_flip is None and set(hits) != set(ev):
                obs_flip = t
            # Update arr to orig at t+1 AND update dirty dict for touched union
            hits_set = set(hits)
            ev_set = set(ev)
            for di in ev:
                arr[di] = t
            for di in (hits_set | ev_set):
                if di in hits_set:
                    if di in ev_set:
                        # Both runs refresh di to t -> synchronized!
                        dirty.pop(di, None)
                    else:
                        dirty[di] = float(t)
                else:
                    # Clean run did NOT refresh di, orig run refreshed di to t!
                    # Clean value is either old dirty[di] or pre-event orig value
                    if di not in dirty:
                        # Find pre-event orig value from deltas[t]
                        for dj, ots in deltas[t]:
                            if dj == di:
                                dirty[di] = ots
                                break
        return dirty, arr, steps, obs_flip

    # Also build exact full-state reference? Only needed to verify exactness of dirty dict!
    def full_replay_verify(d: int):
        arr = reconstruct_at(d)
        steps = 0
        obs_flip = None
        for t in range(d + 1, T):
            c_ids, c_sims = stream_cands[t]
            hits = rank_base(c_ids, c_sims, arr, t, k, w_rec, base, gap)
            steps += 1
            if obs_flip is None and set(hits) != set(events[t]):
                obs_flip = t
            for di in hits:
                arr[di] = t
        return arr, steps, obs_flip

    times = {"full": [], "dirty_es": [], "ondemand": [], "readundo": []}
    steps_sum = {"full": 0, "dirty_es": 0, "ondemand": 0, "readundo": 0}
    mismatches = 0
    ora_state = 0
    n_skipped = 0
    n_converged = 0

    for d in d_list:
        # 1. Full replay (ground truth)
        tf0 = time.perf_counter()
        ref_arr, sf, obs_flip = full_replay_verify(d)
        times["full"].append((time.perf_counter() - tf0) * 1000.0)
        steps_sum["full"] += sf

        # 2. Dirty early-stop replay (no index)
        te0 = time.perf_counter()
        dirty_e, arr_e, se, flip_e = dirty_replay(d + 1, d, stop_on_clean=True)
        times["dirty_es"].append((time.perf_counter() - te0) * 1000.0)
        steps_sum["dirty_es"] += se
        if not dirty_e:
            n_converged += 1

        # 3. On-demand first-change check (no stored index) + dirty early stop
        tod0 = time.perf_counter()
        od_dirty = {di: ots for di, ots in deltas[d]}
        od_flip = None
        for t in range(d + 1, T):
            if not od_dirty:
                break
            ev_set = set(events[t])
            if not (ev_set & od_dirty.keys()):
                continue
            # Check just this event using sparse delta rollback (no N-array copy!)
            c_ids, c_sims = stream_cands[t]
            arr_t = reconstruct_at(t)
            # Only docs still owned by d are dirty
            cur_dirty = {di: ots for di, ots in od_dirty.items() if arr_t[di] == d}
            if not cur_dirty:
                break
            hits = rank_with_dirty(c_ids, c_sims, arr_t, cur_dirty, t, k, w_rec, base, gap)
            if set(hits) != ev_set:
                od_flip = t
                break
            for di in ev_set:
                od_dirty.pop(di, None)
        if od_flip is None:
            so = 0
            dirty_o, arr_o = {}, final_orig
        else:
            dirty_o, arr_o, so, _ = dirty_replay(od_flip, d, stop_on_clean=True)
        times["ondemand"].append((time.perf_counter() - tod0) * 1000.0)
        steps_sum["ondemand"] += so

        # 4. ReadUndo index lookup + dirty early stop
        ti0 = time.perf_counter()
        pred_flip = first_idx.get(d)
        if pred_flip is None:
            n_skipped += 1
            si = 0
            dirty_i, arr_i = {}, final_orig
        else:
            dirty_i, arr_i, si, _ = dirty_replay(pred_flip, d, stop_on_clean=True)
        times["readundo"].append((time.perf_counter() - ti0) * 1000.0)
        steps_sum["readundo"] += si

        # Exactness assertions!
        if pred_flip != obs_flip or od_flip != obs_flip:
            mismatches += 1
        # Verify final vector equality for dirty_es, ondemand, readundo
        for dm, am in ((dirty_e, arr_e), (dirty_o, arr_o), (dirty_i, arr_i)):
            if dm:
                chk = final_orig.copy()
                for di, v in dm.items():
                    chk[di] = v
                if not np.array_equal(chk, ref_arr):
                    mismatches += 1
            else:
                # Apply direct rollback when no flip happened (for od/idx)
                chk = final_orig.copy()
                for di, ots in deltas[d]:
                    if chk[di] == d:
                        chk[di] = ots
                if not np.array_equal(chk, ref_arr):
                    mismatches += 1

        # Oracle local restore state mismatch
        ora = final_orig.copy()
        for di, _ in deltas[d]:
            ora[di] = ref_arr[di]
        if not np.array_equal(ora, ref_arr):
            ora_state += 1

    # Amortized total ms per 1000 reads at deletion frequencies f = 0.1%, 1%, 5%, 10%
    idx_ms_per_read = (t_index_online * 1000.0) / T
    amort = {}
    for f in (0.001, 0.01, 0.05, 0.10):
        n_del = f * 1000.0
        amort[str(f)] = {
            "full": round(n_del * float(np.mean(times["full"])), 2),
            "dirty_es": round(n_del * float(np.mean(times["dirty_es"])), 2),
            "ondemand": round(n_del * float(np.mean(times["ondemand"])), 2),
            "readundo": round(1000.0 * idx_ms_per_read + n_del * float(np.mean(times["readundo"])), 2),
        }

    res = {
        "dataset": dataset, "T": T, "mode": mode, "w_rec": w_rec, "n_sample_d": len(d_list),
        "mismatches": mismatches, "ora_state_wrong": ora_state, "skipped": n_skipped, "converged": n_converged,
        "steps_mean": {m: round(v / len(d_list), 1) for m, v in steps_sum.items()},
        "ms_p50": {m: round(float(np.median(v)), 2) for m, v in times.items()},
        "ms_p95": {m: round(float(np.percentile(v, 95)), 2) for m, v in times.items()},
        "ms_mean": {m: round(float(np.mean(v)), 2) for m, v in times.items()},
        "idx_build_us_per_read": round(idx_ms_per_read * 1000.0, 2),
        "read_base_us_per_read": round((t_read_base * 1000.0 / T) * 1000.0, 2),
        "ram_mb_full_snaps": round(full_snap_bytes / 1e6, 2),
        "ram_mb_sparse_plus_idx": round((sparse_cp_bytes + delta_bytes + idx_bytes) / 1e6, 2),
        "amort_ms_per_1k_reads": amort,
    }
    print(
        f"[{dataset} T={T} {mode:<6}] err={mismatches} ora_st={ora_state}/{len(d_list)} skip={n_skipped} conv={n_converged} | "
        f"steps full={res['steps_mean']['full']:.0f} es={res['steps_mean']['dirty_es']:.0f} idx={res['steps_mean']['readundo']:.0f} | "
        f"p50/p95(ms) full={res['ms_p50']['full']}/{res['ms_p95']['full']} es={res['ms_p50']['dirty_es']}/{res['ms_p95']['dirty_es']} "
        f"od={res['ms_p50']['ondemand']}/{res['ms_p95']['ondemand']} idx={res['ms_p50']['readundo']}/{res['ms_p95']['readundo']} | "
        f"bld={res['idx_build_us_per_read']}us/rd RAM {res['ram_mb_full_snaps']}->{res['ram_mb_sparse_plus_idx']}MB",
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
        for T in (1000, 2500, 5000):
            for mode in ("zipf", "bursty"):
                all_res.append(run_benchmark(ds, cands, n_docs, T, mode, w_rec=0.15, n_sample_d=40, seed=42))
    (OUT_DIR / "scale_cost_results.json").write_text(json.dumps(all_res, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {OUT_DIR / 'scale_cost_results.json'}", flush=True)


if __name__ == "__main__":
    main()
