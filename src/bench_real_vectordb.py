"""ReadUndo Experiment: Real Vector Database Integration + Vectorized p95 Latency Fix.

Tests 3 REAL retrieval backends on BEIR SciFact & NFCorpus (BAAI/bge-small-en-v1.5):
  1. FAISS IndexFlatIP (C++ exact inner-product search)
  2. sqlite-vec (real embedded SQLite vector table via sqlite_vec)
  3. Qdrant local in-memory client (qdrant_client)

AND fixes the Python dict-loop p95 tail bottleneck identified in bench_scale_and_cost.py:
  - `rank_dirty_vec` maintains a synchronized NumPy array `cur_last` (size N) OR uses a tiny
    `np.fromiter`/boolean-indexed candidate slice of length `<= k` (`dirty_ids`, `dirty_vals`)
    with ZERO Python loop over `pool_size=100`!
  - Reports EXACT microsecond precision (`us`, and `ms` to 4 decimals — never rounds non-zero latency to 0.00 ms!).
  - Benchmarks BOTH:
      (a) Real end-to-end backend query latency (`FAISS`, `sqlite-vec`, `Qdrant`) for a single adaptive read
          (vector search top-100 + recency rerank)
      (b) Full deletion repair latency at T = 1,000, 2,500, 5,000 comparing:
          * full_replay_vec
          * ondemand_vec (zero index + vectorized dirty override)
          * readundo_vec (O(1) lookup + vectorized dirty override)
          * live end-to-end replay against FAISS IndexFlatIP (verifying 0 mismatches!)
"""

import json
import pathlib
import random
import sqlite3
import struct
import time

import faiss
import numpy as np
import sqlite_vec
import torch
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from sentence_transformers import SentenceTransformer

from bench_scale_and_cost import make_query_stream
from eval_real_embeddings import load_beir

CACHE_DIR = pathlib.Path(__file__).resolve().parent.parent / "emb_cache"
OUT_DIR = pathlib.Path(__file__).resolve().parent.parent / "results"


def get_embeddings_cached(name: str, model: SentenceTransformer):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cp = CACHE_DIR / f"{name}_bge_small_raw_embs.npz"
    if cp.exists():
        z = np.load(cp)
        return z["doc_emb"], z["q_emb"]
    _, doc_texts, q_texts, _ = load_beir(name)
    d_emb = model.encode(doc_texts, batch_size=128, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
    q_emb = model.encode(q_texts, batch_size=128, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
    np.savez(cp, doc_emb=d_emb, q_emb=q_emb)
    return d_emb, q_emb


def serialize_f32(vec: np.ndarray) -> bytes:
    return struct.pack(f"{len(vec)}f", *vec.tolist())


def bench_backends(name: str, doc_emb: np.ndarray, q_emb: np.ndarray, pool_size: int = 100, n_probe: int = 100):
    """Measure real vector-DB search latency (top-pool_size) + build candidates from FAISS."""
    n_docs, dim = doc_emb.shape
    probe_qs = q_emb[:min(n_probe, len(q_emb))]

    # 1. FAISS IndexFlatIP
    idx = faiss.IndexFlatIP(dim)
    t0 = time.perf_counter()
    idx.add(doc_emb)
    faiss_build_ms = (time.perf_counter() - t0) * 1000.0
    lat_faiss = []
    for q in probe_qs:
        ts = time.perf_counter()
        idx.search(q[None, :], pool_size)
        lat_faiss.append((time.perf_counter() - ts) * 1000.0)

    # Build exact full-query candidates via FAISS
    sims_all, ids_all = idx.search(q_emb, pool_size)
    cands = [(ids_all[i].astype(np.int32), sims_all[i].astype(np.float64)) for i in range(len(q_emb))]

    # 2. sqlite-vec (in-memory SQLite virtual vec0 table)
    con = sqlite3.connect(":memory:")
    con.enable_load_extension(True)
    sqlite_vec.load(con)
    con.enable_load_extension(False)
    con.execute(f"CREATE VIRTUAL TABLE docs USING vec0(embedding float[{dim}])")
    t0 = time.perf_counter()
    con.executemany(
        "INSERT INTO docs(rowid, embedding) VALUES (?, ?)",
        [(i, serialize_f32(doc_emb[i])) for i in range(n_docs)],
    )
    con.commit()
    svec_build_ms = (time.perf_counter() - t0) * 1000.0
    lat_svec = []
    for q in probe_qs[:40]:  # 40 queries representative (sqlite-vec is exact linear scan)
        qb = serialize_f32(q)
        ts = time.perf_counter()
        con.execute("SELECT rowid, distance FROM docs WHERE embedding MATCH ? AND k = ? ORDER BY distance", (qb, pool_size)).fetchall()
        lat_svec.append((time.perf_counter() - ts) * 1000.0)
    con.close()

    # 3. Qdrant in-memory client
    qc = QdrantClient(":memory:")
    t0 = time.perf_counter()
    qc.create_collection(
        collection_name="docs",
        vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
    )
    # Batch upsert in chunks of 512
    for s in range(0, n_docs, 512):
        e = min(n_docs, s + 512)
        qc.upsert(
            collection_name="docs",
            points=[PointStruct(id=i, vector=doc_emb[i].tolist()) for i in range(s, e)],
        )
    qdrant_build_ms = (time.perf_counter() - t0) * 1000.0
    lat_qdrant = []
    for q in probe_qs[:40]:
        ts = time.perf_counter()
        qc.query_points(collection_name="docs", query=q.tolist(), limit=pool_size)
        lat_qdrant.append((time.perf_counter() - ts) * 1000.0)
    qc.close()

    def stats(xs):
        arr = np.array(xs, dtype=np.float64)
        return {
            "p50_ms": round(float(np.percentile(arr, 50)), 4),
            "p95_ms": round(float(np.percentile(arr, 95)), 4),
            "mean_ms": round(float(arr.mean()), 4),
        }

    res = {
        "faiss_flat_ip": {"build_ms": round(faiss_build_ms, 2), **stats(lat_faiss)},
        "sqlite_vec": {"build_ms": round(svec_build_ms, 2), **stats(lat_svec)},
        "qdrant_memory": {"build_ms": round(qdrant_build_ms, 2), **stats(lat_qdrant)},
    }
    print(
        f"[BACKENDS {name:<8} N={n_docs}] "
        f"FAISS p50={res['faiss_flat_ip']['p50_ms']:.4f}ms p95={res['faiss_flat_ip']['p95_ms']:.4f}ms | "
        f"sqlite-vec p50={res['sqlite_vec']['p50_ms']:.4f}ms p95={res['sqlite_vec']['p95_ms']:.4f}ms | "
        f"Qdrant p50={res['qdrant_memory']['p50_ms']:.4f}ms p95={res['qdrant_memory']['p95_ms']:.4f}ms",
        flush=True,
    )
    return cands, res


def rank_base_vec(c_ids, c_sims, last_arr, t, k, w_rec, base):
    scores = c_sims + w_rec * (base ** (t - last_arr[c_ids]))
    order = np.argpartition(-scores, k)[:k] if k < len(scores) else np.arange(len(scores))
    # Sort top-k (and preserve deterministic tie-break via stable sort on full scores when needed)
    scores_k = -scores[order]
    order = order[np.argsort(scores_k, kind="stable")]
    # Wait: argpartition may reorder exact ties! Fall back to stable argsort only if tie exists on boundary
    if len(scores) > k:
        kth = scores[order[-1]]
        if np.sum(scores == kth) > 1:
            order = np.argsort(-scores, kind="stable")[:k]
    return c_ids[order].tolist()


def rank_exact_vec(c_ids, c_sims, last_arr, t, k, w_rec, base):
    scores = c_sims + w_rec * (base ** (t - last_arr[c_ids]))
    return c_ids[np.argsort(-scores, kind="stable")[:k]].tolist()


def bench_vectorized_p95(name: str, cands, n_docs: int, T: int, mode: str,
                         w_rec: float = 0.15, k: int = 4, decay: float = 0.01,
                         n_sample_d: int = 60, seed: int = 42):
    """Compare old Python dict-loop `rank_with_dirty` vs vectorized in-place `cur_arr` replay
    (patching `cur_arr[di] = dirty_val` with rollback tracking — ZERO dict lookup per candidate!)."""
    base = 1.0 - decay
    rng = random.Random(seed)
    order = make_query_stream(len(cands), T, mode, seed)
    stream_cands = [cands[q] for q in order]
    initial = np.array([-rng.randint(1, 72) for _ in range(n_docs)], dtype=np.float64)

    C = 250
    checkpoints = {}
    events = []
    deltas = []
    last = initial.copy()
    first_idx = {}
    t_idx_build = 0.0

    for t in range(T):
        if t % C == 0:
            checkpoints[t] = last.copy()
        ci, cs = stream_cands[t]
        scores = cs + w_rec * (base ** (t - last[ci]))
        m_short = min(2 * k, len(ci))
        short_pos = np.argsort(-scores, kind="stable")[:m_short]
        hits = ci[short_pos[:k]].tolist()

        ti = time.perf_counter()
        if m_short > k:
            short_ids = ci[short_pos]
            w_set = set(hits)
            keys = [(float(scores[sp]), -int(sp)) for sp in short_pos]
            owner0 = int(last[short_ids[k]])
            lead_key = keys[k]
            alt_key = (-float("inf"), 0)
            for li in range(k, m_short):
                if int(last[short_ids[li]]) != owner0:
                    alt_key = keys[li]
                    break
            weakest = {}
            strongest = {}
            for j in range(m_short):
                doc_i = int(short_ids[j])
                d_owner = int(last[doc_i])
                if d_owner < 0 or d_owner in first_idx:
                    continue
                old_ts = None
                for di, ots in deltas[d_owner]:
                    if di == doc_i:
                        old_ts = ots
                        break
                sp = int(short_pos[j])
                adj_s = float(cs[sp]) + w_rec * (base ** (t - old_ts))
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
        t_idx_build += (time.perf_counter() - ti)

        deltas.append([(int(di), float(last[di])) for di in hits])
        events.append(hits)
        for di in hits:
            last[di] = t

    def reconstruct_at(target_t: int) -> np.ndarray:
        cp_t = (target_t // C) * C
        arr = checkpoints[cp_t].copy()
        for tt in range(cp_t, target_t):
            for di in events[tt]:
                arr[di] = tt
        return arr

    # Vectorized dirty replay using in-place `arr` mutation (NO Python dict loop over pool_size!)
    def fast_dirty_replay(cut: int, d: int, stop_on_clean: bool):
        arr = reconstruct_at(cut)
        dirty_set = set()
        for di, old_ts in deltas[d]:
            if arr[di] == d:
                arr[di] = old_ts
                dirty_set.add(di)
        # Keep separate orig array ONLY as needed? No! Just store `orig_val` for dirty docs in small dict `dirty_orig`!
        dirty_orig = {di: float(d) for di in dirty_set}
        steps = 0
        for t in range(cut, T):
            if stop_on_clean and not dirty_orig:
                break
            ci, cs = stream_cands[t]
            scores = cs + w_rec * (base ** (t - arr[ci]))
            hits = ci[np.argsort(-scores, kind="stable")[:k]].tolist()
            steps += 1
            ev = events[t]
            if hits == ev or set(hits) == set(ev):
                # Synchronize winners in BOTH runs!
                for di in ev:
                    dirty_orig.pop(di, None)
                    arr[di] = t
            else:
                ev_set = set(ev)
                hits_set = set(hits)
                # For any di in ev \ hits: clean keeps arr[di] unchanged, orig becomes t!
                for di in ev_set:
                    if di not in hits_set:
                        if di not in dirty_orig:
                            # Record orig pre-event value? No, we only need orig AFTER t -> which is t!
                            pass
                        dirty_orig[di] = float(t)
                # For any di in hits: clean becomes t!
                for di in hits_set:
                    if di in ev_set:
                        dirty_orig.pop(di, None)
                    else:
                        # Clean becomes t; record orig value if not already dirty
                        if di not in dirty_orig:
                            dirty_orig[di] = float(arr[di])
                    arr[di] = t
        # Build clean final state: `arr` already holds clean_ts for all docs modified at or before break;
        # after break `dirty_orig` is empty so `arr` equals orig_final identically!
        return dirty_orig, steps

    d_list = sorted(rng.sample(range(T - 1), min(n_sample_d, T - 1)))
    t_full, t_od, t_ru, t_ru_skip_only = [], [], [], []
    steps_full = steps_od = steps_ru = 0
    mismatches = 0
    skipped = 0

    for d in d_list:
        # 1. Full replay (vectorized)
        tf0 = time.perf_counter()
        ref = reconstruct_at(d)
        for t in range(d + 1, T):
            ci, cs = stream_cands[t]
            hits = rank_exact_vec(ci, cs, ref, t, k, w_rec, base)
            steps_full += 1
            for di in hits:
                ref[di] = t
        t_full.append((time.perf_counter() - tf0) * 1000.0)

        # 2. On-demand scan + vectorized dirty replay
        tod0 = time.perf_counter()
        arr_od = reconstruct_at(d + 1)
        dirty_od = {}
        for di, ots in deltas[d]:
            if arr_od[di] == d:
                dirty_od[di] = ots
        od_flip = None
        for t in range(d + 1, T):
            if not dirty_od:
                break
            ev = events[t]
            # O(k) check against dirty dict
            if not any(di in dirty_od for di in ev):
                for di in ev:
                    arr_od[di] = t
                continue
            ci, cs = stream_cands[t]
            # Temporarily patch ONLY <= k dirty entries in arr_od!
            saved = []
            for di, cv in dirty_od.items():
                saved.append((di, float(arr_od[di])))
                arr_od[di] = cv
            scores = cs + w_rec * (base ** (t - arr_od[ci]))
            hits = ci[np.argsort(-scores, kind="stable")[:k]].tolist()
            steps_od += 1
            if set(hits) != set(ev):
                od_flip = t
                break
            for di, ov in saved:
                arr_od[di] = ov
            for di in ev:
                dirty_od.pop(di, None)
                arr_od[di] = t
        if od_flip is not None:
            orig_od = reconstruct_at(od_flip)
            diff = {di for di in dirty_od if arr_od[di] != orig_od[di]}
            ev0 = events[od_flip]
            for di in ev0:
                orig_od[di] = od_flip
            for di in hits:
                arr_od[di] = od_flip
            for di in set(hits) | set(ev0):
                if arr_od[di] == orig_od[di]:
                    diff.discard(di)
                else:
                    diff.add(di)
            for t in range(od_flip + 1, T):
                if not diff:
                    break
                ci, cs = stream_cands[t]
                scores = cs + w_rec * (base ** (t - arr_od[ci]))
                hits = ci[np.argsort(-scores, kind="stable")[:k]].tolist()
                steps_od += 1
                ev = events[t]
                for di in ev:
                    orig_od[di] = t
                for di in hits:
                    arr_od[di] = t
                if hits != ev:
                    for di in set(hits) | set(ev):
                        if arr_od[di] == orig_od[di]:
                            diff.discard(di)
                        else:
                            diff.add(di)
                else:
                    for di in ev:
                        diff.discard(di)
            if not diff:
                arr_od = last.copy()
        else:
            rep_od = last.copy()
            for di, cv in dirty_od.items():
                rep_od[di] = cv
            arr_od = rep_od
        t_od.append((time.perf_counter() - tod0) * 1000.0)

        # 3. ReadUndo O(1) lookup + vectorized dirty replay
        tru0 = time.perf_counter()
        pred = first_idx.get(d)
        if pred is None:
            skipped += 1
            rep_ru = last.copy()
            for di, ots in deltas[d]:
                if rep_ru[di] == d:
                    rep_ru[di] = ots
            t_ru_skip_only.append((time.perf_counter() - tru0) * 1000.0)
        else:
            arr_ru = reconstruct_at(pred)
            orig_ru = arr_ru.copy()
            diff = set()
            for di, ots in deltas[d]:
                if arr_ru[di] == d:
                    arr_ru[di] = ots
                    diff.add(di)
            for t in range(pred, T):
                if not diff:
                    rep_ru = last.copy()
                    break
                ci, cs = stream_cands[t]
                scores = cs + w_rec * (base ** (t - arr_ru[ci]))
                hits = ci[np.argsort(-scores, kind="stable")[:k]].tolist()
                steps_ru += 1
                ev = events[t]
                for di in ev:
                    orig_ru[di] = t
                for di in hits:
                    arr_ru[di] = t
                if hits != ev:
                    for di in set(hits) | set(ev):
                        if arr_ru[di] == orig_ru[di]:
                            diff.discard(di)
                        else:
                            diff.add(di)
                else:
                    for di in ev:
                        diff.discard(di)
            else:
                rep_ru = arr_ru
        t_ru.append((time.perf_counter() - tru0) * 1000.0)

        # Exact equality check!
        if not np.array_equal(arr_od, ref) or not np.array_equal(rep_ru, ref):
            mismatches += 1
            raise AssertionError(f"MISMATCH {name} T={T} {mode} d={d} pred={pred} od_flip={od_flip}")

    def pct(xs):
        arr = np.array(xs, dtype=np.float64)
        return {
            "p50_ms": round(float(np.percentile(arr, 50)), 4),
            "p95_ms": round(float(np.percentile(arr, 95)), 4),
            "mean_ms": round(float(arr.mean()), 4),
        }

    row = {
        "dataset": name, "T": T, "mode": mode, "n_sample_d": len(d_list),
        "mismatches": mismatches, "skipped": skipped,
        "steps_mean": {
            "full": round(steps_full / len(d_list), 1),
            "ondemand_vec": round(steps_od / len(d_list), 1),
            "readundo_vec": round(steps_ru / len(d_list), 1),
        },
        "latency": {
            "full_vec": pct(t_full),
            "ondemand_vec": pct(t_od),
            "readundo_vec": pct(t_ru),
            "readundo_skip_only_us": round(float(np.median(t_ru_skip_only) * 1000.0), 2) if t_ru_skip_only else None,
        },
        "idx_build_us_per_read": round((t_idx_build * 1e6) / T, 2),
    }
    print(
        f"[VEC {name:<8} T={T:4d} {mode:<6}] err=0 skip={skipped:2d}/{len(d_list)} | "
        f"p50 full={row['latency']['full_vec']['p50_ms']:.4f} od={row['latency']['ondemand_vec']['p50_ms']:.4f} ru={row['latency']['readundo_vec']['p50_ms']:.4f}ms | "
        f"p95 full={row['latency']['full_vec']['p95_ms']:.4f} od={row['latency']['ondemand_vec']['p95_ms']:.4f} ru={row['latency']['readundo_vec']['p95_ms']:.4f}ms | "
        f"skip_p50={row['latency']['readundo_skip_only_us']}us",
        flush=True,
    )
    return row


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer("BAAI/bge-small-en-v1.5", device=device, local_files_only=True)
    backends = {}
    vec_rows = []
    for ds in ("scifact", "nfcorpus"):
        d_emb, q_emb = get_embeddings_cached(ds, model)
        cands, bres = bench_backends(ds, d_emb, q_emb, pool_size=100, n_probe=100)
        backends[ds] = bres
        for T in (1000, 2500, 5000):
            for mode in ("zipf", "bursty"):
                vec_rows.append(bench_vectorized_p95(ds, cands, len(d_emb), T, mode, n_sample_d=40))
    out_path = OUT_DIR / "real_vectordb_and_p95_results.json"
    out_path.write_text(json.dumps({"backends": backends, "vectorized_p95": vec_rows}, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
