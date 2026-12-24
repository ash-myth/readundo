"""Step 1 Go/No-Go Gate for ReadUndo: real human-query IR benchmarks + dense embeddings.

Tests BEIR SciFact and NFCorpus with BAAI/bge-small-en-v1.5 (local RTX 3050, offline model).
Sweeps recency weight w_rec (including 0.0 relevance-only control and 1.0 LangChain default),
measures:
  - Real retrieval quality: Hit@4, Recall@4, nDCG@4
  - Ghost displacement after privileged oracle local restore of all k touched docs
  - ReadUndo exactness vs full replay (assert 0 mismatches)
  - Real wall-clock timing: full_replay vs early_stop vs ondemand_check vs readundo_index
  - Per-read index build overhead
"""

import io
import json
import math
import pathlib
import random
import time
import urllib.request
import zipfile
from collections import defaultdict

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

BEIR_DIR = pathlib.Path(__file__).resolve().parent.parent / "data_beir"
OUT_DIR = pathlib.Path(__file__).resolve().parent.parent / "results"


def download_beir(name: str) -> pathlib.Path:
    BEIR_DIR.mkdir(parents=True, exist_ok=True)
    target = BEIR_DIR / name
    if (target / "corpus.jsonl").exists() and (target / "queries.jsonl").exists() and (target / "qrels" / "test.tsv").exists():
        return target
    url = f"https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{name}.zip"
    print(f"Downloading {url}...", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        data = r.read()
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        zf.extractall(BEIR_DIR)
    print(f"Extracted {name} ({len(data)//1024} KB)", flush=True)
    return target


def load_beir(name: str):
    from datasets import load_dataset
    print(f"Loading BeIR/{name} from Hugging Face...", flush=True)
    corp = load_dataset(f"BeIR/{name}", "corpus", split="corpus")
    qs = load_dataset(f"BeIR/{name}", "queries", split="queries")
    qr = load_dataset(f"BeIR/{name}-qrels", split="test")

    doc_ids, doc_texts = [], []
    for o in corp:
        doc_ids.append(str(o["_id"]))
        txt = ((o.get("title") or "") + " " + (o.get("text") or "")).strip()
        doc_texts.append(txt[:1500])
    id2idx = {did: i for i, did in enumerate(doc_ids)}

    queries = {str(o["_id"]): o["text"] for o in qs}
    qrels = defaultdict(dict)
    for o in qr:
        qid = str(o["query-id"])
        did = str(o["corpus-id"])
        score = float(o["score"])
        if qid in queries and did in id2idx and score > 0:
            qrels[qid][id2idx[did]] = score

    valid_qids = sorted(qrels.keys())
    return doc_ids, doc_texts, [queries[q] for q in valid_qids], [qrels[q] for q in valid_qids]


def ndcg_at_k(hits, rel_dict, k=4):
    dcg = 0.0
    for rank, idx in enumerate(hits[:k]):
        rel = rel_dict.get(idx, 0.0)
        if rel > 0:
            dcg += (2.0 ** rel - 1.0) / math.log2(rank + 2.0)
    ideals = sorted(rel_dict.values(), reverse=True)[:k]
    idcg = sum((2.0 ** r - 1.0) / math.log2(i + 2.0) for i, r in enumerate(ideals))
    return (dcg / idcg) if idcg > 0 else 0.0


def recall_at_k(hits, rel_dict, k=4):
    if not rel_dict:
        return 0.0
    return sum(1 for idx in hits[:k] if idx in rel_dict) / len(rel_dict)


def build_candidates(doc_emb: np.ndarray, q_emb: np.ndarray, pool_size: int = 100):
    # Static top-pool_size candidate similarity table per query (like LangChain k=100 default buffer)
    sims = q_emb @ doc_emb.T  # (Q, D)
    cands = []
    for q in range(sims.shape[0]):
        row = sims[q]
        if pool_size < row.shape[0]:
            top = np.argpartition(-row, pool_size)[:pool_size]
            top = top[np.argsort(-row[top])]
        else:
            top = np.argsort(-row)
        cands.append((top.astype(np.int32), row[top].astype(np.float64)))
    return cands


def rank_topk(cand_ids, cand_sims, last, t, k, w_rec, base, gap):
    # Deterministic tie-break: higher score, then earlier candidate position (lower pos)
    if w_rec == 0.0:
        return cand_ids[:k].tolist()
    ages = (t - last[cand_ids]) * gap
    scores = cand_sims + w_rec * (base ** ages)
    # argsort descending with stable tie-break on pos
    order = np.argsort(-scores, kind="stable")[:k]
    return cand_ids[order].tolist()


def build_index(before_list, events_list, stream_cands, k, w_rec, base, gap):
    """O(Tk) extra work ReadUndo index over top-2k entries of each event."""
    first = {}
    t_len = len(events_list) - 1
    for t in range(t_len):
        cand_ids, cand_sims = stream_cands[t]
        b_t = before_list[t]
        if w_rec == 0.0:
            shortlist_pos = np.arange(min(2 * k, len(cand_ids)))
            scores = cand_sims[shortlist_pos]
        else:
            ages = (t - b_t[cand_ids]) * gap
            all_scores = cand_sims + w_rec * (base ** ages)
            shortlist_pos = np.argsort(-all_scores, kind="stable")[:min(2 * k, len(cand_ids))]
            scores = all_scores[shortlist_pos]
        if len(shortlist_pos) <= k:
            continue
        short_ids = cand_ids[shortlist_pos]
        winners_set = set(events_list[t])
        # Build keys (score, -pos)
        keys = [(float(scores[idx]), -int(shortlist_pos[idx])) for idx in range(len(shortlist_pos))]
        losers_idx = list(range(k, len(shortlist_pos)))
        owner0 = int(b_t[short_ids[losers_idx[0]]])
        lead_key = keys[losers_idx[0]]
        alt_key = (-float("inf"), 0)
        for li in losers_idx:
            if int(b_t[short_ids[li]]) != owner0:
                alt_key = keys[li]
                break
        weakest = {}
        strongest = {}
        for idx, doc_i in enumerate(short_ids):
            d = int(b_t[doc_i])
            if d < 0 or d in first:
                continue
            pos = int(shortlist_pos[idx])
            adj_s = float(cand_sims[pos]) + (w_rec * (base ** ((t - before_list[d][doc_i]) * gap)) if w_rec > 0 else 0.0)
            adj_key = (adj_s, -pos)
            if int(doc_i) in winners_set:
                if d not in weakest or adj_key < weakest[d]:
                    weakest[d] = adj_key
            else:
                if d not in strongest or adj_key > strongest[d]:
                    strongest[d] = adj_key
        for d, wk in weakest.items():
            rival = alt_key if d == owner0 else lead_key
            if wk < max(rival, strongest.get(d, rival)):
                first[d] = t
    return first


def ondemand_first_change(d, touched_set, before_list, events_list, stream_cands, k, w_rec, base, gap, stop):
    """Exact on-demand check: watch only events where a still-dirty doc from d enters top-k."""
    dirty = set(touched_set)
    for t in range(d + 1, stop):
        if not dirty:
            return None
        ev_set = set(events_list[t])
        if not (dirty & ev_set):
            continue
        # Test only at this event with dirty docs rolled back to before[d]
        cand_ids, cand_sims = stream_cands[t]
        b_t = before_list[t].copy()
        for doc_i in dirty:
            b_t[doc_i] = before_list[d][doc_i]
        hits = rank_topk(cand_ids, cand_sims, b_t, t, k, w_rec, base, gap)
        if set(hits) != ev_set:
            return t
        dirty -= ev_set
    return None


def eval_dataset(name: str, model: SentenceTransformer, k: int = 4, decay: float = 0.01,
                 pool_size: int = 100, stream_len: int = 64, n_streams: int = 16, gap: float = 1.0):
    doc_ids, doc_texts, q_texts, qrels = load_beir(name)
    print(f"\n=== {name}: {len(doc_texts)} docs, {len(q_texts)} queries ===", flush=True)
    t0 = time.perf_counter()
    doc_emb = model.encode(doc_texts, batch_size=128, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
    q_emb = model.encode(q_texts, batch_size=128, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
    print(f"Encoded in {time.perf_counter()-t0:.1f}s (device={model.device})", flush=True)

    all_cands = build_candidates(doc_emb, q_emb, pool_size=pool_size)
    n_docs = len(doc_texts)
    base = 1.0 - decay

    # Also measure pure relevance baseline quality across ALL queries
    rel_hit4 = np.mean([1.0 if any(d in qrels[q] for d in all_cands[q][0][:k]) else 0.0 for q in range(len(q_texts))])
    rel_ndcg4 = np.mean([ndcg_at_k(all_cands[q][0][:k].tolist(), qrels[q], k) for q in range(len(q_texts))])
    rel_rec4 = np.mean([recall_at_k(all_cands[q][0][:k].tolist(), qrels[q], k) for q in range(len(q_texts))])
    print(f"Pure dense bge-small-en-v1.5 quality ({len(q_texts)} queries): Hit@4={rel_hit4:.3f} Recall@4={rel_rec4:.3f} nDCG@4={rel_ndcg4:.3f}", flush=True)

    results = []
    for w_rec in (0.0, 0.05, 0.1, 0.25, 0.5, 1.0):
        tot = mismatches = 0
        orig_state = orig_set = orig_top1 = 0
        dir_state = dir_set = dir_top1 = 0
        ora_state = ora_set = ora_top1 = ora_hit_diff = 0
        clean_hits = []
        clean_ndcgs = []
        steps_full = steps_es = steps_od = steps_idx = 0
        t_full = t_es = t_od = t_idx = t_build = 0.0
        n_skipped = 0
        od_checks = 0

        for seed in range(n_streams):
            rng = random.Random(1000 + seed)
            order = rng.sample(range(len(q_texts)), stream_len + 1)
            stream_cands = [all_cands[q] for q in order]
            initial = np.array([-rng.randint(1, 72) for _ in range(n_docs)], dtype=np.float64)

            before_list, events_list = [], []
            last = initial.copy()
            for t in range(stream_len + 1):
                before_list.append(last.copy())
                c_ids, c_sims = stream_cands[t]
                hits = rank_topk(c_ids, c_sims, last, t, k, w_rec, base, gap)
                events_list.append(hits)
                for i in hits:
                    last[i] = t

            stop = stream_len
            probe_q = order[stop]
            tb0 = time.perf_counter()
            idx_map = build_index(before_list, events_list, stream_cands, k, w_rec, base, gap)
            t_build += (time.perf_counter() - tb0)

            for d in range(stop - 1):
                tot += 1
                p_ids, p_sims = stream_cands[stop]

                # 1. Full replay (ground truth reference)
                tf0 = time.perf_counter()
                clean = before_list[d].copy()
                obs_flip = None
                for t in range(d + 1, stop):
                    c_ids, c_sims = stream_cands[t]
                    hits = rank_topk(c_ids, c_sims, clean, t, k, w_rec, base, gap)
                    if obs_flip is None and set(hits) != set(events_list[t]):
                        obs_flip = t
                    for i in hits:
                        clean[i] = t
                t_full += (time.perf_counter() - tf0)
                steps_full += (stop - d - 1)

                # Verify exactness of index!
                pred_flip = idx_map.get(d)
                if pred_flip != obs_flip:
                    mismatches += 1

                # 2. Early-stop baseline
                te0 = time.perf_counter()
                es = before_list[d].copy()
                w_es = 0
                for t in range(d + 1, stop):
                    w_es += 1
                    c_ids, c_sims = stream_cands[t]
                    hits = rank_topk(c_ids, c_sims, es, t, k, w_rec, base, gap)
                    for i in hits:
                        es[i] = t
                    if np.array_equal(es, before_list[t + 1]):
                        es = before_list[stop].copy()
                        break
                t_es += (time.perf_counter() - te0)
                steps_es += w_es

                # 3. On-demand first-change check + early-stop replay
                tod0 = time.perf_counter()
                od_flip = ondemand_first_change(d, events_list[d], before_list, events_list, stream_cands, k, w_rec, base, gap, stop)
                cut_od = stop if od_flip is None else od_flip
                od_s = before_list[cut_od].copy()
                for i in events_list[d]:
                    if od_s[i] == d:
                        od_s[i] = before_list[d][i]
                w_od = 0
                for t in range(cut_od, stop):
                    w_od += 1
                    c_ids, c_sims = stream_cands[t]
                    hits = rank_topk(c_ids, c_sims, od_s, t, k, w_rec, base, gap)
                    for i in hits:
                        od_s[i] = t
                    if np.array_equal(od_s, before_list[t + 1]):
                        od_s = before_list[stop].copy()
                        break
                t_od += (time.perf_counter() - tod0)
                steps_od += w_od

                # 4. ReadUndo indexed repair + early-stop replay
                ti0 = time.perf_counter()
                cut = stop if pred_flip is None else pred_flip
                if pred_flip is None:
                    n_skipped += 1
                rep = before_list[cut].copy()
                for i in events_list[d]:
                    if rep[i] == d:
                        rep[i] = before_list[d][i]
                w_idx = 0
                for t in range(cut, stop):
                    w_idx += 1
                    c_ids, c_sims = stream_cands[t]
                    hits = rank_topk(c_ids, c_sims, rep, t, k, w_rec, base, gap)
                    for i in hits:
                        rep[i] = t
                    if np.array_equal(rep, before_list[t + 1]):
                        rep = before_list[stop].copy()
                        break
                t_idx += (time.perf_counter() - ti0)
                steps_idx += w_idx

                if not np.array_equal(rep, clean) or not np.array_equal(od_s, clean) or not np.array_equal(es, clean):
                    mismatches += 1

                # Evaluate probe distortions
                target = rank_topk(p_ids, p_sims, clean, stop, k, w_rec, base, gap)
                t_hit = int(any(i in qrels[probe_q] for i in target))
                clean_hits.append(t_hit)
                clean_ndcgs.append(ndcg_at_k(target, qrels[probe_q], k))

                orig_s = before_list[stop]
                direct = orig_s.copy()
                oracle = orig_s.copy()
                for i in events_list[d]:
                    if direct[i] == d:
                        direct[i] = before_list[d][i]
                    oracle[i] = clean[i]

                o_h = rank_topk(p_ids, p_sims, orig_s, stop, k, w_rec, base, gap)
                d_h = rank_topk(p_ids, p_sims, direct, stop, k, w_rec, base, gap)
                r_h = rank_topk(p_ids, p_sims, oracle, stop, k, w_rec, base, gap)

                orig_state += int(not np.array_equal(orig_s, clean))
                orig_set += int(set(o_h) != set(target))
                orig_top1 += int(o_h[0] != target[0])
                dir_state += int(not np.array_equal(direct, clean))
                dir_set += int(set(d_h) != set(target))
                dir_top1 += int(d_h[0] != target[0])
                ora_state += int(not np.array_equal(oracle, clean))
                ora_set += int(set(r_h) != set(target))
                ora_top1 += int(r_h[0] != target[0])
                ora_hit_diff += int(int(any(i in qrels[probe_q] for i in r_h)) != t_hit)

        row = {
            "dataset": name, "w_rec": w_rec, "tot": tot, "mismatches": mismatches,
            "clean_hit4": round(float(np.mean(clean_hits)), 3),
            "clean_ndcg4": round(float(np.mean(clean_ndcgs)), 3),
            "orig_state": orig_state, "orig_set": orig_set, "orig_top1": orig_top1,
            "dir_state": dir_state, "dir_set": dir_set, "dir_top1": dir_top1,
            "ora_state": ora_state, "ora_set": ora_set, "ora_top1": ora_top1,
            "ora_hit_diff": ora_hit_diff,
            "skipped": n_skipped,
            "steps_full": steps_full, "steps_es": steps_es, "steps_od": steps_od, "steps_idx": steps_idx,
            "ms_full": round(t_full * 1000, 1), "ms_es": round(t_es * 1000, 1),
            "ms_od": round(t_od * 1000, 1), "ms_idx": round(t_idx * 1000, 1),
            "ms_build_total": round(t_build * 1000, 1),
        }
        results.append(row)
        print(
            f"w={w_rec:<4} hit4={row['clean_hit4']:.3f} ndcg={row['clean_ndcg4']:.3f} "
            f"err={mismatches} | ora: st={ora_state:3d} set={ora_set:3d} top1={ora_top1:3d} hdiff={ora_hit_diff:2d} | "
            f"steps full={steps_full} es={steps_es} od={steps_od} idx={steps_idx} | "
            f"ms full={row['ms_full']} es={row['ms_es']} od={row['ms_od']} idx={row['ms_idx']} bld={row['ms_build_total']}",
            flush=True,
        )
    return results


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer("BAAI/bge-small-en-v1.5", device=device, local_files_only=True)
    all_res = []
    for ds in ("scifact", "nfcorpus"):
        all_res.extend(eval_dataset(ds, model))
    (OUT_DIR / "beir_gate_results.json").write_text(json.dumps(all_res, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {OUT_DIR / 'beir_gate_results.json'}", flush=True)


if __name__ == "__main__":
    main()
