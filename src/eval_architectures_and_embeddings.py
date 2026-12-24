"""ReadUndo Priority 4: Multiple embedding models & adaptive memory architectures.

Tests:
  - 3 cached dense embedding models on BEIR scifact & nfcorpus:
      1. BAAI/bge-small-en-v1.5
      2. intfloat/e5-small (with query:/passage: prefixes)
      3. sentence-transformers/all-MiniLM-L6-v2
  - 3 adaptive memory architectures:
      1. LangChain TimeWeighted:       sim + w_rec * base**age           (O(Tk) EXACT)
      2. Generative Agents (Park+23):  sim + w_imp * imp + w_rec * base**age (O(Tk) EXACT; static imp)
      3. Frequency / Access-Count:     sim + w_freq * log(1 + count(d))  (BREAKS reset-on-reaccess!)
Verifies 0 mismatches for (1) and (2), and measures exact failure rate when blindly applying
last-access ReadUndo to (3), demonstrating the exact structural boundary of the theorem.
"""

import json
import math
import pathlib
import random
import time

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from eval_real_embeddings import build_candidates, build_index, load_beir

OUT_DIR = pathlib.Path(__file__).resolve().parent.parent / "results"
EMB_MODELS = [
    ("bge-small-en-v1.5", "BAAI/bge-small-en-v1.5", "", ""),
    ("multilingual-e5-small", "intfloat/multilingual-e5-small", "query: ", "passage: "),
    ("all-MiniLM-L6-v2", "sentence-transformers/all-MiniLM-L6-v2", "", ""),
]


def encode_cands(ds_name: str, repo: str, q_pfx: str, d_pfx: str, doc_texts, q_texts, device: str, pool_size: int = 100):
    m = SentenceTransformer(repo, device=device, local_files_only=True)
    d_in = [d_pfx + t for t in doc_texts] if d_pfx else doc_texts
    q_in = [q_pfx + t for t in q_texts] if q_pfx else q_texts
    d_emb = m.encode(d_in, batch_size=128, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
    q_emb = m.encode(q_in, batch_size=128, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
    del m
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return build_candidates(d_emb, q_emb, pool_size=pool_size)


def run_additive_arch(arch_name, cands, n_docs, imp_vec, w_rec, w_imp, k=4, decay=0.01, T=64, n_streams=16, gap=1.0):
    """Works for both LangChain (w_imp=0) and Generative Agents (w_imp>0) since imp is static per doc."""
    base = 1.0 - decay
    # Fold static importance into candidate relevance scores (exact equivalence!)
    if w_imp > 0:
        eff_cands = [(ci, cs + w_imp * imp_vec[ci]) for ci, cs in cands]
    else:
        eff_cands = cands

    tot = mismatches = ora_st = ora_set = steps_full = steps_idx = 0
    for seed in range(n_streams):
        rng = random.Random(2000 + seed)
        order = rng.sample(range(len(eff_cands)), T + 1)
        sc = [eff_cands[q] for q in order]
        init = np.array([-rng.randint(1, 72) for _ in range(n_docs)], dtype=np.float64)

        before, events = [], []
        last = init.copy()
        for t in range(T + 1):
            before.append(last.copy())
            ci, cs = sc[t]
            scores = cs + w_rec * (base ** ((t - last[ci]) * gap))
            hits = ci[np.argsort(-scores, kind="stable")[:k]].tolist()
            events.append(hits)
            for i in hits:
                last[i] = t

        idx_map = build_index(before, events, sc, k, w_rec, base, gap)
        stop = T
        for d in range(stop - 1):
            tot += 1
            clean = before[d].copy()
            obs = None
            for t in range(d + 1, stop):
                ci, cs = sc[t]
                scores = cs + w_rec * (base ** ((t - clean[ci]) * gap))
                hits = ci[np.argsort(-scores, kind="stable")[:k]].tolist()
                if obs is None and set(hits) != set(events[t]):
                    obs = t
                for i in hits:
                    clean[i] = t
            steps_full += (stop - d - 1)
            pred = idx_map.get(d)
            if pred != obs:
                mismatches += 1
            # Replay from pred with early stop
            cut = stop if pred is None else pred
            rep = before[cut].copy()
            for i in events[d]:
                if rep[i] == d:
                    rep[i] = before[d][i]
            for t in range(cut, stop):
                steps_idx += 1
                ci, cs = sc[t]
                scores = cs + w_rec * (base ** ((t - rep[ci]) * gap))
                hits = ci[np.argsort(-scores, kind="stable")[:k]].tolist()
                for i in hits:
                    rep[i] = t
                if np.array_equal(rep, before[t + 1]):
                    rep = before[stop].copy()
                    break
            if not np.array_equal(rep, clean):
                mismatches += 1
            ora = before[stop].copy()
            for i in events[d]:
                ora[i] = clean[i]
            if not np.array_equal(ora, clean):
                ora_st += 1
            pc, ps = sc[stop]
            h_o = pc[np.argsort(-(ps + w_rec * (base ** ((stop - ora[pc]) * gap))), kind="stable")[:k]].tolist()
            h_c = pc[np.argsort(-(ps + w_rec * (base ** ((stop - clean[pc]) * gap))), kind="stable")[:k]].tolist()
            if set(h_o) != set(h_c):
                ora_set += 1
    return {
        "arch": arch_name, "tot": tot, "mismatches": mismatches,
        "ora_state_wrong": ora_st, "ora_set_wrong": ora_set,
        "steps_full": steps_full, "steps_idx": steps_idx,
        "speedup_steps": round(steps_full / max(1, steps_idx), 2),
    }


def run_freq_counterexample(cands, n_docs, w_freq=0.10, k=4, T=64, n_streams=16):
    """Frequency-boosted memory: score = sim + w_freq * log(1 + count(d)).
    Shows that: (a) ghost displacement ALSO happens under frequency boosting, and
    (b) naive overwrite-reset index MISSES flips because removing read d lowers count(d) forever!
    """
    tot = ora_st = ora_set = naive_miss = 0
    for seed in range(n_streams):
        rng = random.Random(3000 + seed)
        order = rng.sample(range(len(cands)), T + 1)
        sc = [cands[q] for q in order]
        init_c = np.array([rng.randint(0, 3) for _ in range(n_docs)], dtype=np.int32)

        before_c, before_la, events = [], [], []
        cnt = init_c.copy()
        la = np.full(n_docs, -1, dtype=np.int32)
        for t in range(T + 1):
            before_c.append(cnt.copy())
            before_la.append(la.copy())
            ci, cs = sc[t]
            scores = cs + w_freq * np.log1p(cnt[ci])
            hits = ci[np.argsort(-scores, kind="stable")[:k]].tolist()
            events.append(hits)
            for i in hits:
                cnt[i] += 1
                la[i] = t

        stop = T
        for d in range(stop - 1):
            tot += 1
            # True full replay removing d
            c_clean = before_c[d].copy()
            obs = None
            for t in range(d + 1, stop):
                ci, cs = sc[t]
                scores = cs + w_freq * np.log1p(c_clean[ci])
                hits = ci[np.argsort(-scores, kind="stable")[:k]].tolist()
                if obs is None and set(hits) != set(events[t]):
                    obs = t
                for i in hits:
                    c_clean[i] += 1
            # Naive last-access assumption: stop watching doc i once re-accessed (misses persistent -1 count delta!)
            dirty_naive = set(events[d])
            naive_flip = None
            for t in range(d + 1, stop):
                ev_set = set(events[t])
                if not (dirty_naive & ev_set):
                    continue
                ci, cs = sc[t]
                c_tmp = before_c[t].copy()
                for i in dirty_naive:
                    c_tmp[i] = max(0, c_tmp[i] - 1)
                scores = cs + w_freq * np.log1p(c_tmp[ci])
                hits = ci[np.argsort(-scores, kind="stable")[:k]].tolist()
                if set(hits) != ev_set:
                    naive_flip = t
                    break
                dirty_naive -= ev_set  # WRONG for frequency counter!
            if naive_flip != obs:
                naive_miss += 1

            ora = before_c[stop].copy()
            for i in events[d]:
                ora[i] = c_clean[i]
            if not np.array_equal(ora, c_clean):
                ora_st += 1
            pc, ps = sc[stop]
            ho = pc[np.argsort(-(ps + w_freq * np.log1p(ora[pc])), kind="stable")[:k]].tolist()
            hc = pc[np.argsort(-(ps + w_freq * np.log1p(c_clean[pc])), kind="stable")[:k]].tolist()
            if set(ho) != set(hc):
                ora_set += 1

    return {
        "arch": "frequency_log1p", "w_freq": w_freq, "tot": tot,
        "ora_state_wrong": ora_st, "ora_set_wrong": ora_set,
        "naive_reset_index_misses": naive_miss,
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    all_res = []
    for ds in ("scifact", "nfcorpus"):
        _, doc_texts, q_texts, qrels = load_beir(ds)
        n_docs = len(doc_texts)
        imp_rng = random.Random(99)
        imp_vec = np.array([imp_rng.randint(1, 10) / 10.0 for _ in range(n_docs)], dtype=np.float64)
        for tag, repo, qp, dp in EMB_MODELS:
            cands = encode_cands(ds, repo, qp, dp, doc_texts, q_texts, device)
            hit4 = float(np.mean([1.0 if any(d in qrels[q] for d in cands[q][0][:4]) else 0.0 for q in range(len(q_texts))]))
            print(f"\n=== {ds} | {tag} (pure Hit@4={hit4:.3f}) ===", flush=True)
            r_lc = run_additive_arch("langchain_tw", cands, n_docs, imp_vec, w_rec=0.15, w_imp=0.0)
            r_ga = run_additive_arch("generative_agents", cands, n_docs, imp_vec, w_rec=0.15, w_imp=0.15)
            r_fq = run_freq_counterexample(cands, n_docs, w_freq=0.10)
            for r in (r_lc, r_ga, r_fq):
                r["dataset"] = ds
                r["embedding"] = tag
                r["pure_hit4"] = round(hit4, 3)
                all_res.append(r)
                print(" ", r, flush=True)
    (OUT_DIR / "arch_emb_results.json").write_text(json.dumps(all_res, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {OUT_DIR / 'arch_emb_results.json'}", flush=True)


if __name__ == "__main__":
    main()
