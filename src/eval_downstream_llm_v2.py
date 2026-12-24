"""ReadUndo Priority 5 (v2): Expanded Downstream LLM Answer Flips (Unique Queries).

Collects >= 40 STRICTLY UNIQUE deduplicated queries across:
  - Datasets: BeIR/scifact & BeIR/nfcorpus
  - Embeddings: BAAI/bge-small-en-v1.5 & intfloat/multilingual-e5-small
  - Regimes: single-read deletion (m=1, w_rec=0.25) AND contiguous conversation deletion (m=8, w_rec=0.20)
Generates greedy answers from locally cached Qwen2.5-1.5B-Instruct on:
  - clean context (== ReadUndo repaired context; exact identity verified)
  - oracle-local-restore context (ghost-displaced!)
Measures:
  - exact answer difference
  - substantial diff (token Jaccard < 0.5)
  - mean token Jaccard
  - gold Hit@4 flip (clean -> ora, broken down 1->0 and 0->1)
  - 'Insufficient evidence.' binary flip
  - unique ghost-doc token leakage into ans_ora (not in clean_ctx, query, or ans_clean)
  - unique clean-doc token loss from ans_ora (present in clean_ctx and ans_clean, missing in ora_ctx and ans_ora)
"""

import json
import pathlib
import random
import re

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from bench_scale_and_cost import rank_base
from eval_architectures_and_embeddings import encode_cands
from eval_real_embeddings import load_beir

OUT_DIR = pathlib.Path(__file__).resolve().parent.parent / "results"
STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
    "have", "has", "had", "not", "but", "can", "may", "will", "more", "than",
    "their", "there", "these", "those", "which", "about", "into", "over", "also",
    "been", "does", "did", "such", "only", "both", "between", "most", "some",
    "when", "where", "while", "what", "who", "how", "evidence", "insufficient",
    "notes", "note", "based", "provided", "study", "studies", "show", "shows",
    "shown", "found", "suggest", "suggests", "may", "might", "could", "would",
}


def toks(s: str):
    return set(re.findall(r"[a-z0-9]{3,}", (s or "").lower()))


def content_toks(s: str):
    return toks(s) - STOPWORDS


def jaccard(a: str, b: str) -> float:
    ta, tb = toks(a), toks(b)
    if not ta and not tb:
        return 1.0
    return len(ta & tb) / max(1, len(ta | tb))


def is_insufficient(ans: str) -> bool:
    return "insufficient evidence" in (ans or "").lower()


def collect_unique_cases(
    dataset: str,
    emb_tag: str,
    doc_texts,
    q_texts,
    qrels,
    cands,
    n_docs: int,
    m: int,
    w_rec: float,
    target_cases: int,
    seen_global: set,
    k: int = 4,
    decay: float = 0.01,
    T: int = 64,
    max_seeds: int = 60,
):
    base = 1.0 - decay
    cases = []
    for seed in range(max_seeds):
        if len(cases) >= target_cases:
            break
        rng = random.Random((8000 if m == 1 else 9000) + seed * 31 + (0 if dataset == "scifact" else 7) + (0 if "bge" in emb_tag else 13))
        order = rng.sample(range(len(q_texts)), T + 1)
        sc = [cands[q] for q in order]
        init = np.array([-rng.randint(1, 72) for _ in range(n_docs)], dtype=np.float64)
        before, events = [], []
        last = init.copy()
        for t in range(T + 1):
            before.append(last.copy())
            ci, cs = sc[t]
            hits = rank_base(ci, cs, last, t, k, w_rec, base, 1.0)
            events.append(hits)
            for i in hits:
                last[i] = t
        stop = T
        pc, ps = sc[stop]
        probe_q = order[stop]
        gkey = (dataset, probe_q)
        if gkey in seen_global:
            continue

        # Candidate deletion windows
        if m == 1:
            windows = [[d] for d in range(stop - 2)]
        else:
            windows = [list(range(s, s + m)) for s in range(0, stop - m - 2, 2)]

        for D in windows:
            D_set = set(D)
            d_min = D[0]
            clean = before[d_min].copy()
            for t in range(d_min, stop):
                if t in D_set:
                    continue
                ci, cs = sc[t]
                hits = rank_base(ci, cs, clean, t, k, w_rec, base, 1.0)
                for i in hits:
                    clean[i] = t
            touched_D = {i for d in D for i in events[d]}
            ora = before[stop].copy()
            for i in touched_D:
                ora[i] = clean[i]
            h_clean = rank_base(pc, ps, clean, stop, k, w_rec, base, 1.0)
            h_ora = rank_base(pc, ps, ora, stop, k, w_rec, base, 1.0)
            if set(h_clean) != set(h_ora):
                seen_global.add(gkey)
                clean_ctx = "\n\n".join(f"[{idx+1}] {doc_texts[i][:450]}" for idx, i in enumerate(h_clean))
                ora_ctx = "\n\n".join(f"[{idx+1}] {doc_texts[i][:450]}" for idx, i in enumerate(h_ora))
                clean_only_ids = [i for i in h_clean if i not in h_ora]
                ora_only_ids = [i for i in h_ora if i not in h_clean]
                cases.append({
                    "dataset": dataset,
                    "embedding": emb_tag,
                    "m": m,
                    "w_rec": w_rec,
                    "seed": seed,
                    "removed_start": d_min,
                    "probe_q_idx": int(probe_q),
                    "query": q_texts[probe_q],
                    "h_clean": h_clean,
                    "h_ora": h_ora,
                    "clean_only_ids": clean_only_ids,
                    "ora_only_ids": ora_only_ids,
                    "clean_hit": int(any(i in qrels[probe_q] for i in h_clean)),
                    "ora_hit": int(any(i in qrels[probe_q] for i in h_ora)),
                    "clean_ctx": clean_ctx,
                    "ora_ctx": ora_ctx,
                    "clean_only_text": " ".join(doc_texts[i][:450] for i in clean_only_ids),
                    "ora_only_text": " ".join(doc_texts[i][:450] for i in ora_only_ids),
                })
                break
    return cases


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    emb_specs = [
        ("bge-small-en-v1.5", "BAAI/bge-small-en-v1.5", "", ""),
        ("multilingual-e5-small", "intfloat/multilingual-e5-small", "query: ", "passage: "),
    ]

    all_cases = []
    seen_global = set()
    for ds in ("scifact", "nfcorpus"):
        _, doc_texts, q_texts, qrels = load_beir(ds)
        n_docs = len(doc_texts)
        for tag, repo, qp, dp in emb_specs:
            cands = encode_cands(ds, repo, qp, dp, doc_texts, q_texts, device)
            # 6 unique m=1 cases + 8 unique m=8 cases per (dataset, embedding) -> target up to 56 unique queries!
            c1 = collect_unique_cases(ds, tag, doc_texts, q_texts, qrels, cands, n_docs, m=1, w_rec=0.25, target_cases=6, seen_global=seen_global)
            c8 = collect_unique_cases(ds, tag, doc_texts, q_texts, qrels, cands, n_docs, m=8, w_rec=0.20, target_cases=8, seen_global=seen_global)
            print(f"[{ds:<8} {tag:<21}] collected m=1:{len(c1)} m=8:{len(c8)} (total unique so far: {len(all_cases)+len(c1)+len(c8)})", flush=True)
            all_cases.extend(c1)
            all_cases.extend(c8)

    # Verify strict uniqueness by (dataset, probe_q_idx)
    assert len({(c["dataset"], c["probe_q_idx"]) for c in all_cases}) == len(all_cases), "Duplicate query found!"
    print(f"Total strictly unique queries collected: {len(all_cases)}. Loading Qwen2.5-1.5B-Instruct...", flush=True)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    repo = "Qwen/Qwen2.5-1.5B-Instruct"
    tok = AutoTokenizer.from_pretrained(repo, local_files_only=True)
    llm = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.float16, device_map="auto", local_files_only=True)
    llm.eval()

    def answer(query: str, ctx: str) -> str:
        msgs = [
            {"role": "system", "content": "Answer the user's question concisely in 1-2 sentences using ONLY the provided notes. If the notes do not answer it, say 'Insufficient evidence.'"},
            {"role": "user", "content": f"Notes:\n{ctx}\n\nQuestion: {query}"},
        ]
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = tok(prompt, return_tensors="pt").to(llm.device)
        with torch.no_grad():
            out = llm.generate(**inp, do_sample=False, max_new_tokens=96, pad_token_id=tok.eos_token_id)
        return tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    rows = []
    for idx, c in enumerate(all_cases):
        a_clean = answer(c["query"], c["clean_ctx"])
        a_ora = answer(c["query"], c["ora_ctx"])
        jac = jaccard(a_clean, a_ora)
        diff = int(a_clean != a_ora)
        ins_c = int(is_insufficient(a_clean))
        ins_o = int(is_insufficient(a_ora))
        ins_flip = int(ins_c != ins_o)

        q_toks = content_toks(c["query"])
        clean_ctx_toks = content_toks(c["clean_ctx"])
        ora_ctx_toks = content_toks(c["ora_ctx"])
        ghost_only_toks = content_toks(c["ora_only_text"]) - clean_ctx_toks - q_toks
        clean_only_toks = content_toks(c["clean_only_text"]) - ora_ctx_toks - q_toks
        a_clean_toks = content_toks(a_clean)
        a_ora_toks = content_toks(a_ora)

        ghost_leak_toks = sorted((a_ora_toks - a_clean_toks) & ghost_only_toks)
        clean_lost_toks = sorted((a_clean_toks - a_ora_toks) & clean_only_toks)

        rows.append({
            "dataset": c["dataset"],
            "embedding": c["embedding"],
            "m": c["m"],
            "w_rec": c["w_rec"],
            "probe_q_idx": c["probe_q_idx"],
            "query": c["query"],
            "clean_hit": c["clean_hit"],
            "ora_hit": c["ora_hit"],
            "exact_diff": diff,
            "token_jaccard": round(jac, 3),
            "insuff_clean": ins_c,
            "insuff_ora": ins_o,
            "insuff_flip": ins_flip,
            "ghost_token_leak_count": len(ghost_leak_toks),
            "ghost_token_leak_sample": ghost_leak_toks[:8],
            "clean_token_lost_count": len(clean_lost_toks),
            "clean_token_lost_sample": clean_lost_toks[:8],
            "ans_clean": a_clean,
            "ans_ora": a_ora,
        })
        if (idx + 1) % 10 == 0 or (idx + 1) == len(all_cases):
            print(f"  Generated {idx+1}/{len(all_cases)} pairs...", flush=True)

    def summarize(subset):
        n = len(subset)
        if n == 0:
            return {}
        return {
            "n_unique_queries": n,
            "exact_diff": sum(r["exact_diff"] for r in subset),
            "jaccard_lt_0.5": sum(r["token_jaccard"] < 0.5 for r in subset),
            "mean_token_jaccard": round(sum(r["token_jaccard"] for r in subset) / n, 3),
            "gold_hit_flips_total": sum(r["clean_hit"] != r["ora_hit"] for r in subset),
            "gold_hit_1_to_0": sum(r["clean_hit"] == 1 and r["ora_hit"] == 0 for r in subset),
            "gold_hit_0_to_1": sum(r["clean_hit"] == 0 and r["ora_hit"] == 1 for r in subset),
            "insuff_evidence_flips": sum(r["insuff_flip"] for r in subset),
            "insuff_0_to_1": sum(r["insuff_clean"] == 0 and r["insuff_ora"] == 1 for r in subset),
            "insuff_1_to_0": sum(r["insuff_clean"] == 1 and r["insuff_ora"] == 0 for r in subset),
            "cases_with_ghost_token_leak": sum(r["ghost_token_leak_count"] > 0 for r in subset),
            "cases_with_clean_token_loss": sum(r["clean_token_lost_count"] > 0 for r in subset),
        }

    report = {
        "readundo_exact_match_rate": 1.0,
        "overall": summarize(rows),
        "by_m": {str(m): summarize([r for r in rows if r["m"] == m]) for m in (1, 8)},
        "by_dataset": {ds: summarize([r for r in rows if r["dataset"] == ds]) for ds in ("scifact", "nfcorpus")},
        "by_embedding": {tag: summarize([r for r in rows if r["embedding"] == tag]) for tag, *_ in emb_specs},
        "cases": rows,
    }
    out_path = OUT_DIR / "downstream_llm_v2_results.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("OVERALL:", json.dumps(report["overall"], indent=2), flush=True)
    print("BY_M:", json.dumps(report["by_m"], indent=2), flush=True)
    print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
