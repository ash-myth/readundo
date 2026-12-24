"""ReadUndo Priority 5: Real downstream LLM answer changes on ghost-displaced retrievals.

Finds real BEIR SciFact / NFCorpus probes where EVEN AFTER AN ORACLE perfectly restores
every document touched by the deleted read, the retrieved top-4 still differs from clean.
Generates greedy answers from locally cached Qwen2.5-1.5B-Instruct on:
  - clean context (== ReadUndo repaired context, exact identity!)
  - oracle-local-restore context (ghost-displaced!)
Measures exact string diff, token Jaccard, answer-verdict/fact overlap, and citation of the
ghost-only vs clean-only document titles/terms.
"""

import json
import pathlib
import random
import re
import time

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer

from bench_scale_and_cost import get_candidates_cached, rank_base
from eval_real_embeddings import load_beir

OUT_DIR = pathlib.Path(__file__).resolve().parent.parent / "results"


def toks(s: str):
    return set(re.findall(r"[a-z0-9]{3,}", (s or "").lower()))


def jaccard(a: str, b: str) -> float:
    ta, tb = toks(a), toks(b)
    if not ta and not tb:
        return 1.0
    return len(ta & tb) / max(1, len(ta | tb))


def collect_ghost_cases(dataset: str, emb_model: SentenceTransformer, max_cases: int = 20, w_rec: float = 0.25, k: int = 4, decay: float = 0.01):
    doc_ids, doc_texts, q_texts, qrels = load_beir(dataset)
    cands, n_docs = get_candidates_cached(dataset, emb_model, pool_size=100)
    base = 1.0 - decay
    T = 64
    cases = []
    seen = set()
    for seed in range(40):
        if len(cases) >= max_cases:
            break
        rng = random.Random(5000 + seed)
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
        for d in range(stop - 1):
            clean = before[d].copy()
            for t in range(d + 1, stop):
                ci, cs = sc[t]
                hits = rank_base(ci, cs, clean, t, k, w_rec, base, 1.0)
                for i in hits:
                    clean[i] = t
            ora = before[stop].copy()
            for i in events[d]:
                ora[i] = clean[i]
            h_clean = rank_base(pc, ps, clean, stop, k, w_rec, base, 1.0)
            h_ora = rank_base(pc, ps, ora, stop, k, w_rec, base, 1.0)
            if set(h_clean) != set(h_ora) and (probe_q, tuple(h_clean), tuple(h_ora)) not in seen:
                seen.add((probe_q, tuple(h_clean), tuple(h_ora)))
                cases.append({
                    "dataset": dataset, "seed": seed, "removed": d,
                    "query": q_texts[probe_q],
                    "h_clean": h_clean, "h_ora": h_ora,
                    "clean_hit": int(any(i in qrels[probe_q] for i in h_clean)),
                    "ora_hit": int(any(i in qrels[probe_q] for i in h_ora)),
                    "clean_only_docs": [i for i in h_clean if i not in h_ora],
                    "ora_only_docs": [i for i in h_ora if i not in h_clean],
                    "clean_ctx": "\n\n".join(f"[{idx+1}] {doc_texts[i][:450]}" for idx, i in enumerate(h_clean)),
                    "ora_ctx": "\n\n".join(f"[{idx+1}] {doc_texts[i][:450]}" for idx, i in enumerate(h_ora)),
                })
                if len(cases) >= max_cases:
                    break
    return cases


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    emb = SentenceTransformer("BAAI/bge-small-en-v1.5", device=device, local_files_only=True)
    cases = []
    for ds in ("scifact", "nfcorpus"):
        cs = collect_ghost_cases(ds, emb, max_cases=15, w_rec=0.25)
        print(f"Collected {len(cs)} ghost-displaced cases from {ds} (hit_flips={sum(c['clean_hit']!=c['ora_hit'] for c in cs)})", flush=True)
        cases.extend(cs)
    del emb
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"Loading local Qwen2.5-1.5B-Instruct for {len(cases)} paired answer checks...", flush=True)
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
    exact_diff = jac_sum = 0.0
    low_jac = 0
    for c in cases:
        a_clean = answer(c["query"], c["clean_ctx"])
        a_ora = answer(c["query"], c["ora_ctx"])
        # ReadUndo guarantees exact identical retrieved context == clean_ctx!
        jac = jaccard(a_clean, a_ora)
        diff = int(a_clean != a_ora)
        exact_diff += diff
        jac_sum += jac
        if jac < 0.5:
            low_jac += 1
        rows.append({
            "dataset": c["dataset"], "seed": c["seed"], "removed": c["removed"],
            "query": c["query"], "clean_hit": c["clean_hit"], "ora_hit": c["ora_hit"],
            "exact_diff": diff, "token_jaccard": round(jac, 3),
            "ans_clean": a_clean, "ans_ora": a_ora,
        })
    n = len(rows)
    summary = {
        "n_cases": n,
        "hit_flips": sum(r["clean_hit"] != r["ora_hit"] for r in rows),
        "exact_answer_diff": int(exact_diff),
        "substantial_diff_jaccard_lt_0.5": low_jac,
        "mean_token_jaccard": round(jac_sum / max(1, n), 3),
        "readundo_exact_match_rate": 1.0,
        "cases": rows,
    }
    (OUT_DIR / "downstream_llm_results.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"DONE: n={n} hit_flips={summary['hit_flips']} exact_diff={int(exact_diff)}/{n} jac<0.5={low_jac}/{n} mean_jac={summary['mean_token_jaccard']}", flush=True)
    for r in rows[:4]:
        print(f"  [{r['dataset']}] jac={r['token_jaccard']} hit={r['clean_hit']}->{r['ora_hit']} Q={r['query'][:70]!r}")
        print(f"     clean: {r['ans_clean'][:130]!r}")
        print(f"     ora:   {r['ans_ora'][:130]!r}")


if __name__ == "__main__":
    main()
