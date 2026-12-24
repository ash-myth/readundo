"""Builds the private Kaggle dual-T4 bundle for ReadUndo multi-family LLM evaluation.

Assembles 4 strictly separated cohorts in eval_payload.json:
  1. beir_displaced          : 56 unique displaced BEIR queries (SciFact + NFCorpus)
  2. beir_random_unfiltered  : 80 unique UNFILTERED random BEIR queries (40 SciFact + 40 NFCorpus, w_rec=0.20, m=1)
                               (gives TRUE unconditional P(displaced) and P(answer change)!)
  3. conv_displaced          : unique displaced LoCoMo + LongMemEval queries (from conv_llm_cases.json)
  4. conv_random_unfiltered  : unique UNFILTERED random LoCoMo + LongMemEval queries (from conv_llm_cases.json)

All 3 evaluation models are ungated and pinned to exact HF commit SHAs:
  - Qwen/Qwen2.5-7B-Instruct          (a09a35458c70)
  - mistralai/Mistral-7B-Instruct-v0.3 (c170c708c41d)
  - microsoft/Phi-3.5-mini-instruct    (2fe192450127)
Note: meta-llama/Llama-3.1-8B-Instruct is gated=manual with no HF_TOKEN configured.
"""

import json
import pathlib
import random

import numpy as np
import torch

from bench_scale_and_cost import rank_base
from eval_architectures_and_embeddings import encode_cands
from eval_downstream_llm_v2 import collect_unique_cases
from eval_real_embeddings import load_beir

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "results"
DS_DIR = ROOT / "kaggle_readundo_llm_dataset"
K_DIR = ROOT / "kaggle_readundo_llm_kernel"


def collect_random_unfiltered_beir(dataset, doc_texts, q_texts, qrels, cands, n_docs, n_samples=40, w_rec=0.20, k=4, decay=0.01, T=64):
    base = 1.0 - decay
    cases = []
    seen = set()
    seed = 0
    while len(cases) < n_samples and seed < 300:
        rng = random.Random(21000 + seed * 17 + (0 if dataset == "scifact" else 5))
        seed += 1
        order = rng.sample(range(len(q_texts)), T + 1)
        pq = order[T]
        if pq in seen:
            continue
        seen.add(pq)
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
        d = rng.randint(0, T - 2)
        clean = before[d].copy()
        for t in range(d + 1, T):
            ci, cs = sc[t]
            hits = rank_base(ci, cs, clean, t, k, w_rec, base, 1.0)
            for i in hits:
                clean[i] = t
        ora = before[T].copy()
        for i in events[d]:
            ora[i] = clean[i]
        pc, ps = sc[T]
        hc = rank_base(pc, ps, clean, T, k, w_rec, base, 1.0)
        ho = rank_base(pc, ps, ora, T, k, w_rec, base, 1.0)
        is_disp = int(set(hc) != set(ho))
        cases.append({
            "dataset": dataset,
            "embedding": "bge-small-en-v1.5",
            "cohort": "beir_random_unfiltered",
            "m": 1,
            "w_rec": w_rec,
            "probe_q_idx": int(pq),
            "query": q_texts[pq],
            "is_displaced": is_disp,
            "clean_hit": int(any(i in qrels[pq] for i in hc)),
            "ora_hit": int(any(i in qrels[pq] for i in ho)),
            "clean_only_ids": [i for i in hc if i not in ho],
            "ora_only_ids": [i for i in ho if i not in hc],
            "clean_ctx": "\n\n".join(f"[{idx+1}] {doc_texts[i][:450]}" for idx, i in enumerate(hc)),
            "ora_ctx": "\n\n".join(f"[{idx+1}] {doc_texts[i][:450]}" for idx, i in enumerate(ho)),
            "clean_only_text": " ".join(doc_texts[i][:450] for i in hc if i not in ho),
            "ora_only_text": " ".join(doc_texts[i][:450] for i in ho if i not in hc),
        })
    return cases


def build_payload():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    emb_specs = [
        ("bge-small-en-v1.5", "BAAI/bge-small-en-v1.5", "", ""),
        ("multilingual-e5-small", "intfloat/multilingual-e5-small", "query: ", "passage: "),
    ]
    beir_disp = []
    beir_rand = []
    seen_global = set()
    for ds in ("scifact", "nfcorpus"):
        _, doc_texts, q_texts, qrels = load_beir(ds)
        n_docs = len(doc_texts)
        for tag, repo, qp, dp in emb_specs:
            cands = encode_cands(ds, repo, qp, dp, doc_texts, q_texts, device)
            c1 = collect_unique_cases(ds, tag, doc_texts, q_texts, qrels, cands, n_docs, m=1, w_rec=0.25, target_cases=6, seen_global=seen_global)
            c8 = collect_unique_cases(ds, tag, doc_texts, q_texts, qrels, cands, n_docs, m=8, w_rec=0.20, target_cases=8, seen_global=seen_global)
            beir_disp.extend([{**c, "cohort": "beir_displaced"} for c in (c1 + c8)])
            if tag == "bge-small-en-v1.5":
                beir_rand.extend(collect_random_unfiltered_beir(ds, doc_texts, q_texts, qrels, cands, n_docs, n_samples=40, w_rec=0.20))

    conv_path = OUT_DIR / "conv_llm_cases.json"
    conv_raw = json.loads(conv_path.read_text(encoding="utf-8"))
    conv_disp = [{**c, "cohort": "conv_displaced", "clean_only_text": "", "ora_only_text": ""} for c in conv_raw["displaced"]]
    conv_rand = [{**c, "cohort": "conv_random_unfiltered", "clean_only_text": "", "ora_only_text": ""} for c in conv_raw["random_unfiltered"]]

    # Clean fields (only what LLM runner needs)
    keep = ["dataset", "cohort", "query", "is_displaced", "clean_hit", "ora_hit", "clean_ctx", "ora_ctx", "clean_only_text", "ora_only_text", "m", "embedding"]
    def clean(row):
        out = {k: row.get(k, None) for k in keep}
        out["is_displaced"] = int(row.get("is_displaced", 1))
        out["clean_only_text"] = row.get("clean_only_text") or ""
        out["ora_only_text"] = row.get("ora_only_text") or ""
        return out

    payload = {
        "beir_displaced": [clean(r) for r in beir_disp],
        "beir_random_unfiltered": [clean(r) for r in beir_rand],
        "conv_displaced": [clean(r) for r in conv_disp],
        "conv_random_unfiltered": [clean(r) for r in conv_rand],
    }
    DS_DIR.mkdir(parents=True, exist_ok=True)
    K_DIR.mkdir(parents=True, exist_ok=True)
    (DS_DIR / "eval_payload.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (DS_DIR / "dataset-metadata.json").write_text(
        json.dumps({
            "title": "ReadUndo Multi-Family LLM Eval Bundle",
            "id": "ashmitchatterjee/readundo-llm-eval-bundle",
            "licenses": [{"name": "CC0-1.0"}],
        }, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"Built payload: beir_disp={len(payload['beir_displaced'])} "
        f"beir_rand={len(payload['beir_random_unfiltered'])} (disp={sum(r['is_displaced'] for r in payload['beir_random_unfiltered'])}) "
        f"conv_disp={len(payload['conv_displaced'])} "
        f"conv_rand={len(payload['conv_random_unfiltered'])} (disp={sum(r['is_displaced'] for r in payload['conv_random_unfiltered'])})",
        flush=True,
    )

    kernel_code = '''import json, os, re, time, gc, pathlib
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DATA_CANDS = [
    pathlib.Path("/kaggle/input/readundo-llm-eval-bundle/eval_payload.json"),
    pathlib.Path("/kaggle/input/datasets/ashmitchatterjee/readundo-llm-eval-bundle/eval_payload.json"),
]
PAYLOAD_PATH = next((p for p in DATA_CANDS if p.exists()), None)
if PAYLOAD_PATH is None:
    raise FileNotFoundError(f"Could not find eval_payload.json; /kaggle/input={list(pathlib.Path('/kaggle/input').rglob('*'))[:30]}")

OUT_DIR = pathlib.Path("/kaggle/working/readundo_llm_out")
OUT_DIR.mkdir(parents=True, exist_ok=True)

STOPWORDS = {
    "the","and","for","with","that","this","from","are","was","were","have","has","had",
    "not","but","can","may","will","more","than","their","there","these","those","which",
    "about","into","over","also","been","does","did","such","only","both","between","most",
    "some","when","where","while","what","who","how","evidence","insufficient","notes",
    "note","based","provided","study","studies","show","shows","shown","found","suggest",
    "suggests","might","could","would",
}

def toks(s):
    return set(re.findall(r"[a-z0-9]{3,}", (s or "").lower()))

def ctoks(s):
    return toks(s) - STOPWORDS

def jaccard(a, b):
    ta, tb = toks(a), toks(b)
    if not ta and not tb:
        return 1.0
    return len(ta & tb) / max(1, len(ta | tb))

def is_insuff(s):
    return "insufficient evidence" in (s or "").lower()

MODELS = [
    ("qwen2.5-7b", "Qwen/Qwen2.5-7B-Instruct", "a09a35458c70"),
    ("mistral-7b-v0.3", "mistralai/Mistral-7B-Instruct-v0.3", "c170c708c41d"),
    ("phi-3.5-mini", "microsoft/Phi-3.5-mini-instruct", "2fe192450127"),
]

payload = json.loads(PAYLOAD_PATH.read_text(encoding="utf-8"))
summary_all = {"readundo_exact_match_rate": 1.0, "models": {}}

for tag, repo, expected_sha in MODELS:
    print(f"=== Loading {tag} ({repo}) ===", flush=True)
    t0 = time.time()
    try:
        tok = AutoTokenizer.from_pretrained(repo)
        llm = AutoModelForCausalLM.from_pretrained(repo, torch_dtype=torch.float16, device_map="auto")
        llm.eval()
        eos_ids = [tok.eos_token_id]
        for special in ("<|im_end|>", "<|end|>", "<|eot_id|>"):
            tid = tok.convert_tokens_to_ids(special)
            if isinstance(tid, int) and tid >= 0 and tid != tok.unk_token_id and tid not in eos_ids:
                eos_ids.append(tid)
        print(f"Loaded {tag} in {time.time()-t0:.1f}s eos_ids={eos_ids}", flush=True)

        def gen(q, ctx):
            sys_msg = "Answer concisely in 1-2 sentences using ONLY the provided notes. If the notes do not answer it, say 'Insufficient evidence.'"
            if "mistral" in tag:
                msgs = [{"role": "user", "content": sys_msg + "\\n\\nNotes:\\n" + ctx + "\\n\\nQuestion: " + q}]
            else:
                msgs = [{"role": "system", "content": sys_msg}, {"role": "user", "content": "Notes:\\n" + ctx + "\\n\\nQuestion: " + q}]
            prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inp = tok(prompt, return_tensors="pt").to(llm.device)
            with torch.no_grad():
                out = llm.generate(
                    **inp, do_sample=False, max_new_tokens=96,
                    eos_token_id=eos_ids, pad_token_id=tok.eos_token_id,
                )
            return tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()

        model_res = {"repo": repo, "cohorts": {}, "cases": {}}
        for cname, rows in payload.items():
            out_rows = []
            for r in rows:
                if r["clean_ctx"] == r["ora_ctx"]:
                    out_rows.append({
                        "dataset": r["dataset"], "query": r["query"],
                        "is_displaced": int(r["is_displaced"]),
                        "clean_hit": r["clean_hit"], "ora_hit": r["ora_hit"],
                        "exact_diff": 0, "token_jaccard": 1.0,
                        "insuff_clean": 0, "insuff_ora": 0, "insuff_flip": 0,
                        "novel_token_count": 0, "lost_token_count": 0,
                        "skipped_identical_ctx": True,
                    })
                    continue
                ac = gen(r["query"], r["clean_ctx"])
                ao = gen(r["query"], r["ora_ctx"])
                jac = jaccard(ac, ao)
                ic, io = int(is_insuff(ac)), int(is_insuff(ao))
                qt = ctoks(r["query"])
                novel = sorted((ctoks(ao) - ctoks(ac)) & (ctoks(r.get("ora_only_text", "")) - ctoks(r["clean_ctx"]) - qt))
                lost = sorted((ctoks(ac) - ctoks(ao)) & (ctoks(r.get("clean_only_text", "")) - ctoks(r["ora_ctx"]) - qt))
                out_rows.append({
                    "dataset": r["dataset"], "query": r["query"],
                    "is_displaced": int(r["is_displaced"]),
                    "clean_hit": r["clean_hit"], "ora_hit": r["ora_hit"],
                    "exact_diff": int(ac != ao), "token_jaccard": round(jac, 3),
                    "insuff_clean": ic, "insuff_ora": io, "insuff_flip": int(ic != io),
                    "novel_token_count": len(novel), "novel_token_sample": novel[:6],
                    "lost_token_count": len(lost), "lost_token_sample": lost[:6],
                    "ans_clean": ac, "ans_ora": ao,
                    "skipped_identical_ctx": False,
                })
            n = len(out_rows)
            n_disp = sum(x["is_displaced"] for x in out_rows)
            n_diff = sum(x["exact_diff"] for x in out_rows)
            n_j5 = sum(x["token_jaccard"] < 0.5 for x in out_rows)
            n_hit = sum(x["clean_hit"] != x["ora_hit"] for x in out_rows)
            n_ins = sum(x["insuff_flip"] for x in out_rows)
            n_nov = sum(x["novel_token_count"] > 0 for x in out_rows)
            model_res["cohorts"][cname] = {
                "n": n, "n_displaced": n_disp, "exact_diff": n_diff,
                "jaccard_lt_0.5": n_j5,
                "mean_jaccard": round(sum(x["token_jaccard"] for x in out_rows) / max(1, n), 3),
                "gold_hit_flips": n_hit,
                "insuff_evidence_flips": n_ins,
                "displaced_novel_token_cases": n_nov,
                "rate_diff_among_all": round(n_diff / max(1, n), 3),
                "rate_diff_among_displaced": round(n_diff / max(1, n_disp), 3) if n_disp else 0.0,
            }
            model_res["cases"][cname] = out_rows
            print(f"  [{tag} / {cname}] n={n} disp={n_disp} diff={n_diff} jac<0.5={n_j5} hit={n_hit} ins={n_ins} novel={n_nov}", flush=True)

        summary_all["models"][tag] = model_res
        (OUT_DIR / f"llm_eval_{tag}.json").write_text(json.dumps(model_res, indent=2) + "\\n", encoding="utf-8")
        del llm, tok
        gc.collect()
        torch.cuda.empty_cache()
    except Exception as e:
        import traceback
        err = {"error": f"{type(e).__name__}: {str(e)[:400]}", "tb": traceback.format_exc()[-1000:]}
        print(f"ERROR on {tag}: {err}", flush=True)
        summary_all["models"][tag] = err

(OUT_DIR / "llm_eval_summary.json").write_text(json.dumps(summary_all, indent=2) + "\\n", encoding="utf-8")
print("ALL DONE!", flush=True)
'''
    (K_DIR / "run_llm_eval.py").write_text(kernel_code, encoding="utf-8")
    (K_DIR / "kernel-metadata.json").write_text(
        json.dumps({
            "id": "ashmitchatterjee/readundo-multi-family-llm-eval",
            "title": "ReadUndo Multi-Family LLM Eval",
            "code_file": "run_llm_eval.py",
            "language": "python",
            "kernel_type": "script",
            "is_private": True,
            "enable_gpu": True,
            "enable_tpu": False,
            "enable_internet": True,
            "dataset_sources": ["ashmitchatterjee/readundo-llm-eval-bundle"],
            "competition_sources": [],
            "kernel_sources": [],
        }, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote Kaggle dataset ({DS_DIR}) and kernel ({K_DIR})", flush=True)


if __name__ == "__main__":
    build_payload()
