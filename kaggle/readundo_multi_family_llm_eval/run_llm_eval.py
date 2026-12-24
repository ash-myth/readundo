import json, os, re, time, gc, pathlib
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
                msgs = [{"role": "user", "content": sys_msg + "\n\nNotes:\n" + ctx + "\n\nQuestion: " + q}]
            else:
                msgs = [{"role": "system", "content": sys_msg}, {"role": "user", "content": "Notes:\n" + ctx + "\n\nQuestion: " + q}]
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
        (OUT_DIR / f"llm_eval_{tag}.json").write_text(json.dumps(model_res, indent=2) + "\n", encoding="utf-8")
        del llm, tok
        gc.collect()
        torch.cuda.empty_cache()
    except Exception as e:
        import traceback
        err = {"error": f"{type(e).__name__}: {str(e)[:400]}", "tb": traceback.format_exc()[-1000:]}
        print(f"ERROR on {tag}: {err}", flush=True)
        summary_all["models"][tag] = err

(OUT_DIR / "llm_eval_summary.json").write_text(json.dumps(summary_all, indent=2) + "\n", encoding="utf-8")
print("ALL DONE!", flush=True)
