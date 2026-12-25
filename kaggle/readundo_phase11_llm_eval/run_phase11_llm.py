import json, re, time, gc, pathlib
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DATA_CANDS = [
    pathlib.Path("/kaggle/input/readundo-phase11-llm-bundle/eval_payload.json"),
    pathlib.Path("/kaggle/input/datasets/ashmitchatterjee/readundo-phase11-llm-bundle/eval_payload.json"),
]
PAYLOAD_PATH = next((p for p in DATA_CANDS if p.exists()), None)
if PAYLOAD_PATH is None:
    raise FileNotFoundError(f"eval_payload.json not found; /kaggle/input={list(pathlib.Path('/kaggle/input').rglob('*'))[:30]}")

OUT_DIR = pathlib.Path("/kaggle/working/phase11_llm_out")
OUT_DIR.mkdir(parents=True, exist_ok=True)

ABSTAIN_RE = re.compile(
    r"\b(insufficient evidence|cannot answer|can't answer|not enough information|"
    r"no information|not mentioned|does not mention|doesn't mention|not provided|"
    r"not stated|cannot determine|unknown|unanswerable|no evidence|unable to answer|"
    r"not specified|notes do not|context does not|passages do not|not clear from)\b",
    re.IGNORECASE,
)

def norm(s):
    return re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()

def is_abstain(s):
    return bool(ABSTAIN_RE.search(s or ""))

def f1_tokens(pred, gold):
    pt = norm(pred).split()
    gt = norm(gold).split()
    if not gt:
        return None
    if not pt:
        return 0.0
    from collections import Counter
    common = sum((Counter(pt) & Counter(gt)).values())
    if common == 0:
        return 0.0
    p = common / len(pt)
    r = common / len(gt)
    return 2 * p * r / (p + r)

def contains_gold(pred, gold):
    gn = norm(gold)
    return bool(gn) and (gn in norm(pred))

MODELS = [
    ("qwen2.5-7b", "Qwen/Qwen2.5-7B-Instruct", "a09a35458c70"),
    ("mistral-7b-v0.3", "mistralai/Mistral-7B-Instruct-v0.3", "c170c708c41d"),
    ("phi-3.5-mini", "microsoft/Phi-3.5-mini-instruct", "2fe192450127"),
]

payload = json.loads(PAYLOAD_PATH.read_text(encoding="utf-8"))
summary = {"models": {}}

for tag, repo, _ in MODELS:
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

        mres = {"repo": repo, "cohorts": {}, "cases": {}}
        for cname, rows in payload.items():
            ans_diffs = abstain_flips = corr_flips = 0
            f1_a_list, f1_b_list = [], []
            out_rows = []
            for r in rows:
                aa = gen(r["question"], r["ctx_a"])
                ab = gen(r["question"], r["ctx_b"])
                diff = norm(aa) != norm(ab)
                abs_a, abs_b = is_abstain(aa), is_abstain(ab)
                ab_flip = (abs_a != abs_b)
                ga = r.get("gold_answer", "")
                ca = contains_gold(aa, ga) if ga else None
                cb = contains_gold(ab, ga) if ga else None
                fa = f1_tokens(aa, ga) if ga else None
                fb = f1_tokens(ab, ga) if ga else None
                if fa is not None:
                    f1_a_list.append(fa); f1_b_list.append(fb)
                cf = (ca != cb) if ga else False
                ans_diffs += int(diff)
                abstain_flips += int(ab_flip)
                corr_flips += int(cf)
                out_rows.append({
                    "case_id": r["case_id"], "dataset": r["dataset"], "policy": r["policy"],
                    "hit_a": r["hit_a"], "hit_b": r["hit_b"],
                    "ans_diff": diff, "abstain_a": abs_a, "abstain_b": abs_b, "abstain_flip": ab_flip,
                    "gold_match_a": ca, "gold_match_b": cb, "f1_a": fa, "f1_b": fb,
                    "ans_a": aa, "ans_b": ab,
                })
            mres["cohorts"][cname] = {
                "n": len(rows),
                "ans_diffs": ans_diffs,
                "abstain_flips": abstain_flips,
                "gold_match_flips": corr_flips,
                "mean_f1_a": round(sum(f1_a_list)/len(f1_a_list), 4) if f1_a_list else None,
                "mean_f1_b": round(sum(f1_b_list)/len(f1_b_list), 4) if f1_b_list else None,
            }
            mres["cases"][cname] = out_rows
            print(f"[{tag}] {cname}: n={len(rows)} diffs={ans_diffs} abstain_flips={abstain_flips} gold_flips={corr_flips}", flush=True)

        summary["models"][tag] = mres
        (OUT_DIR / f"results_{tag}.json").write_text(json.dumps(mres, indent=2), encoding="utf-8")
        del llm, tok
        gc.collect()
        torch.cuda.empty_cache()
    except Exception as e:
        print(f"ERROR on {tag}: {type(e).__name__}: {e}", flush=True)
        summary["models"][tag] = {"error": f"{type(e).__name__}: {e}"}

(OUT_DIR / "phase11_llm_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print("ALL DONE!", flush=True)
