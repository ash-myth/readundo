"""Local GPU LLM check on displaced API-documentation queries from ReadUndoStore.

Uses cached Qwen/Qwen2.5-1.5B-Instruct (fp16, greedy, explicit <|im_end|> stop token)
on RTX 3050 with:
  - Counterbalanced A/B presentation order
  - Identical-context control check (must show 0 diffs)
  - Honest reporting: exact answer diffs + target API name mentioned (yes/no)
    + abstention flips (no automated overclaiming; raw outputs saved for inspection).
"""
from __future__ import annotations

import json
import pathlib
import sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE / "results"
MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"


def format_context(top4: list) -> str:
    lines = []
    for r, item in enumerate(top4, 1):
        name = item["api"].split("#")[-1]
        mod = item["api"].split("#")[0].replace("/", ".").replace(".py", "")
        lines.append(f"[{r}] {name} ({mod}): {item['doc'][:280]}")
    return "\n".join(lines)


def build_prompt(tok, query: str, top4: list) -> str:
    ctx = format_context(top4)
    msgs = [
        {
            "role": "system",
            "content": (
                "You are a concise Python API documentation assistant. "
                "Using ONLY the retrieved API entries below, name the single best matching "
                "function or class and explain briefly why in one sentence. "
                "If none matches the request, say exactly: Insufficient evidence."
            ),
        },
        {
            "role": "user",
            "content": f"Retrieved API entries:\n{ctx}\n\nRequest: {query}\nBest API:",
        },
    ]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def generate_one(model, tok, prompt: str, eos_ids: list) -> str:
    inputs = tok(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=64,
            do_sample=False,
            eos_token_id=eos_ids,
            pad_token_id=tok.eos_token_id,
        )
    gen = out[0][inputs["input_ids"].shape[1] :]
    return tok.decode(gen, skip_special_tokens=True).strip()


def is_abstention(text: str) -> bool:
    t = text.strip().lower()
    return t.startswith("insufficient evidence") or "insufficient evidence" in t[:40]


def main() -> None:
    ex_path = OUT / "displaced_api_examples.json"
    examples = json.loads(ex_path.read_text(encoding="utf-8"))
    if not examples:
        print("No displaced API examples found.")
        return

    # Prioritize hit-flip examples first, cap at 12 displaced + 6 identical controls.
    hit_flips = [e for e in examples if e["exact_hit"] != e["oracle_hit"]]
    non_flips = [e for e in examples if e["exact_hit"] == e["oracle_hit"]]
    selected = (hit_flips + non_flips)[:12]
    controls = selected[:6]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    print(f"Loading {MODEL_ID} on {device} ({dtype})...", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, torch_dtype=dtype, local_files_only=True
    ).to(device)
    model.eval()
    eos_ids = [tok.eos_token_id]
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0 and im_end not in eos_ids:
        eos_ids.append(im_end)

    ctrl_diffs = 0
    ctrl_rows = []
    for ci, ex in enumerate(controls):
        p = build_prompt(tok, ex["query"], ex["exact_top4"])
        a1 = generate_one(model, tok, p, eos_ids)
        a2 = generate_one(model, tok, p, eos_ids)
        diff = a1 != a2
        if diff:
            ctrl_diffs += 1
        ctrl_rows.append({"qid": ex["qid"], "diff": diff})

    eval_rows = []
    n_diff = 0
    n_abs_flip = 0
    n_target_mention_flip = 0
    for idx, ex in enumerate(selected):
        target_name = ex["target_api"].split("#")[-1]
        if idx % 2 == 0:
            ans_ex = generate_one(model, tok, build_prompt(tok, ex["query"], ex["exact_top4"]), eos_ids)
            ans_or = generate_one(model, tok, build_prompt(tok, ex["query"], ex["oracle_top4"]), eos_ids)
            order = "exact_first"
        else:
            ans_or = generate_one(model, tok, build_prompt(tok, ex["query"], ex["oracle_top4"]), eos_ids)
            ans_ex = generate_one(model, tok, build_prompt(tok, ex["query"], ex["exact_top4"]), eos_ids)
            order = "oracle_first"

        diff = ans_ex != ans_or
        abs_ex = is_abstention(ans_ex)
        abs_or = is_abstention(ans_or)
        abs_flip = abs_ex != abs_or
        ment_ex = target_name.lower() in ans_ex.lower()
        ment_or = target_name.lower() in ans_or.lower()
        ment_flip = ment_ex != ment_or

        if diff:
            n_diff += 1
        if abs_flip:
            n_abs_flip += 1
        if ment_flip:
            n_target_mention_flip += 1

        eval_rows.append(
            {
                "qid": ex["qid"],
                "policy": ex["policy"],
                "T": ex["T"],
                "style": ex["style"],
                "del_kind": ex["del_kind"],
                "query": ex["query"],
                "target_api": ex["target_api"],
                "exact_hit": ex["exact_hit"],
                "oracle_hit": ex["oracle_hit"],
                "order": order,
                "ans_exact": ans_ex,
                "ans_oracle": ans_or,
                "diff": diff,
                "abs_flip": abs_flip,
                "target_mention_exact": ment_ex,
                "target_mention_oracle": ment_or,
                "target_mention_flip": ment_flip,
                "exact_top4_names": [x["api"] for x in ex["exact_top4"]],
                "oracle_top4_names": [x["api"] for x in ex["oracle_top4"]],
            }
        )
        print(f"  [{idx+1}/{len(selected)}] {target_name} hit {int(ex['oracle_hit'])}->{int(ex['exact_hit'])} diff={diff} ment={int(ment_or)}->{int(ment_ex)}", flush=True)

    summary = {
        "model": MODEL_ID,
        "device": device,
        "n_selected": len(selected),
        "n_hit_flips_in_selected": sum(1 for e in selected if e["exact_hit"] != e["oracle_hit"]),
        "n_controls": len(controls),
        "control_diffs": ctrl_diffs,
        "answer_diffs": n_diff,
        "abstention_flips": n_abs_flip,
        "target_mention_flips": n_target_mention_flip,
        "rows": eval_rows,
        "controls": ctrl_rows,
    }
    (OUT / "exp5_api_llm.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"EXP 5 COMPLETE: ctrl={ctrl_diffs}/{len(controls)} diffs={n_diff}/{len(selected)} abs_flips={n_abs_flip} target_mention_flips={n_target_mention_flip}", flush=True)


if __name__ == "__main__":
    main()
