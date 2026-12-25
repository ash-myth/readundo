"""Builds the Phase 11 private Kaggle dual-T4 multi-family 7B LLM evaluation bundle.

Four strictly labeled cohorts (public benchmarks only; zero secrets):
  1. `capped_quality_preserving`: ALL displaced frozen unseen queries from Phase 10's
     quality-preserving capped isolated LoCoMo witnesses (`conv8 h=1`, `conv2 h=7`,
     `conv1 h=1`, `conv3 h=1`, `conv9 h=1`, `conv9 h=7`), preserving gold answers.
  2. `phase9_gold_13`: ALL 13 previously missed gold Hit@k transitions from Phase 9
     (2 LoCoMo gains, 9 NFCorpus 4 gains / 5 losses, 2 LongMemEval 1 gain / 1 loss).
  3. `unfiltered_random_capped`: 32 randomly sampled unfiltered frozen unseen queries
     under `w=0.10, C=0.04 (h=1)` across SciFact (8), NFCorpus (8), and isolated LoCoMo (16).
  4. `identical_context_control`: 12 identical-context pairs to check zero spurious diffs.

Also writes `scratch/kaggle_phase11_dataset/dataset-metadata.json` and
`kaggle/readundo_phase11_llm_eval/` (`run_phase11_llm.py` + `kernel-metadata.json`).
"""

import json
import math
import pathlib
import random

import numpy as np
import torch

from cap_quality import evaluate as eval_quality
from eval_conv_benchmarks import load_locomo, load_longmemeval_oracle
from eval_phase9_downstream import (
    encode_full_matrix,
    load_locomo_isolated,
    reconstruct_b_events,
    reconstruct_events,
    replay_pair_trajectory,
)
from eval_phase10_capped import compute_h, pick_capped, replay_capped
from eval_real_embeddings import load_beir
from sentence_transformers import SentenceTransformer

ROOT = pathlib.Path(__file__).resolve().parent.parent
DS_DIR = ROOT / "scratch" / "kaggle_phase11_dataset"
KERN_DIR = ROOT / "kaggle" / "readundo_phase11_llm_eval"


def fmt_ctx(docs, idxs):
    return "\n\n".join(f"[{i+1}] {docs[d][:650]}" for i, d in enumerate(idxs))


def main():
    DS_DIR.mkdir(parents=True, exist_ok=True)
    KERN_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    emb = SentenceTransformer("BAAI/bge-small-en-v1.5", device=device, local_files_only=True)

    # Load BEIR & pooled conv (for Phase 9's exact 13 gold flips)
    beir = {}
    for ds_name in ("scifact", "nfcorpus"):
        _, docs, qs, qrels = load_beir(ds_name)
        beir[ds_name] = {
            "docs": docs, "qs": qs, "ans": [""] * len(qs),
            "gold": [set(qr.keys()) for qr in qrels],
            "scores": encode_full_matrix(emb, docs, qs),
        }
    pooled = {}
    for cname, loader in [("locomo", load_locomo), ("longmemeval", load_longmemeval_oracle)]:
        docs, _, qs, ans, gold = loader()
        pooled[cname] = {
            "docs": docs, "qs": qs, "ans": ans, "gold": gold,
            "scores": encode_full_matrix(emb, docs, qs),
        }
    convs = load_locomo_isolated()
    p10 = json.loads((ROOT / "results" / "phase10_capped_results.json").read_text(encoding="utf-8"))

    # --- Cohort 1: capped_quality_preserving ---
    c1_rows = []
    for pol_entry in p10["exp3_capped_isolated_swaps"]:
        w, cap = pol_entry["w"], pol_entry["cap"]
        if cap == "inf":
            continue
        cap_f = float(cap)
        for cell in pol_entry["cells"]:
            ex = cell.get("example")
            if not ex or ex["changed_sets"] == 0:
                continue
            ds_name = cell["dataset"]
            if not ds_name.startswith("locomo_conv"):
                continue
            c_i = int(ds_name.replace("locomo_conv", ""))
            _, docs, qs, ans, gold = convs[c_i]
            sc = encode_full_matrix(emb, docs, qs)
            n_tr = max(10, int(0.8 * len(qs)))
            tr = random.Random(900 + c_i).sample(range(len(qs)), n_tr)
            seen = set(tr)
            pr = [i for i in range(len(qs)) if i not in seen]
            c_left, _ = replay_capped(sc, tr, 4, w, cap_f, omit_d=ex["d"], swap_t=None)
            c_right, _ = replay_capped(sc, tr, 4, w, cap_f, omit_d=ex["d"], swap_t=ex["t"])
            b_left = np.minimum(w * np.log1p(c_left), cap_f)
            b_right = np.minimum(w * np.log1p(c_right), cap_f)
            eff_cap = float(min(w * math.log1p(len(tr)), cap_f))
            precs = eval_quality(sc[pr], [gold[i] for i in pr], 4, eff_cap, b_left, b_right)
            for pr_r in precs:
                if pr_r["changed"]:
                    qi = pr[pr_r["i"]]
                    # Counterbalance A/B order deterministically by case index
                    flip_ab = (len(c1_rows) % 2 == 1)
                    la, ra = (pr_r["right_ids"], pr_r["left_ids"]) if flip_ab else (pr_r["left_ids"], pr_r["right_ids"])
                    hl, hr = (pr_r["right"], pr_r["left"]) if flip_ab else (pr_r["left"], pr_r["right"])
                    c1_rows.append({
                        "case_id": f"c1_{ds_name}_w{w}_C{cap}_q{qi}",
                        "dataset": ds_name, "policy": f"w={w},C={cap}",
                        "question": qs[qi], "gold_answer": ans[qi],
                        "ctx_a": fmt_ctx(docs, la), "ctx_b": fmt_ctx(docs, ra),
                        "hit_a": hl, "hit_b": hr, "swapped_display": flip_ab,
                        "is_answerable": True,
                    })

    # --- Cohort 2: ALL 13 Phase 9 gold Hit@k transitions ---
    c2_rows = []
    p9_targets = [
        ("B_locomo_m015_interleaved", "locomo", 2, 0.30, 14, 15),
        ("B_nfcorpus_m015_shuffle0", "nfcorpus", 4, 0.10, 6, 10),
        ("A_longmemeval_grouped", "longmemeval", 4, 0.10, 4, 7),
    ]
    for label, ds, k, wf, d, t in p9_targets:
        dobj = beir[ds] if ds in beir else pooled[ds]
        sc, docs, qs, ans, gold = dobj["scores"], dobj["docs"], dobj["qs"], dobj["ans"], dobj["gold"]
        events = reconstruct_b_events(label, sc, k) if label.startswith("B_") else reconstruct_events(label, sc, ds)
        c1, c2, _, _, _, _ = replay_pair_trajectory(sc, events, k, wf, d, t)
        seen = set(events)
        unseen = [i for i in range(sc.shape[0]) if i not in seen]
        for qi in unseen:
            w1 = np.argsort(-(sc[qi] + wf * np.log1p(c1)), kind="stable")[:k].tolist()
            w2 = np.argsort(-(sc[qi] + wf * np.log1p(c2)), kind="stable")[:k].tolist()
            h1 = int(bool(gold[qi] & set(w1)))
            h2 = int(bool(gold[qi] & set(w2)))
            if h1 != h2:
                flip_ab = (len(c2_rows) % 2 == 1)
                la, ra = (w2, w1) if flip_ab else (w1, w2)
                ha, hb = (h2, h1) if flip_ab else (h1, h2)
                c2_rows.append({
                    "case_id": f"c2_{label}_q{qi}",
                    "dataset": ds, "label": label, "policy": f"uncapped_w={wf}_k={k}",
                    "question": qs[qi], "gold_answer": ans[qi],
                    "ctx_a": fmt_ctx(docs, la), "ctx_b": fmt_ctx(docs, ra),
                    "hit_a": ha, "hit_b": hb, "direction": "gain" if h2 > h1 else "loss",
                    "swapped_display": flip_ab, "is_answerable": bool(ans[qi]),
                })
    assert len(c2_rows) == 13, f"Expected 13 gold flips, got {len(c2_rows)}"

    # --- Cohort 3: unfiltered_random_capped (32 queries, w=0.10, C=0.04, h=1) ---
    c3_rows = []
    rng_u = random.Random(2027)
    # 8 SciFact, 8 NFCorpus, 16 isolated LoCoMo (conv0, conv7, conv8)
    for ds_name, n_pick in [("scifact", 8), ("nfcorpus", 8)]:
        sc, docs, qs, gold = beir[ds_name]["scores"], beir[ds_name]["docs"], beir[ds_name]["qs"], beir[ds_name]["gold"]
        tr = random.Random(501).sample(range(len(qs)), int(0.8 * len(qs)))
        seen = set(tr)
        pr = [i for i in range(len(qs)) if i not in seen]
        d_sel = rng_u.choice(range(len(tr) - 2))
        c_clean, _ = replay_capped(sc, tr, 4, 0.10, 0.04, omit_d=-1)
        c_del, _ = replay_capped(sc, tr, 4, 0.10, 0.04, omit_d=d_sel)
        b_cl = np.minimum(0.10 * np.log1p(c_clean), 0.04)
        b_dl = np.minimum(0.10 * np.log1p(c_del), 0.04)
        for qi in rng_u.sample(pr, n_pick):
            w1 = np.argsort(-(sc[qi] + b_cl), kind="stable")[:4].tolist()
            w2 = np.argsort(-(sc[qi] + b_dl), kind="stable")[:4].tolist()
            c3_rows.append({
                "case_id": f"c3_{ds_name}_q{qi}", "dataset": ds_name, "policy": "w=0.10,C=0.04",
                "question": qs[qi], "gold_answer": "",
                "ctx_a": fmt_ctx(docs, w1), "ctx_b": fmt_ctx(docs, w2),
                "hit_a": int(bool(gold[qi] & set(w1))), "hit_b": int(bool(gold[qi] & set(w2))),
                "ctx_differs": (frozenset(w1) != frozenset(w2)), "is_answerable": False,
            })
    for c_i, n_pick in [(0, 5), (7, 5), (8, 6)]:
        _, docs, qs, ans, gold = convs[c_i]
        sc = encode_full_matrix(emb, docs, qs)
        tr = random.Random(900 + c_i).sample(range(len(qs)), int(0.8 * len(qs)))
        seen = set(tr)
        pr = [i for i in range(len(qs)) if i not in seen]
        d_sel = rng_u.choice(range(len(tr) - 2))
        c_clean, _ = replay_capped(sc, tr, 4, 0.10, 0.04, omit_d=-1)
        c_del, _ = replay_capped(sc, tr, 4, 0.10, 0.04, omit_d=d_sel)
        b_cl = np.minimum(0.10 * np.log1p(c_clean), 0.04)
        b_dl = np.minimum(0.10 * np.log1p(c_del), 0.04)
        for qi in rng_u.sample(pr, n_pick):
            w1 = np.argsort(-(sc[qi] + b_cl), kind="stable")[:4].tolist()
            w2 = np.argsort(-(sc[qi] + b_dl), kind="stable")[:4].tolist()
            c3_rows.append({
                "case_id": f"c3_locomo_c{c_i}_q{qi}", "dataset": f"locomo_conv{c_i}", "policy": "w=0.10,C=0.04",
                "question": qs[qi], "gold_answer": ans[qi],
                "ctx_a": fmt_ctx(docs, w1), "ctx_b": fmt_ctx(docs, w2),
                "hit_a": int(bool(gold[qi] & set(w1))), "hit_b": int(bool(gold[qi] & set(w2))),
                "ctx_differs": (frozenset(w1) != frozenset(w2)), "is_answerable": True,
            })

    # --- Cohort 4: identical_context_control (12 pairs) ---
    c4_rows = []
    for idx_k, row in enumerate((c1_rows[:6] + c2_rows[:6])[:12]):
        c4_rows.append({
            "case_id": f"c4_ctrl_{idx_k}", "dataset": row["dataset"], "policy": "identical_control",
            "question": row["question"], "gold_answer": row.get("gold_answer", ""),
            "ctx_a": row["ctx_a"], "ctx_b": row["ctx_a"],
            "hit_a": row["hit_a"], "hit_b": row["hit_a"],
            "is_answerable": row.get("is_answerable", False),
        })

    payload = {
        "capped_quality_preserving": c1_rows,
        "phase9_gold_13": c2_rows,
        "unfiltered_random_capped": c3_rows,
        "identical_context_control": c4_rows,
    }
    (DS_DIR / "eval_payload.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (DS_DIR / "dataset-metadata.json").write_text(json.dumps({
        "title": "ReadUndo Phase 11 LLM Eval Bundle",
        "id": "ashmitchatterjee/readundo-phase11-llm-bundle",
        "licenses": [{"name": "CC0-1.0"}],
    }, indent=2) + "\n", encoding="utf-8")

    # Save exact cohort counts locally too
    print(
        f"BUILT Phase 11 bundle: c1={len(c1_rows)}, c2={len(c2_rows)} (gold 13!), "
        f"c3={len(c3_rows)} (ctx_differs={sum(1 for r in c3_rows if r['ctx_differs'])}), c4={len(c4_rows)}",
        flush=True,
    )

    kernel_code = '''import json, re, time, gc, pathlib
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
    r"\\b(insufficient evidence|cannot answer|can't answer|not enough information|"
    r"no information|not mentioned|does not mention|doesn't mention|not provided|"
    r"not stated|cannot determine|unknown|unanswerable|no evidence|unable to answer|"
    r"not specified|notes do not|context does not|passages do not|not clear from)\\b",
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
'''
    (KERN_DIR / "run_phase11_llm.py").write_text(kernel_code, encoding="utf-8")
    (KERN_DIR / "kernel-metadata.json").write_text(json.dumps({
        "id": "ashmitchatterjee/readundo-phase11-llm-eval",
        "title": "ReadUndo Phase 11 Multi-Family LLM Eval",
        "code_file": "run_phase11_llm.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": ["ashmitchatterjee/readundo-phase11-llm-bundle"],
        "competition_sources": [],
        "kernel_sources": [],
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
