"""Phase 9: Real downstream consequences of exact identical-state adjacent-swap collisions,
strict per-conversation LoCoMo isolation, and local Qwen2.5-1.5B LLM evaluation on
genuinely UNSEEN queries whose retrieved evidence actually differed.

Writes ONLY to `results/phase9_downstream_results.json`.
"""

import json
import pathlib
import random
import re

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from eval_conv_benchmarks import load_locomo, load_longmemeval_oracle, parse_locomo_dt
from eval_real_embeddings import load_beir
from pair_search import search as pair_search
from sentence_transformers import SentenceTransformer
from swap_schedule import audit as swap_audit

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_CONV = ROOT / "data_conv"
OUT_DIR = ROOT / "results"

ABSTAIN_RE = re.compile(
    r"\b(cannot answer|can't answer|not enough information|insufficient information|"
    r"no information|not mentioned|does not mention|doesn't mention|not provided|"
    r"not stated|cannot determine|unknown|unanswerable|no evidence|unable to answer|"
    r"not specified|context does not|passages do not|not clear from)\b",
    re.IGNORECASE,
)


def is_abstain(txt: str) -> bool:
    return bool(ABSTAIN_RE.search(txt or ""))


def encode_full_matrix(model, docs, queries, batch_size=128):
    d_emb = model.encode(docs, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False).astype(np.float64)
    q_emb = model.encode(queries, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False).astype(np.float64)
    return q_emb @ d_emb.T


def select_margin_queries(scores, k, max_margin, max_q):
    scored = []
    for i in range(scores.shape[0]):
        row = scores[i]
        ord_i = np.argsort(-row, kind="stable")[:k + 1]
        margin = float(row[ord_i[k - 1]] - row[ord_i[k]])
        if margin <= max_margin:
            scored.append((margin, i))
    scored.sort()
    return [i for _, i in scored[:max_q]]


def pick_fast(scores, q, bonus, c, k):
    values = scores[q] + bonus[c]
    cut = np.partition(values, -k)[-k]
    above = np.flatnonzero(values > cut)
    ties = np.flatnonzero(values == cut)[:k - len(above)]
    return np.concatenate((above, ties)).tolist()


def reconstruct_events(label, scores, ds_name):
    n_q = scores.shape[0]
    if ds_name in ("scifact", "nfcorpus"):
        Q, R = 64, 8
    else:
        Q, R = 48, 8
    if label.endswith("_wor"):
        return random.Random(501).sample(range(n_q), min(256, n_q))
    if label.startswith("A_"):
        q_a = random.Random(77).sample(range(n_q), Q)
        ev_g = [q for q in q_a for _ in range(R)]
        if label.endswith("_grouped"):
            return ev_g
        if label.endswith("_interleaved"):
            return list(q_a) * R
        ev_s = list(ev_g)
        random.Random(2000).shuffle(ev_s)
        return ev_s
    if label.startswith("B_"):
        k = 2 if "_k2_" in label else 4
        # caller passes exact k directly via helper below
        raise RuntimeError("Use reconstruct_b_events")
    raise ValueError(label)


def reconstruct_b_events(label, scores, k):
    q_b = select_margin_queries(scores, k, 0.015, 32)
    ev_bi = list(q_b) * 16
    if label.endswith("_interleaved"):
        return ev_bi
    ev_bs = list(ev_bi)
    random.Random(2100).shuffle(ev_bs)
    return ev_bs


def replay_detailed(scores, events, k, weight, omit_d, swap_t=None):
    n_docs = scores.shape[1]
    bonus = weight * np.log1p(np.arange(len(events) + 1, dtype=np.float64))
    c = np.zeros(n_docs, dtype=np.int64)
    winners_by_pos = {}
    l1_traj = None
    for i in range(len(events)):
        if i == omit_d:
            continue
        j = (swap_t + 1) if (swap_t is not None and i == swap_t) else (swap_t if (swap_t is not None and i == swap_t + 1) else i)
        w = pick_fast(scores, events[j], bonus, c, k)
        winners_by_pos[j] = frozenset(w)
        c[w] += 1
    return c, winners_by_pos


def replay_pair_trajectory(scores, events, k, weight, d, t):
    n_docs = scores.shape[1]
    bonus = weight * np.log1p(np.arange(len(events) + 1, dtype=np.float64))
    c1 = np.zeros(n_docs, dtype=np.int64)
    c2 = np.zeros(n_docs, dtype=np.int64)
    changed_after_swap = 0
    total_after_swap = 0
    l1_at = {}
    for i in range(len(events)):
        if i == d:
            continue
        j1 = i
        j2 = (t + 1) if i == t else (t if i == t + 1 else i)
        w1 = pick_fast(scores, events[j1], bonus, c1, k)
        w2 = pick_fast(scores, events[j2], bonus, c2, k)
        c1[w1] += 1
        c2[w2] += 1
        if i >= t + 1:
            step = i - (t + 1)
            gap = int(np.abs(c1 - c2).sum())
            if step in (0, 1, 10, 50, 100, 250):
                l1_at[str(step)] = gap
            if i > t + 1:
                total_after_swap += 1
                if frozenset(w1) != frozenset(w2):
                    changed_after_swap += 1
    l1_at["end"] = int(np.abs(c1 - c2).sum())
    # Verify exact clean-history identity
    clean1, _ = replay_detailed(scores, events, k, weight, omit_d=-1, swap_t=None)
    clean2, _ = replay_detailed(scores, events, k, weight, omit_d=-1, swap_t=t)
    assert np.array_equal(clean1, clean2), "Clean final states differed!"
    return c1, c2, clean1, changed_after_swap, total_after_swap, l1_at


def load_locomo_isolated():
    """Returns list of 10 isolated conversations: (conv_id, docs, q_texts, q_ans, q_gold)."""
    raw = json.loads((DATA_CONV / "locomo10.json").read_text(encoding="utf-8"))
    convs = []
    for c_i, convo in enumerate(raw):
        conv = convo["conversation"]
        docs, doc_id_map = [], {}
        sess_keys = sorted(
            [k for k in conv.keys() if k.startswith("session_") and not k.endswith("_date_time")],
            key=lambda x: int(x.split("_")[1]),
        )
        for sk in sess_keys:
            for turn in conv[sk]:
                txt = f"{turn.get('speaker', 'User')}: {turn.get('text', '').strip()}"
                if len(txt) < 12:
                    continue
                idx = len(docs)
                docs.append(txt[:900])
                dia_id = turn.get("dia_id", "")
                if dia_id:
                    doc_id_map[dia_id] = idx
        q_texts, q_ans, q_gold = [], [], []
        for qa in convo["qa"]:
            if not qa.get("question") or qa.get("answer") is None:
                continue
            gold = set()
            for eid in qa.get("evidence", []):
                for part in str(eid).split(";"):
                    p = part.strip()
                    if p in doc_id_map:
                        gold.add(doc_id_map[p])
            if gold:
                q_texts.append(str(qa["question"]))
                q_ans.append(str(qa["answer"]))
                q_gold.append(gold)
        convs.append((c_i, docs, q_texts, q_ans, q_gold))
    return convs


def llm_eval_cases(cases, model_id="Qwen/Qwen2.5-1.5B-Instruct"):
    if not cases:
        return {"model": model_id, "n_cases": 0}
    print(f"\n=== 3. Downstream LLM Eval ({model_id}, {len(cases)} genuinely unseen displaced queries) ===", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    mdl = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.float16, device_map="auto", local_files_only=True
    )
    mdl.eval()

    def gen(question, context_docs):
        ctx = "\n\n".join(f"[{i+1}] {d[:600]}" for i, d in enumerate(context_docs))
        prompt = (
            "Answer the question concisely using ONLY the provided context passages. "
            "If the context does not contain enough information, say 'Not enough information.'\n\n"
            f"Context:\n{ctx}\n\nQuestion: {question}\nAnswer:"
        )
        msgs = [{"role": "user", "content": prompt}]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = tok(text, return_tensors="pt").to(mdl.device)
        with torch.no_grad():
            out = mdl.generate(**inputs, max_new_tokens=64, do_sample=False, pad_token_id=tok.eos_token_id)
        return tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    ans_diffs = 0
    abstain_flips = 0
    hit_flips = 0
    per_ds = {}
    for c in cases:
        a1 = gen(c["question"], c["docs_orig_del"])
        a2 = gen(c["question"], c["docs_swap_del"])
        diff = (a1.strip().lower() != a2.strip().lower())
        ab1, ab2 = is_abstain(a1), is_abstain(a2)
        ab_flip = (ab1 != ab2)
        hf = (c["hit_orig_del"] != c["hit_swap_del"])
        if diff:
            ans_diffs += 1
        if ab_flip:
            abstain_flips += 1
        if hf:
            hit_flips += 1
        ds = c["dataset"]
        per_ds.setdefault(ds, {"n": 0, "ans_diffs": 0, "abstain_flips": 0, "hit_flips": 0})
        per_ds[ds]["n"] += 1
        per_ds[ds]["ans_diffs"] += int(diff)
        per_ds[ds]["abstain_flips"] += int(ab_flip)
        per_ds[ds]["hit_flips"] += int(hf)

    del mdl
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(
        f"[LLM {model_id}] n={len(cases)} ans_diffs={ans_diffs} ({100*ans_diffs/len(cases):.1f}%) "
        f"abstain_flips={abstain_flips} hit_flips={hit_flips} | per_ds={per_ds}",
        flush=True,
    )
    return {
        "model": model_id,
        "n_cases": len(cases),
        "ans_diffs": ans_diffs,
        "abstain_flips": abstain_flips,
        "hit_flips": hit_flips,
        "per_dataset": per_ds,
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    emb = SentenceTransformer("BAAI/bge-small-en-v1.5", device=device, local_files_only=True)

    data = {}
    for ds in ("scifact", "nfcorpus"):
        _, docs, qs, qrels = load_beir(ds)
        gold = [set(qr.keys()) for qr in qrels]
        data[ds] = {"docs": docs, "qs": qs, "gold": gold, "scores": encode_full_matrix(emb, docs, qs)}
    for cname, loader in [("locomo", load_locomo), ("longmemeval", load_longmemeval_oracle)]:
        docs, _, qs, ans, gold = loader()
        data[cname] = {"docs": docs, "qs": qs, "gold": gold, "scores": encode_full_matrix(emb, docs, qs)}

    print("\n=== 1. Real Exact Identical-State Swap Witnesses: Cascades & Genuinely Unseen Queries ===", flush=True)
    targets = [
        ("B_locomo_m015_interleaved", "locomo", 2, 0.30, 14, 15),
        ("B_locomo_m015_shuffle0", "locomo", 4, 0.30, 14, 16),
        ("B_nfcorpus_m015_shuffle0", "nfcorpus", 4, 0.10, 6, 10),
        ("A_scifact_interleaved", "scifact", 2, 0.10, 14, 43),
        ("A_longmemeval_grouped", "longmemeval", 4, 0.10, 4, 7),
        ("locomo_wor", "locomo", 4, 0.10, 23, 26),
        ("longmemeval_wor", "longmemeval", 4, 0.10, 51, 53),
        ("scifact_wor", "scifact", 4, 0.10, 51, 60),
        ("nfcorpus_wor", "nfcorpus", 4, 0.10, 95, 98),
    ]
    witness_res = []
    llm_cases = []
    for label, ds, k, wf, d, t in targets:
        sc = data[ds]["scores"]
        docs = data[ds]["docs"]
        qs = data[ds]["qs"]
        gold = data[ds]["gold"]
        events = reconstruct_b_events(label, sc, k) if label.startswith("B_") else reconstruct_events(label, sc, ds)
        c1, c2, clean_cnt, chg_after, tot_after, l1_at = replay_pair_trajectory(sc, events, k, wf, d, t)
        seen_q = set(events)
        unseen_q = [i for i in range(sc.shape[0]) if i not in seen_q]
        unseen_set_diffs = 0
        unseen_hit_diffs = 0
        unseen_hit_c1 = 0
        unseen_hit_c2 = 0
        ds_cases = []
        for q_i in unseen_q:
            w1 = np.argsort(-(sc[q_i] + wf * np.log1p(c1)), kind="stable")[:k].tolist()
            w2 = np.argsort(-(sc[q_i] + wf * np.log1p(c2)), kind="stable")[:k].tolist()
            h1 = int(bool(gold[q_i] & set(w1)))
            h2 = int(bool(gold[q_i] & set(w2)))
            unseen_hit_c1 += h1
            unseen_hit_c2 += h2
            if frozenset(w1) != frozenset(w2):
                unseen_set_diffs += 1
                if h1 != h2:
                    unseen_hit_diffs += 1
                if len(ds_cases) < 8:
                    ds_cases.append({
                        "dataset": ds, "label": label, "q_idx": q_i,
                        "question": qs[q_i],
                        "docs_orig_del": [docs[idx] for idx in w1],
                        "docs_swap_del": [docs[idx] for idx in w2],
                        "hit_orig_del": h1, "hit_swap_del": h2,
                    })
        # Lower bound check from Theorem 12
        init_gap = l1_at["0"]
        final_gap = l1_at["end"]
        min_diff_reads = (final_gap - init_gap + (2 * k - 1)) // (2 * k)
        assert chg_after >= min_diff_reads
        rec = {
            "label": label, "dataset": ds, "k": k, "w_freq": wf, "d": d, "t": t,
            "T": len(events), "immediate_gap": init_gap, "final_gap": final_gap,
            "amplification_x": round(final_gap / max(1, init_gap), 2),
            "remaining_reads_after_swap": tot_after,
            "changed_reads_after_swap": chg_after,
            "lower_bound_changed_reads": min_diff_reads,
            "l1_trajectory": l1_at,
            "n_unseen_queries": len(unseen_q),
            "unseen_set_diffs": unseen_set_diffs,
            "unseen_set_diff_pct": round(100.0 * unseen_set_diffs / max(1, len(unseen_q)), 2),
            "unseen_hit_diffs": unseen_hit_diffs,
            "unseen_hit_at_k_orig_del": round(unseen_hit_c1 / max(1, len(unseen_q)), 4),
            "unseen_hit_at_k_swap_del": round(unseen_hit_c2 / max(1, len(unseen_q)), 4),
        }
        witness_res.append(rec)
        # Keep up to 8 diverse displaced unseen queries per witness for LLM eval (prioritize hit flips!)
        ds_cases.sort(key=lambda x: -(x["hit_orig_del"] != x["hit_swap_del"]))
        llm_cases.extend(ds_cases[:6])
        print(
            f"[WIT {label:<28} k={k} w={wf:.2f}] gap={init_gap}->{final_gap:3d} ({rec['amplification_x']:5.1f}x) "
            f"chg={chg_after:3d}/{tot_after} (lb={min_diff_reads:3d}) | "
            f"unseen_diff={unseen_set_diffs:3d}/{len(unseen_q):4d} ({rec['unseen_set_diff_pct']:4.1f}%) hit_flips={unseen_hit_diffs}",
            flush=True,
        )

    print("\n=== 2. Strict Per-Conversation Memory Isolation (All 10 LoCoMo Conversations) ===", flush=True)
    convs = load_locomo_isolated()
    iso_res = []
    for c_i, docs, qs, _, gold in convs:
        sc = encode_full_matrix(emb, docs, qs)
        n_q = len(qs)
        n_train = max(10, int(0.8 * n_q))
        order = random.Random(900 + c_i).sample(range(n_q), n_train)
        seen = set(order)
        unseen = [i for i in range(n_q) if i not in seen]
        row = {"conv_id": c_i, "n_docs": len(docs), "n_queries": n_q, "n_schedule": n_train, "n_unseen": len(unseen), "configs": {}}
        for k in (2, 4):
            ds_omit = np.random.default_rng(711 + c_i).choice(max(1, n_train - 2), min(32, max(1, n_train - 2)), replace=False).tolist()
            sw = swap_audit(sc, order, k, 0.10, ds_omit)
            pr = pair_search(sc, k, 0.10)
            unseen_diff = 0
            if sw.get("replayed_example"):
                rep = sw["replayed_example"]
                c1, c2, _, chg_a, tot_a, _ = replay_pair_trajectory(sc, order, k, 0.10, rep["d"], rep["t"])
                for q_i in unseen:
                    w1 = np.argsort(-(sc[q_i] + 0.10 * np.log1p(c1)), kind="stable")[:k].tolist()
                    w2 = np.argsort(-(sc[q_i] + 0.10 * np.log1p(c2)), kind="stable")[:k].tolist()
                    if frozenset(w1) != frozenset(w2):
                        unseen_diff += 1
            else:
                chg_a, tot_a = 0, 0
            row["configs"][f"k{k}_w0.10"] = {
                "witnesses": sw["witnesses"],
                "omissions_with_witness": sw["omissions_with_witness"],
                "n_omissions": len(ds_omit),
                "replayed_example": sw.get("replayed_example"),
                "changed_after_swap": chg_a,
                "remaining_after_swap": tot_a,
                "unseen_set_diffs": unseen_diff,
                "pair_strict_hits": pr["strict_hits"],
                "pair_mutual": pr["mutual_unordered"],
            }
        iso_res.append(row)
        c4 = row["configs"]["k4_w0.10"]
        rep4 = c4["replayed_example"]
        rep_str = f"gap={rep4['immediate_gap']}->{rep4['final_gap']}" if rep4 else "none"
        print(
            f"[ISO conv={c_i} docs={len(docs):3d} qs={n_q:3d}] k=4 w=0.10: wit={c4['witnesses']:3d} "
            f"d_hit={c4['omissions_with_witness']:2d}/{c4['n_omissions']} {rep_str} unseen_diff={c4['unseen_set_diffs']:2d}/{len(unseen)} "
            f"| pairs strict={c4['pair_strict_hits']:3d} mut={c4['pair_mutual']:2d}",
            flush=True,
        )

    del emb
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    llm_summary = llm_eval_cases(llm_cases[:48], model_id="Qwen/Qwen2.5-1.5B-Instruct")

    out = {
        "witness_downstream": witness_res,
        "locomo_isolated": iso_res,
        "llm_eval_unseen": llm_summary,
    }
    out_path = OUT_DIR / "phase9_downstream_results.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nDONE! Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
