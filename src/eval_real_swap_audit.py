"""Real-corpus adjacent-swap identical-state collision audit & full-matrix pair search.

Runs BOTH experiments prioritized in `docs/SWAP_AUDIT_NOTE.md` on untouched full `[Q, N]`
cosine-similarity matrices (`BAAI/bge-small-en-v1.5`, float64, zero score modification):
  1. PRIORITY 1 — Adjacent-swap audit (`src/swap_schedule.py:audit`) on existing schedules:
       - Phase 7 `A` random multisets (`interleaved`, `shuffle_0`, `grouped`)
       - Phase 7 `B` near-margin (`<= 0.015`) multisets (`interleaved`, `shuffle_0`)
       - Distinct `without_replacement` streams (`T=256`, zero query repetition!)
     Reports: tested `(d, t)` triples, `clean_matched` pairs, exact `witnesses` (identical
     original final state AND strictly distinct deleted final state!), `omissions_with_witness`,
     and full-replay-verified `replayed_example` (`immediate_gap` & `final_gap`).
  2. PRIORITY 2 — Directed & mutual query-pair search (`src/pair_search.py:search`) on all
     four full `[Q, N]` matrices (`SciFact`, `NFCorpus`, `LoCoMo`, `LongMemEval`), reporting
     zero-hit cells honestly and replaying best hits at `T=32` and `T=1,000`.

Writes ONLY to `results/real_swap_audit_results.json`.
"""

import json
import pathlib
import random

import numpy as np
import torch

from eval_conv_benchmarks import load_locomo, load_longmemeval_oracle
from eval_real_embeddings import load_beir
from pair_search import replay_pair, search as pair_search
from sentence_transformers import SentenceTransformer
from swap_schedule import audit as swap_audit

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "results"


def encode_full_matrix(model, docs, queries, batch_size=128):
    d_emb = model.encode(docs, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False).astype(np.float64)
    q_emb = model.encode(queries, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False).astype(np.float64)
    # Full unmodified [Q, N] cosine-similarity matrix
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
    return [i for _, i in scored[:max_q]], len(scored)


def run_schedule_audit_cell(label, scores, events, k, weight, sample_d=32, seed=711):
    max_d = len(events) - 2
    if max_d <= 0:
        return None
    rng = np.random.default_rng(seed)
    ds = sorted(rng.choice(max_d, min(sample_d, max_d), replace=False).tolist())
    # Fast copy-free exact audit (matches swap_schedule.audit, verifies best witness by full replay)
    res = swap_audit(scores, events, k, weight, ds)
    res["label"] = label
    # Trim long examples list to top 5 for readable JSON
    ex_all = res.get("examples", [])
    res["n_examples_total"] = len(ex_all)
    res["examples"] = sorted(ex_all, key=lambda x: -x["immediate_gap"])[:5]
    if res["witnesses"] > 0 or label.endswith("_wor") or label.endswith("_interleaved"):
        rep = res.get("replayed_example")
        rep_str = f"ex(d={rep['d']},t={rep['t']},gap={rep['immediate_gap']}->{rep['final_gap']})" if rep else "none"
        print(
            f"[SWAP {label:<34} k={k} w={weight:.2f}] "
            f"triples={res['triples']:5d} clean_eq={res['clean_matched']:5d} "
            f"wit={res['witnesses']:4d} d_hit={res['omissions_with_witness']:2d}/{len(ds):2d} {rep_str}",
            flush=True,
        )
    return res


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer("BAAI/bge-small-en-v1.5", device=device, local_files_only=True)

    matrices = {}
    for ds in ("scifact", "nfcorpus"):
        _, doc_texts, q_texts, _ = load_beir(ds)
        print(f"Encoding full [{len(q_texts)}, {len(doc_texts)}] cosine matrix for {ds}...", flush=True)
        matrices[ds] = encode_full_matrix(model, doc_texts, q_texts)

    for cname, loader in [("locomo", load_locomo), ("longmemeval", load_longmemeval_oracle)]:
        docs, _, q_texts, _, _ = loader()
        print(f"Encoding full [{len(q_texts)}, {len(docs)}] cosine matrix for {cname}...", flush=True)
        matrices[cname] = encode_full_matrix(model, docs, q_texts)

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print("\n=== PRIORITY 1: Adjacent-Swap Identical-State Collision Audit (Full [Q, N] Matrices) ===", flush=True)
    swap_results = []
    for ds, Q, R in [
        ("scifact", 64, 8),
        ("nfcorpus", 64, 8),
        ("locomo", 48, 8),
        ("longmemeval", 48, 8),
    ]:
        s = matrices[ds]
        # Distinct without-replacement stream (zero repetition!)
        wor = random.Random(501).sample(range(s.shape[0]), min(256, s.shape[0]))
        for k, wf in [(4, 0.10), (4, 0.30)]:
            swap_results.append(run_schedule_audit_cell(f"{ds}_wor", s, wor, k, wf, sample_d=48, seed=711))

        # Phase 7 A random multiset (grouped, interleaved, shuffle_0)
        q_a = random.Random(77).sample(range(s.shape[0]), Q)
        ev_g = [q for q in q_a for _ in range(R)]
        ev_i = list(q_a) * R
        ev_s = list(ev_g); random.Random(2000).shuffle(ev_s)
        for k, wf in [(2, 0.10), (4, 0.10), (4, 0.30)]:
            swap_results.append(run_schedule_audit_cell(f"A_{ds}_grouped", s, ev_g, k, wf, sample_d=32, seed=711))
            swap_results.append(run_schedule_audit_cell(f"A_{ds}_interleaved", s, ev_i, k, wf, sample_d=32, seed=711))
            swap_results.append(run_schedule_audit_cell(f"A_{ds}_shuffle0", s, ev_s, k, wf, sample_d=32, seed=711))

        # Phase 7 B natural near-margin (<= 0.015) multiset (interleaved, shuffle_0)
        for k in (2, 4):
            q_b, n_found = select_margin_queries(s, k, 0.015, 32)
            if len(q_b) >= 8:
                ev_bi = list(q_b) * 16
                ev_bs = list(ev_bi); random.Random(2100).shuffle(ev_bs)
                for wf in (0.10, 0.30):
                    swap_results.append(run_schedule_audit_cell(f"B_{ds}_m015_interleaved", s, ev_bi, k, wf, sample_d=32, seed=711))
                    swap_results.append(run_schedule_audit_cell(f"B_{ds}_m015_shuffle0", s, ev_bs, k, wf, sample_d=32, seed=711))

    swap_results = [r for r in swap_results if r is not None]

    print("\n=== PRIORITY 2: Directed & Mutual Query-Pair Search (Full Unmodified [Q, N] Matrices) ===", flush=True)
    pair_results = []
    for ds in ("scifact", "nfcorpus", "locomo", "longmemeval"):
        s = matrices[ds]
        for k in (2, 4):
            for wf in (0.10, 0.30):
                res = pair_search(s, k, wf)
                res["dataset"] = ds
                if res["best"]:
                    res["replay_32"] = replay_pair(s, k, wf, res["best"], 32)
                    res["replay_1000"] = replay_pair(s, k, wf, res["best"], 1000)
                if res["best_mutual"]:
                    res["mutual_replay_32"] = replay_pair(s, k, wf, res["best_mutual"], 32)
                    res["mutual_replay_1000"] = replay_pair(s, k, wf, res["best_mutual"], 1000)
                pair_results.append(res)
                bm = res["best_mutual"]
                bm_str = f"mut_margin={bm['robust_margin']:.5f} probe={res['mutual_replay_1000']['probe_b_differs']}" if bm else "mut=0"
                b_str = f"best_margin={res['best']['robust_margin']:.5f} L1_1000={res['replay_1000']['post_omission_l1']}" if res["best"] else "best=none"
                print(
                    f"[PAIR {ds:<12} k={k} w={wf:.2f}] "
                    f"pairs={res['ordered_pairs']:7d} strict={res['strict_hits']:6d} mut={res['mutual_unordered']:5d} "
                    f"tgts={res['target_queries']:4d} anch={res['anchor_queries']:4d} | {b_str} | {bm_str}",
                    flush=True,
                )

    out = {
        "embedding_model": "BAAI/bge-small-en-v1.5",
        "dtype": "float64",
        "priority1_swap_audit": swap_results,
        "priority2_pair_search": pair_results,
    }
    out_path = OUT_DIR / "real_swap_audit_results.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    tot_w = sum(r["witnesses"] for r in swap_results)
    cells_w = sum(1 for r in swap_results if r["witnesses"] > 0)
    tot_pair_mut = sum(r["mutual_unordered"] for r in pair_results)
    tot_pair_str = sum(r["strict_hits"] for r in pair_results)
    print(f"\nDONE! Swap witnesses: {tot_w} across {cells_w}/{len(swap_results)} cells. Pair strict: {tot_pair_str}, mutual: {tot_pair_mut}. Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
