"""Build real corpora for the ReadUndo practical systems suite.

Produces under systems/cache/:
  - api_corpus.json       : API doc ids, package topics, summary queries, doc bodies, versions
  - api_tfidf_top32.npz   : TF-IDF top-32 candidate ids & cosine scores
  - api_bge_top32.npz     : BAAI/bge-small-en-v1.5 dense top-32 candidate ids & cosine scores
  - api_bge_embs.npz      : Raw float32 L2-normalized doc_emb & q_emb (for sqlite-vec / FAISS)
  - locomo_bge.npz        : Per-conversation isolated LoCoMo turns, real timestamps (hours), QAs, top-32
  - locomo_meta.json      : Conversation metadata, turn texts, QA questions, gold answers & evidence
  - scifact_top32.npz     : From existing emb_cache/scifact_bge_small_raw_embs.npz
  - nfcorpus_top32.npz    : From existing emb_cache/nfcorpus_bge_small_raw_embs.npz
"""
from __future__ import annotations

import ast
import json
import pathlib
import re
from datetime import datetime
from importlib.util import find_spec

import numpy as np
import pandas as pd
import scipy
import sklearn
import torch
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = pathlib.Path(__file__).resolve().parent.parent
CACHE = pathlib.Path(__file__).resolve().parent / "cache"
MODEL_NAME = "BAAI/bge-small-en-v1.5"
TOP_K = 32


def extract_api_docs():
    seen = set()
    rows = []
    for name in ("numpy", "scipy", "sklearn", "pandas"):
        root = pathlib.Path(find_spec(name).origin).parent
        for path in sorted(root.rglob("*.py")):
            parts = path.relative_to(root).parts
            if any(p in {"tests", "test", "_vendor", "externals", "benchmarks", "testing"} for p in parts):
                continue
            try:
                tree = ast.parse(path.read_bytes())
            except SyntaxError:
                continue
            for node in tree.body:
                if not isinstance(node, (ast.ClassDef, ast.FunctionDef)) or node.name.startswith("_"):
                    continue
                raw = ast.get_docstring(node) or ""
                head, _, body = raw.partition("\n\n")
                head = " ".join(head.split())
                if not (5 <= len(head.split()) <= 25) or len(body.split()) < 35 or head in seen:
                    continue
                if head.startswith(("..", "@", ">>>", "{", "%")) or not head[0].isalpha():
                    continue
                seen.add(head)
                topic = f"{name}.{parts[0].split('.')[0]}"
                api_id = str(pathlib.Path(name, *parts)).replace("\\", "/") + "#" + node.name
                body_clean = " ".join(body.split())[:1500]
                rows.append((topic, api_id, head, body_clean))
    topics, apis, qs, docs = map(list, zip(*rows))
    return topics, apis, qs, docs


def topk_from_sims(q_emb: np.ndarray, d_emb: np.ndarray, k: int = TOP_K, chunk: int = 256):
    ids_out, vals_out = [], []
    for s in range(0, q_emb.shape[0], chunk):
        block = (q_emb[s : s + chunk] @ d_emb.T).astype(np.float64)
        kk = min(k, block.shape[1])
        order = np.argsort(-block, axis=1, kind="stable")[:, :kk]
        ids_out.append(order.astype(np.int32))
        vals_out.append(np.take_along_axis(block, order, axis=1))
    return np.vstack(ids_out), np.vstack(vals_out)


def parse_locomo_time(raw: str) -> float:
    # Format e.g. "1:56 pm on 8 May, 2023"
    m = re.match(r"(\d{1,2}:\d{2}\s*[ap]m)\s+on\s+(\d{1,2}\s+[A-Za-z]+,?\s+\d{4})", raw.strip(), re.I)
    if not m:
        return 0.0
    t_str = f"{m.group(1).upper()} {m.group(2).replace(',', '')}"
    for fmt in ("%I:%M %p %d %B %Y", "%I:%M %p %d %b %Y"):
        try:
            return datetime.strptime(t_str, fmt).timestamp() / 3600.0
        except ValueError:
            pass
    return 0.0


def build_beir_caches():
    for name in ("scifact", "nfcorpus"):
        out = CACHE / f"{name}_top32.npz"
        if out.exists():
            print(f"Skip existing {out.name}")
            continue
        src = ROOT / "emb_cache" / f"{name}_bge_small_raw_embs.npz"
        with np.load(src) as d:
            doc_emb = d["doc_emb"].astype(np.float32)
            q_emb = d["q_emb"].astype(np.float32)
        doc_emb /= np.linalg.norm(doc_emb, axis=1, keepdims=True) + 1e-12
        q_emb /= np.linalg.norm(q_emb, axis=1, keepdims=True) + 1e-12
        ids, vals = topk_from_sims(q_emb, doc_emb, TOP_K)
        np.savez_compressed(out, ids=ids, vals=vals)
        print(f"Built {out.name}: docs={doc_emb.shape[0]} qs={q_emb.shape[0]}")


def main() -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device={device}, model={MODEL_NAME}", flush=True)
    model = SentenceTransformer(MODEL_NAME, device=device)

    # 1. API Documentation Corpus
    api_meta_path = CACHE / "api_corpus.json"
    tfidf_path = CACHE / "api_tfidf_top32.npz"
    bge_top_path = CACHE / "api_bge_top32.npz"
    bge_emb_path = CACHE / "api_bge_embs.npz"

    if not api_meta_path.exists() or not bge_top_path.exists() or not tfidf_path.exists():
        print("Extracting real Python API docstrings...", flush=True)
        topics, apis, qs, docs = extract_api_docs()
        versions = {
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "sklearn": sklearn.__version__,
            "pandas": pd.__version__,
        }
        api_meta_path.write_text(
            json.dumps(
                {
                    "versions": versions,
                    "count": len(apis),
                    "topics": topics,
                    "apis": apis,
                    "queries": qs,
                    "docs": docs,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        print(f"Extracted {len(apis)} API docs {versions}", flush=True)

        # TF-IDF top-32
        tf = TfidfVectorizer(stop_words="english", sublinear_tf=True, dtype=np.float64)
        x = tf.fit_transform(docs)
        q = tf.transform(qs)
        t_ids, t_vals = [], []
        for s in range(0, len(apis), 128):
            block = (q[s : s + 128] @ x.T).toarray()
            order = np.argsort(-block, axis=1, kind="stable")[:, :TOP_K]
            t_ids.append(order.astype(np.int32))
            t_vals.append(np.take_along_axis(block, order, axis=1))
        t_ids_arr = np.vstack(t_ids)
        t_vals_arr = np.vstack(t_vals)
        np.savez_compressed(tfidf_path, ids=t_ids_arr, vals=t_vals_arr)
        tf_h1 = float((t_ids_arr[:, 0] == np.arange(len(apis))).mean())
        tf_h4 = float((t_ids_arr[:, :4] == np.arange(len(apis))[:, None]).any(1).mean())
        print(f"TF-IDF API Hit@1={tf_h1:.4f} Hit@4={tf_h4:.4f} zero_q={int((t_vals_arr[:,0]==0).sum())}", flush=True)

        # Dense BGE-small-en-v1.5 top-32
        print("Encoding API docs & queries with bge-small-en-v1.5...", flush=True)
        bge_prefix = "Represent this sentence for searching relevant passages: "
        doc_emb = model.encode(
            docs, batch_size=128, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True
        ).astype(np.float32)
        q_emb = model.encode(
            [bge_prefix + s for s in qs],
            batch_size=128,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        ).astype(np.float32)
        np.savez_compressed(bge_emb_path, doc_emb=doc_emb, q_emb=q_emb)
        b_ids, b_vals = topk_from_sims(q_emb, doc_emb, TOP_K)
        np.savez_compressed(bge_top_path, ids=b_ids, vals=b_vals)
        bg_h1 = float((b_ids[:, 0] == np.arange(len(apis))).mean())
        bg_h4 = float((b_ids[:, :4] == np.arange(len(apis))[:, None]).any(1).mean())
        print(f"BGE-small API Hit@1={bg_h1:.4f} Hit@4={bg_h4:.4f}", flush=True)
    else:
        print("API caches already exist.")

    # 2. BEIR caches (reusing existing raw embeddings)
    build_beir_caches()

    # 3. LoCoMo real multi-session conversational memory (per-conversation isolated!)
    loc_npz = CACHE / "locomo_bge.npz"
    loc_meta = CACHE / "locomo_meta.json"
    if not loc_npz.exists() or not loc_meta.exists():
        print("Encoding LoCoMo turns & QAs with bge-small-en-v1.5...", flush=True)
        data = json.load(open(ROOT / "data_conv" / "locomo10.json", encoding="utf-8"))
        bge_prefix = "Represent this sentence for searching relevant passages: "
        all_convs = []
        arrays = {}
        for ci, item in enumerate(data):
            conv = item["conversation"]
            sess_nums = sorted(
                int(k.split("_")[1])
                for k in conv.keys()
                if re.fullmatch(r"session_\d+", k)
            )
            turns = []
            dia_to_idx = {}
            for sn in sess_nums:
                ts_raw = conv.get(f"session_{sn}_date_time", "")
                base_hr = parse_locomo_time(ts_raw)
                for ti, tr in enumerate(conv[f"session_{sn}"]):
                    idx = len(turns)
                    dia_id = tr.get("dia_id", f"D{sn}:{ti}")
                    dia_to_idx[dia_id] = idx
                    txt = f"{tr.get('speaker','')}: {tr.get('text','')}".strip()
                    turns.append(
                        {
                            "dia_id": dia_id,
                            "session": sn,
                            "ts_hr": base_hr + ti * (1.0 / 60.0),
                            "text": txt[:1000],
                        }
                    )
            qas = []
            for qa in item["qa"]:
                q_txt = qa.get("question", "").strip()
                ev = [dia_to_idx[e] for e in qa.get("evidence", []) if e in dia_to_idx]
                if not q_txt or not ev:
                    continue
                # Map QA to the latest evidence turn's session (real timestamp after evidence exists).
                ans = str(qa.get("answer", qa.get("adversarial_answer", "")))
                qas.append(
                    {
                        "question": q_txt,
                        "answer": ans,
                        "category": int(qa.get("category", 0)),
                        "evidence": ev,
                        "ev_sessions": sorted({turns[e]["session"] for e in ev}),
                    }
                )
            d_emb = model.encode(
                [t["text"] for t in turns],
                batch_size=128,
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            ).astype(np.float32)
            q_emb = model.encode(
                [bge_prefix + qa["question"] for qa in qas],
                batch_size=128,
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            ).astype(np.float32)
            ids, vals = topk_from_sims(q_emb, d_emb, TOP_K)
            hit4 = float(np.mean([any(e in set(ids[qi, :4].tolist()) for e in qas[qi]["evidence"]) for qi in range(len(qas))]))
            arrays[f"c{ci}_ids"] = ids
            arrays[f"c{ci}_vals"] = vals
            arrays[f"c{ci}_doc_emb"] = d_emb
            arrays[f"c{ci}_q_emb"] = q_emb
            all_convs.append(
                {
                    "sample_id": item.get("sample_id", f"conv_{ci}"),
                    "n_turns": len(turns),
                    "n_sessions": len(sess_nums),
                    "n_qas": len(qas),
                    "dense_hit4": hit4,
                    "turns": turns,
                    "qas": qas,
                }
            )
            print(f"  LoCoMo conv {ci} ({item.get('sample_id')}): turns={len(turns)} sess={len(sess_nums)} qas={len(qas)} Hit@4={hit4:.3f}", flush=True)
        np.savez_compressed(loc_npz, **arrays)
        loc_meta.write_text(json.dumps(all_convs, ensure_ascii=False), encoding="utf-8")
    else:
        print("LoCoMo cache already exists.")

    print("ALL CORPORA READY.", flush=True)


if __name__ == "__main__":
    main()
