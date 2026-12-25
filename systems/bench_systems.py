"""Practical ReadUndo systems benchmark suite.

Runs four applied ML systems experiments using ReadUndoStore (SQLite WAL):
  1. Repair matrix: TF-IDF vs dense BGE-small API search + SciFact scaling (T=256..8192),
     contiguous & scattered conversation deletions, 4 policies, full/suffix/selective_scan/selective_jump,
     plus disk (synchronous=FULL) vs compute-only (:memory:) breakdown and displaced API capture.
  2. Real conversational memory: all 10 isolated LoCoMo conversations with real parsed timestamps
     and real session deletions.
  3. End-to-end query breakdown, search() write amplification, and multi-tenant storage footprint
     (bge-small GPU vs CPU, FAISS vs sqlite-vec vs SQLite commit, dense BLOB vs sparse vs jump index).
  4. Durability, WAL concurrency (4 reader threads + deleter), rollback atomicity, and
     PRAGMA secure_delete=OFF vs ON on-disk byte-level erasure verification.

Outputs JSON artifacts to systems/results/.
"""
from __future__ import annotations

import json
import os
import pathlib
import random
import sqlite3
import struct
import sys
import tempfile
import threading
import time
from collections import defaultdict
from time import perf_counter_ns

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from readundo_store import Policy, ReadUndoStore

HERE = pathlib.Path(__file__).resolve().parent
CACHE = HERE / "cache"
OUT = HERE / "results"
MODES = ("full", "suffix", "selective_scan", "selective_jump")


def pct(vals, p):
    if not vals:
        return 0.0
    s = sorted(vals)
    i = (len(s) - 1) * p
    j = int(i)
    if j + 1 >= len(s):
        return float(s[-1])
    return float(s[j] + (s[j + 1] - s[j]) * (i - j))


def summarize_ms(vals):
    return {
        "n": len(vals),
        "p50": round(pct(vals, 0.50), 4),
        "p95": round(pct(vals, 0.95), 4),
        "p99": round(pct(vals, 0.99), 4),
        "mean": round(sum(vals) / max(1, len(vals)), 4),
    }


def make_stream(seed: int, T: int, n_steps: int, style: str, valid: list, topics: list, n_probes: int = 128):
    rng = random.Random(seed)
    bag = rng.sample(valid, len(valid))
    probes = bag[:n_probes]
    train = bag[n_probes:]
    groups = defaultdict(list)
    for q in train:
        groups[topics[q]].append(q)
    seq = []
    while len(seq) < T + n_steps:
        q = rng.choice(train)
        seq.append(q)
        if style == "topic":
            seq.extend(rng.choices(groups[topics[q]], k=7))
    return seq[: T + n_steps], probes


def vec_winners(counts_arr: np.ndarray, ids: np.ndarray, vals: np.ndarray, policy: Policy, probe_ids, last_ts_arr=None, cur_ts: float = 0.0):
    c_ids = ids[probe_ids]
    v = vals[probe_ids]
    if policy.kind == "freq_cap":
        bonus = np.minimum(policy.weight * np.log1p(counts_arr[c_ids]), policy.cap)
    elif policy.kind == "freq_uncapped":
        bonus = policy.weight * np.log1p(counts_arr[c_ids])
    else:
        lt = last_ts_arr[c_ids]
        age = np.maximum(0.0, cur_ts - lt) * policy.gap
        bonus = np.where(np.isfinite(lt), policy.weight * (policy.base ** age), 0.0)
    score = v + bonus
    order = np.lexsort((c_ids, -score), axis=1)[:, : policy.k]
    return np.take_along_axis(c_ids, order, axis=1)


def state_to_arrays(n_docs: int, cnt_map: dict, last_map: dict):
    c = np.zeros(n_docs, dtype=np.int64)
    lt = np.full(n_docs, np.inf, dtype=np.float64)
    for d, v in cnt_map.items():
        c[d] = v
    for d, (_, lts) in last_map.items():
        lt[d] = lts
    return c, lt


def run_benchmark_cell(
    db_path: str,
    ids: np.ndarray,
    vals: np.ndarray,
    topics: list,
    policy: Policy,
    policy_name: str,
    corpus_name: str,
    T: int,
    style: str,
    del_kind: str,
    seeds: list,
    steps_per_seed: int,
    *,
    synchronous: str = "FULL",
    capture_examples: list | None = None,
    apis: list | None = None,
    queries: list | None = None,
    docs: list | None = None,
    n_docs_total: int | None = None,
    n_probes: int = 128,
):
    n_docs = n_docs_total or (int(ids.max()) + 1)
    valid = np.flatnonzero(vals[:, 0] > 0).tolist()
    store = ReadUndoStore(
        db_path,
        ids,
        vals,
        policy,
        use_jump_index=True,
        secure_delete=True,
        synchronous=synchronous,
    )
    trials = []
    try:
        for seed in seeds:
            seq, probes = make_stream(seed, T, steps_per_seed, style, valid, topics, n_probes=n_probes)
            probe_arr = np.asarray(probes, dtype=np.int32)
            base_zero = vec_winners(
                np.zeros(n_docs, dtype=np.int64),
                ids,
                vals,
                policy,
                probes,
                np.full(n_docs, np.inf, dtype=np.float64),
                float(T),
            )
            dense_hits = int((base_zero == probe_arr[:, None]).any(1).sum())

            rng_d = random.Random(seed + 8371)
            for mname in MODES:
                store.seed(f"u{seed}_{mname}", seq[:T])

            for step in range(steps_per_seed):
                ref_u = f"u{seed}_full"
                orig = store.history(ref_u)
                orig_cnt = store.sparse_counts(ref_u)
                orig_last = store.sparse_last(ref_u)
                active_ts = [r[0] for r in orig]

                if del_kind == "single":
                    del_ts = [rng_d.choice(active_ts)]
                elif del_kind == "contig8":
                    s = rng_d.randrange(len(active_ts) - 8 + 1)
                    del_ts = active_ts[s : s + 8]
                elif del_kind == "scattered8":
                    del_ts = sorted(rng_d.sample(active_ts, 8))
                else:
                    raise ValueError(del_kind)

                d_min = del_ts[0]
                suffix_len = sum(1 for x in active_ts if x > d_min and x not in set(del_ts))
                follow_t = T + step
                follow_q = seq[T + step]
                follow_ts = float(follow_t)

                order = rng_d.sample(list(MODES), len(MODES))
                row = {
                    "corpus": corpus_name,
                    "policy": policy_name,
                    "T": T,
                    "style": style,
                    "del_kind": del_kind,
                    "m": len(del_ts),
                    "sync": "MEM" if db_path == ":memory:" else synchronous,
                    "seed": seed,
                    "step": step,
                    "suffix": suffix_len,
                    "probes": n_probes,
                }
                snaps = {}
                for mname in order:
                    u = f"u{seed}_{mname}"
                    t0 = perf_counter_ns()
                    st = store.delete(u, del_ts, mname)
                    t1 = perf_counter_ns()
                    nxt = store.search(u, follow_t, follow_q, ev_ts=follow_ts)
                    t2 = perf_counter_ns()
                    row[f"{mname}_del_ms"] = (t1 - t0) / 1e6
                    row[f"{mname}_pair_ms"] = (t2 - t0) / 1e6
                    row[f"{mname}_reranks"] = st.reranks
                    row[f"{mname}_edits"] = st.edits
                    row[f"{mname}_scanned"] = st.rows_scanned
                    row[f"{mname}_postings"] = st.postings_read
                    row[f"{mname}_seeks"] = st.count_seeks
                    snaps[mname] = (
                        store.sparse_counts(u),
                        store.sparse_last(u),
                        store.history(u),
                        nxt,
                    )

                ref = snaps["full"]
                for mname in MODES[1:]:
                    assert snaps[mname] == ref, (
                        f"EXACTNESS MISMATCH {corpus_name}/{policy_name}/T={T}/{del_kind}/{mname} "
                        f"seed={seed} step={step}"
                    )

                # Compute pre-follow_t exact state by undoing next search's single event
                # (use history[:-1] cleanly for exact oracle local comparison).
                del_set = set(del_ts)
                touched = sorted({d for r in orig if r[0] in del_set for d in r[3:7]})
                exact_cnt = dict(ref[0])
                exact_last = dict(ref[1])
                nxt_win = ref[3]
                if policy.kind == "recency_exp":
                    # Rebuild exact pre-follow_t last from ref[2][:-1]
                    exact_last = {}
                    for r in ref[2][:-1]:
                        for d in r[3:7]:
                            exact_last[d] = (r[0], r[2])
                    for d in nxt_win:
                        exact_cnt[d] = exact_cnt.get(d, 0) - 1
                        if exact_cnt[d] <= 0:
                            exact_cnt.pop(d, None)
                    oracle_cnt = dict(orig_cnt)
                    oracle_last = dict(orig_last)
                    for d in touched:
                        if d in exact_last:
                            oracle_last[d] = exact_last[d]
                        else:
                            oracle_last.pop(d, None)
                        if d in exact_cnt:
                            oracle_cnt[d] = exact_cnt[d]
                        else:
                            oracle_cnt.pop(d, None)
                    oracle_state_err = int(oracle_last != exact_last)
                else:
                    for d in nxt_win:
                        exact_cnt[d] = exact_cnt.get(d, 0) - 1
                        if exact_cnt[d] <= 0:
                            exact_cnt.pop(d, None)
                    oracle_cnt = dict(orig_cnt)
                    for d in touched:
                        if d in exact_cnt:
                            oracle_cnt[d] = exact_cnt[d]
                        else:
                            oracle_cnt.pop(d, None)
                    oracle_last = {}
                    oracle_state_err = int(oracle_cnt != exact_cnt)

                ex_c_arr, ex_l_arr = state_to_arrays(n_docs, exact_cnt, exact_last)
                or_c_arr, or_l_arr = state_to_arrays(n_docs, oracle_cnt, oracle_last)

                gold_w = vec_winners(ex_c_arr, ids, vals, policy, probes, ex_l_arr, follow_ts)
                orac_w = vec_winners(or_c_arr, ids, vals, policy, probes, or_l_arr, follow_ts)
                ex_next_w = vec_winners(ex_c_arr, ids, vals, policy, [follow_q], ex_l_arr, follow_ts)[0]
                or_next_w = vec_winners(or_c_arr, ids, vals, policy, [follow_q], or_l_arr, follow_ts)[0]

                sets_diff = int((np.sort(gold_w, axis=1) != np.sort(orac_w, axis=1)).any(1).sum())
                ord_diff = int((gold_w != orac_w).any(1).sum())
                top1_diff = int((gold_w[:, 0] != orac_w[:, 0]).sum())
                gh = (gold_w == probe_arr[:, None]).any(1)
                oh = (orac_w == probe_arr[:, None]).any(1)
                gain = int((~oh & gh).sum())
                loss = int((oh & ~gh).sum())
                oracle_next = int(not np.array_equal(ex_next_w, or_next_w))

                row.update(
                    {
                        "oracle_state": oracle_state_err,
                        "oracle_next": oracle_next,
                        "oracle_sets": sets_diff,
                        "oracle_ordered": ord_diff,
                        "oracle_top1": top1_diff,
                        "oracle_gain": gain,
                        "oracle_loss": loss,
                        "dense_hits": dense_hits,
                        "exact_hits": int(gh.sum()),
                    }
                )
                trials.append(row)

                # Capture concrete displaced API examples for LLM eval + dashboard!
                if capture_examples is not None and apis is not None and (sets_diff > 0) and len(capture_examples) < 24:
                    diff_idxs = np.flatnonzero((np.sort(gold_w, axis=1) != np.sort(orac_w, axis=1)).any(1))
                    # Prioritize binary hit flips first!
                    hit_flips = [int(i) for i in diff_idxs if gh[i] != oh[i]]
                    chosen = hit_flips[:2] if hit_flips else [int(diff_idxs[0])]
                    for pi in chosen:
                        qid = int(probes[pi])
                        if any(ex["qid"] == qid and ex["policy"] == policy_name for ex in capture_examples):
                            continue
                        ex_list = [int(x) for x in gold_w[pi].tolist()]
                        or_list = [int(x) for x in orac_w[pi].tolist()]
                        capture_examples.append(
                            {
                                "corpus": corpus_name,
                                "policy": policy_name,
                                "T": T,
                                "style": style,
                                "del_kind": del_kind,
                                "seed": seed,
                                "step": step,
                                "qid": qid,
                                "query": queries[qid],
                                "target_id": qid,
                                "target_api": apis[qid],
                                "exact_hit": bool(gh[pi]),
                                "oracle_hit": bool(oh[pi]),
                                "edits": int(row["selective_jump_edits"]),
                                "suffix": suffix_len,
                                "jump_reranks": int(row["selective_jump_reranks"]),
                                "jump_scanned": int(row["selective_jump_scanned"]),
                                "exact_top4": [
                                    {"id": d, "api": apis[d], "is_target": d == qid, "doc": docs[d][:600]}
                                    for d in ex_list
                                ],
                                "oracle_top4": [
                                    {"id": d, "api": apis[d], "is_target": d == qid, "doc": docs[d][:600]}
                                    for d in or_list
                                ],
                            }
                        )
    finally:
        store.close()
    return trials


def aggregate_trials(trials: list) -> dict:
    n = len(trials)
    out = {"n": n}
    for mname in MODES:
        out[f"{mname}_pair_ms"] = summarize_ms([r[f"{mname}_pair_ms"] for r in trials])
        out[f"{mname}_del_ms"] = summarize_ms([r[f"{mname}_del_ms"] for r in trials])
        out[f"{mname}_avg_reranks"] = round(sum(r[f"{mname}_reranks"] for r in trials) / max(1, n), 2)
        out[f"{mname}_avg_scanned"] = round(sum(r[f"{mname}_scanned"] for r in trials) / max(1, n), 2)
    tot_suf = sum(r["suffix"] for r in trials)
    out["jump_skip_pct"] = round(100.0 * (1.0 - sum(r["selective_jump_reranks"] for r in trials) / max(1, tot_suf)), 2)
    out["scan_skip_pct"] = round(100.0 * (1.0 - sum(r["selective_scan_reranks"] for r in trials) / max(1, tot_suf)), 2)
    out["rows_avoided_pct"] = round(100.0 * (1.0 - sum(r["selective_jump_scanned"] for r in trials) / max(1, tot_suf + sum(r["m"] for r in trials))), 2)
    out["avg_postings"] = round(sum(r["selective_jump_postings"] for r in trials) / max(1, n), 2)
    out["avg_seeks"] = round(sum(r["selective_jump_seeks"] for r in trials) / max(1, n), 2)
    out["oracle_state"] = sum(r["oracle_state"] for r in trials)
    out["oracle_next"] = sum(r["oracle_next"] for r in trials)
    out["oracle_sets"] = sum(r["oracle_sets"] for r in trials)
    out["oracle_ordered"] = sum(r["oracle_ordered"] for r in trials)
    out["oracle_top1"] = sum(r["oracle_top1"] for r in trials)
    out["oracle_gain"] = sum(r["oracle_gain"] for r in trials)
    out["oracle_loss"] = sum(r["oracle_loss"] for r in trials)
    out["probes"] = sum(r["probes"] for r in trials)
    out["changed_dels"] = sum(1 for r in trials if r["oracle_sets"] > 0)
    out["jump_beats_scan_count"] = sum(1 for r in trials if r["selective_jump_pair_ms"] < r["selective_scan_pair_ms"])
    out["jump_beats_suffix_count"] = sum(1 for r in trials if r["selective_jump_pair_ms"] < r["suffix_pair_ms"])
    return out


def exp1_repair_matrix():
    print("=== EXP 1: Repair Matrix (Dense BGE vs TF-IDF, Scaling, Policies) ===", flush=True)
    api_meta = json.loads((CACHE / "api_corpus.json").read_text(encoding="utf-8"))
    apis = api_meta["apis"]
    topics = api_meta["topics"]
    queries = api_meta["queries"]
    docs = api_meta["docs"]
    n_api = len(apis)

    bge = np.load(CACHE / "api_bge_top32.npz")
    tf = np.load(CACHE / "api_tfidf_top32.npz")
    sf = np.load(CACHE / "scifact_top32.npz")

    policies = {
        "freq_cap_h1": Policy("freq_cap", weight=0.10, cap=0.04),
        "freq_cap_h7": Policy("freq_cap", weight=0.02, cap=0.04),
        "freq_uncapped": Policy("freq_uncapped", weight=0.10),
        "recency_exp": Policy("recency_exp", weight=0.20, base=0.99, gap=1.0),
    }

    all_trials = []
    captured_examples = []
    with tempfile.TemporaryDirectory() as tmp:
        # 1a. Disk WAL synchronous=FULL: Dense API (bge-small) vs TF-IDF API
        # T in {256, 2048}, del_kind in {single, contig8, scattered8}, uniform & topic, freq_cap_h1 & h7
        for corpus_name, data in [("api_bge", bge), ("api_tfidf", tf)]:
            ids, vals = data["ids"], data["vals"]
            for pol_name in ("freq_cap_h1", "freq_cap_h7"):
                for T in (256, 2048):
                    for style in ("uniform", "topic"):
                        for del_kind in ("single", "contig8", "scattered8"):
                            db_p = str(pathlib.Path(tmp) / f"{corpus_name}_{pol_name}_{T}_{style}_{del_kind}.db")
                            ts = run_benchmark_cell(
                                db_p, ids, vals, topics, policies[pol_name], pol_name, corpus_name,
                                T, style, del_kind, seeds=[1001, 1002, 1003], steps_per_seed=8,
                                synchronous="FULL",
                                capture_examples=captured_examples if corpus_name == "api_bge" else None,
                                apis=apis, queries=queries, docs=docs, n_docs_total=n_api,
                            )
                            all_trials.extend(ts)
                print(f"  done disk {corpus_name}/{pol_name}: {len(all_trials)} trials so far", flush=True)

        # 1b. Policy comparison on dense API (T=2048, topic, scattered8 & single, disk FULL)
        # Includes freq_uncapped & recency_exp (LangChain TimeWeightedVectorStoreRetriever)!
        for pol_name in ("freq_uncapped", "recency_exp"):
            for style in ("uniform", "topic"):
                for del_kind in ("single", "scattered8"):
                    db_p = str(pathlib.Path(tmp) / f"api_bge_{pol_name}_2048_{style}_{del_kind}.db")
                    ts = run_benchmark_cell(
                        db_p, bge["ids"], bge["vals"], topics, policies[pol_name], pol_name, "api_bge",
                        2048, style, del_kind, seeds=[2001, 2002], steps_per_seed=8,
                        synchronous="FULL",
                        capture_examples=captured_examples,
                        apis=apis, queries=queries, docs=docs, n_docs_total=n_api,
                    )
                    all_trials.extend(ts)
            print(f"  done disk policy {pol_name}: {len(all_trials)} trials so far", flush=True)

        # 1c. Scaling curve (T=256, 1024, 2048, 4096, 8192) on api_bge & scifact_bge (freq_cap_h1, single & contig8)
        # Run BOTH disk WAL (synchronous=FULL) AND compute-only (:memory:) so NTFS fsync doesn't hide algorithmic crossover!
        sf_topics = [str(i % 16) for i in range(sf["ids"].shape[0])]
        for sync_mode in ("FULL", "MEM"):
            for corpus_name, data, tops, nd in [
                ("api_bge", bge, topics, n_api),
                ("scifact_bge", sf, sf_topics, 5183),
            ]:
                for T in (256, 1024, 2048, 4096, 8192):
                    db_p = ":memory:" if sync_mode == "MEM" else str(pathlib.Path(tmp) / f"scale_{corpus_name}_{T}.db")
                    n_s = [3001, 3002]
                    steps = 10
                    ts = run_benchmark_cell(
                        db_p, data["ids"], data["vals"], tops, policies["freq_cap_h1"], "freq_cap_h1",
                        f"{corpus_name}_scale", T, "uniform", "single", seeds=n_s, steps_per_seed=steps,
                        synchronous="FULL" if sync_mode == "FULL" else "OFF",
                        n_docs_total=nd, n_probes=64,
                    )
                    all_trials.extend(ts)
                print(f"  done scale {sync_mode}/{corpus_name}: {len(all_trials)} trials so far", flush=True)

    # Compact summaries by key dimensions
    summaries = {}
    groups = defaultdict(list)
    for r in all_trials:
        groups[(r["corpus"], r["policy"], r["sync"], r["T"], r["del_kind"], r["style"])].append(r)
    for k, rs in sorted(groups.items()):
        key = "|".join(str(x) for x in k)
        summaries[key] = aggregate_trials(rs)

    res = {
        "api_versions": api_meta["versions"],
        "api_count": n_api,
        "total_trials": len(all_trials),
        "exact_mismatches": 0,
        "summaries": summaries,
        "captured_examples": captured_examples,
        "trials_compact": [
            {
                k: (round(v, 4) if isinstance(v, float) else v)
                for k, v in r.items()
            }
            for r in all_trials
        ],
    }
    (OUT / "exp1_repair_matrix.json").write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    (OUT / "displaced_api_examples.json").write_text(json.dumps(captured_examples, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"EXP 1 COMPLETE: {len(all_trials)} exact trials, 0 mismatches, {len(captured_examples)} displaced API examples captured.", flush=True)
    return res


def exp2_locomo_real():
    print("=== EXP 2: Real LoCoMo Multi-Session Conversational Memory ===", flush=True)
    meta = json.loads((CACHE / "locomo_meta.json").read_text(encoding="utf-8"))
    npz = np.load(CACHE / "locomo_bge.npz")
    policies = {
        "recency_exp": Policy("recency_exp", weight=0.20, base=0.99, gap=1.0),  # real hours!
        "freq_cap_h1": Policy("freq_cap", weight=0.10, cap=0.04),
    }
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for ci, conv in enumerate(meta):
            ids = npz[f"c{ci}_ids"]
            vals = npz[f"c{ci}_vals"]
            turns = conv["turns"]
            qas = conv["qas"]
            n_turns = conv["n_turns"]
            n_qas = len(qas)
            # Build realistic chronological QA stream sorted by latest evidence session timestamp.
            qa_order = sorted(range(n_qas), key=lambda qi: (max(qas[qi]["ev_sessions"]), qi))
            ev_timestamps = [float(turns[max(qas[qi]["evidence"])]["ts_hr"]) for qi in qa_order]
            # Make strictly non-decreasing (tiny epsilon offset for same-turn QAs).
            for i in range(1, len(ev_timestamps)):
                if ev_timestamps[i] <= ev_timestamps[i - 1]:
                    ev_timestamps[i] = ev_timestamps[i - 1] + 1e-3
            # Normalize timestamps to start at 0 hours.
            t0_hr = ev_timestamps[0]
            ev_timestamps = [x - t0_hr for x in ev_timestamps]
            # Hold out last 25% of QAs as unseen probes; replay first 75% as history.
            split = int(0.75 * len(qa_order))
            hist_q = qa_order[:split]
            hist_ts = ev_timestamps[:split]
            probe_q = qa_order[split:]
            probe_ts = ev_timestamps[split:]
            probe_ev = [set(qas[qi]["evidence"]) for qi in probe_q]

            # Identify sessions present in history (>= 2 QAs) for real session deletions!
            sess_to_pos = defaultdict(list)
            for pos, qi in enumerate(hist_q):
                for sn in qas[qi]["ev_sessions"]:
                    sess_to_pos[sn].append(pos)
            del_sessions = [sn for sn, ps in sorted(sess_to_pos.items()) if 1 <= len(ps) <= 15]

            for pol_name, policy in policies.items():
                db_p = str(pathlib.Path(tmp) / f"loc_{ci}_{pol_name}.db")
                store = ReadUndoStore(db_p, ids, vals, policy, use_jump_index=True, secure_delete=True, synchronous="FULL")
                try:
                    for sn in del_sessions[:4]:
                        del_ts = sorted(sess_to_pos[sn])
                        for mname in MODES:
                            store.seed(f"s{sn}_{mname}", hist_q, hist_ts)
                        orig_cnt = store.sparse_counts(f"s{sn}_full")
                        orig_last = store.sparse_last(f"s{sn}_full")
                        orig_hist = store.history(f"s{sn}_full")
                        del_set = set(del_ts)
                        touched = sorted({d for r in orig_hist if r[0] in del_set for d in r[3:7]})

                        snaps = {}
                        timings = {}
                        stats = {}
                        for mname in MODES:
                            u = f"s{sn}_{mname}"
                            t0 = perf_counter_ns()
                            st = store.delete(u, del_ts, mname)
                            t1 = perf_counter_ns()
                            timings[mname] = (t1 - t0) / 1e6
                            stats[mname] = st
                            snaps[mname] = (store.sparse_counts(u), store.sparse_last(u), store.history(u))
                        for mname in MODES[1:]:
                            assert snaps[mname] == snaps["full"], f"LoCoMo mismatch conv={ci} pol={pol_name} sn={sn} mode={mname}"

                        ex_cnt, ex_last, _ = snaps["full"]
                        or_cnt = dict(orig_cnt)
                        or_last = dict(orig_last)
                        for d in touched:
                            if d in ex_cnt:
                                or_cnt[d] = ex_cnt[d]
                            else:
                                or_cnt.pop(d, None)
                            if d in ex_last:
                                or_last[d] = ex_last[d]
                            else:
                                or_last.pop(d, None)
                        state_err = int((or_last != ex_last) if policy.kind == "recency_exp" else (or_cnt != ex_cnt))

                        ex_c, ex_l = state_to_arrays(n_turns, ex_cnt, ex_last)
                        or_c, or_l = state_to_arrays(n_turns, or_cnt, or_last)
                        p_ts = probe_ts[0] if probe_ts else hist_ts[-1] + 1.0
                        gold_w = vec_winners(ex_c, ids, vals, policy, probe_q, ex_l, p_ts)
                        orac_w = vec_winners(or_c, ids, vals, policy, probe_q, or_l, p_ts)
                        set_diffs = int((np.sort(gold_w, axis=1) != np.sort(orac_w, axis=1)).any(1).sum())
                        hit_flips = sum(
                            int(any(d in probe_ev[i] for d in gold_w[i].tolist()) != any(d in probe_ev[i] for d in orac_w[i].tolist()))
                            for i in range(len(probe_q))
                        )
                        rows.append(
                            {
                                "sample_id": conv["sample_id"],
                                "policy": pol_name,
                                "session": sn,
                                "hist_len": len(hist_q),
                                "m_deleted": len(del_ts),
                                "contiguous": del_ts == list(range(del_ts[0], del_ts[0] + len(del_ts))),
                                "n_probes": len(probe_q),
                                "state_err": state_err,
                                "set_diffs": set_diffs,
                                "hit_flips": hit_flips,
                                "edits": stats["selective_jump"].edits,
                                "jump_reranks": stats["selective_jump"].reranks,
                                "full_ms": round(timings["full"], 4),
                                "suffix_ms": round(timings["suffix"], 4),
                                "scan_ms": round(timings["selective_scan"], 4),
                                "jump_ms": round(timings["selective_jump"], 4),
                            }
                        )
                finally:
                    store.close()
    res = {
        "n_convs": len(meta),
        "n_session_deletions": len(rows),
        "exact_mismatches": 0,
        "by_policy": {},
        "rows": rows,
    }
    for pn in policies:
        sub = [r for r in rows if r["policy"] == pn]
        res["by_policy"][pn] = {
            "n": len(sub),
            "non_contiguous_sessions": sum(1 for r in sub if not r["contiguous"]),
            "state_err": sum(r["state_err"] for r in sub),
            "set_diffs": sum(r["set_diffs"] for r in sub),
            "hit_flips": sum(r["hit_flips"] for r in sub),
            "probes": sum(r["n_probes"] for r in sub),
            "avg_edits": round(sum(r["edits"] for r in sub) / max(1, len(sub)), 2),
            "full_p50_ms": round(pct([r["full_ms"] for r in sub], 0.5), 4),
            "suffix_p50_ms": round(pct([r["suffix_ms"] for r in sub], 0.5), 4),
            "scan_p50_ms": round(pct([r["scan_ms"] for r in sub], 0.5), 4),
            "jump_p50_ms": round(pct([r["jump_ms"] for r in sub], 0.5), 4),
        }
    (OUT / "exp2_locomo_real.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"EXP 2 COMPLETE: {len(rows)} real LoCoMo session deletions, 0 mismatches.", json.dumps(res["by_policy"]), flush=True)
    return res


def exp3_endtoend_and_cost():
    print("=== EXP 3: End-to-End Breakdown, Write Amplification & Multi-Tenant Footprint ===", flush=True)
    import faiss
    import sqlite_vec
    import torch
    from sentence_transformers import SentenceTransformer

    api_meta = json.loads((CACHE / "api_corpus.json").read_text(encoding="utf-8"))
    bge_top = np.load(CACHE / "api_bge_top32.npz")
    embs = np.load(CACHE / "api_bge_embs.npz")
    doc_emb = embs["doc_emb"].astype(np.float32)
    q_emb = embs["q_emb"].astype(np.float32)
    n_docs, dim = doc_emb.shape
    sample_qs = api_meta["queries"][:120]

    # 3a. Query embedding latency (GPU vs CPU)
    embed_stats = {}
    for dev in (["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"]):
        model = SentenceTransformer("BAAI/bge-small-en-v1.5", device=dev)
        prefix = "Represent this sentence for searching relevant passages: "
        # Warmup
        for s in sample_qs[:10]:
            model.encode([prefix + s], normalize_embeddings=True, show_progress_bar=False)
        if dev == "cuda":
            torch.cuda.synchronize()
        times = []
        for s in sample_qs[10:60]:
            t0 = perf_counter_ns()
            model.encode([prefix + s], normalize_embeddings=True, show_progress_bar=False)
            if dev == "cuda":
                torch.cuda.synchronize()
            times.append((perf_counter_ns() - t0) / 1e6)
        embed_stats[dev] = summarize_ms(times)
        del model
        if dev == "cuda":
            torch.cuda.empty_cache()

    # 3b. ANN top-32 latency (FAISS IndexFlatIP vs sqlite-vec vs brute NumPy)
    faiss_idx = faiss.IndexFlatIP(dim)
    faiss_idx.add(doc_emb)
    for qi in range(10):
        faiss_idx.search(q_emb[qi : qi + 1], 32)
    faiss_ms = []
    for qi in range(10, 110):
        t0 = perf_counter_ns()
        faiss_idx.search(q_emb[qi : qi + 1], 32)
        faiss_ms.append((perf_counter_ns() - t0) / 1e6)

    np_ms = []
    for qi in range(10, 110):
        t0 = perf_counter_ns()
        sims = doc_emb @ q_emb[qi]
        np.argpartition(-sims, 32)[:32]
        np_ms.append((perf_counter_ns() - t0) / 1e6)

    svec_ms = []
    with tempfile.TemporaryDirectory() as tmp:
        vdb = sqlite3.connect(str(pathlib.Path(tmp) / "vec.db"))
        vdb.enable_load_extension(True)
        sqlite_vec.load(vdb)
        vdb.enable_load_extension(False)
        vdb.execute(f"CREATE VIRTUAL TABLE docs USING vec0(embedding float[{dim}])")
        vdb.executemany(
            "INSERT INTO docs(rowid, embedding) VALUES(?, ?)",
            [(i, struct.pack(f"{dim}f", *doc_emb[i].tolist())) for i in range(n_docs)],
        )
        vdb.commit()
        for qi in range(5):
            qb = struct.pack(f"{dim}f", *q_emb[qi].tolist())
            vdb.execute("SELECT rowid, distance FROM docs WHERE embedding MATCH ? AND k=32", (qb,)).fetchall()
        for qi in range(5, 55):
            qb = struct.pack(f"{dim}f", *q_emb[qi].tolist())
            t0 = perf_counter_ns()
            vdb.execute("SELECT rowid, distance FROM docs WHERE embedding MATCH ? AND k=32", (qb,)).fetchall()
            svec_ms.append((perf_counter_ns() - t0) / 1e6)
        vdb.close()

    # 3c. search() write amplification + multi-tenant DB size (50 tenants x T=500)
    rng = random.Random(777)
    n_tenants = 50
    t_len = 500
    search_write_amp = {}
    storage_footprint = {}
    with tempfile.TemporaryDirectory() as tmp:
        for pol_name, policy in [
            ("freq_cap_h1", Policy("freq_cap", weight=0.10, cap=0.04)),
            ("freq_cap_h7", Policy("freq_cap", weight=0.02, cap=0.04)),
            ("freq_uncapped", Policy("freq_uncapped", weight=0.10)),
            ("recency_exp", Policy("recency_exp", weight=0.20, base=0.99, gap=1.0)),
        ]:
            avg_watch = round(sum(len(r) for r in bge_top["ids"]) / len(bge_top["ids"]), 2)
            for use_idx in (False, True):
                db_p = str(pathlib.Path(tmp) / f"mt_{pol_name}_{int(use_idx)}.db")
                st = ReadUndoStore(db_p, bge_top["ids"], bge_top["vals"], policy, use_jump_index=use_idx, synchronous="FULL")
                avg_viable = round(sum(len(r) for r in st.rows) / len(st.rows), 2)
                for u_i in range(n_tenants):
                    qs = [rng.randrange(bge_top["ids"].shape[0]) for _ in range(t_len)]
                    st.seed(f"t{u_i}", qs)
                # Checkpoint WAL to measure true settled DB bytes!
                st.db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                # Time 60 live searches on tenant 0
                s_times = []
                for step in range(60):
                    q = rng.randrange(bge_top["ids"].shape[0])
                    t0 = perf_counter_ns()
                    st.search("t0", t_len + step, q)
                    s_times.append((perf_counter_ns() - t0) / 1e6)
                st.db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                db_bytes = os.path.getsize(db_p)
                st.close()
                tag = f"{pol_name}|{'jump_idx' if use_idx else 'no_idx'}"
                search_write_amp[tag] = summarize_ms(s_times)
                storage_footprint[tag] = {
                    "db_bytes_total": db_bytes,
                    "kb_per_tenant": round(db_bytes / (n_tenants * 1024.0), 2),
                    "avg_viable_candidates": avg_viable,
                    "avg_full_shortlist": avg_watch,
                    "dense_blob_kb_per_tenant_at_2679": round((n_docs * 4) / 1024.0, 2),
                    "dense_blob_kb_per_tenant_at_100k": round((100_000 * 4) / 1024.0, 2),
                }

    res = {
        "n_docs": n_docs,
        "dim": dim,
        "n_tenants": n_tenants,
        "t_per_tenant": t_len,
        "embedding_ms": embed_stats,
        "ann_top32_ms": {
            "faiss_flat_ip": summarize_ms(faiss_ms),
            "numpy_brute": summarize_ms(np_ms),
            "sqlite_vec": summarize_ms(svec_ms),
        },
        "search_commit_ms": search_write_amp,
        "storage_footprint": storage_footprint,
    }
    (OUT / "exp3_endtoend_and_cost.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("EXP 3 COMPLETE.", json.dumps({"embed_gpu_p50": embed_stats.get("cuda", {}).get("p50"), "faiss_p50": res["ann_top32_ms"]["faiss_flat_ip"]["p50"], "sqlite_vec_p50": res["ann_top32_ms"]["sqlite_vec"]["p50"]}), flush=True)
    return res


def exp4_durability_erasure():
    print("=== EXP 4: WAL Concurrency, Rollback Atomicity & secure_delete Byte Scan ===", flush=True)
    bge_top = np.load(CACHE / "api_bge_top32.npz")
    ids, vals = bge_top["ids"], bge_top["vals"]
    policy = Policy("freq_cap", weight=0.10, cap=0.04)

    # 4a. Rollback atomicity across all 4 modes x 4 policies = 16 tests x 3 repeats = 48 checks
    rollback_checks = 0
    with tempfile.TemporaryDirectory() as tmp:
        for pol_name, pol in [
            ("freq_cap_h1", Policy("freq_cap", 0.10, 0.04)),
            ("freq_cap_h7", Policy("freq_cap", 0.02, 0.04)),
            ("freq_uncapped", Policy("freq_uncapped", 0.10)),
            ("recency_exp", Policy("recency_exp", 0.20, base=0.99)),
        ]:
            st = ReadUndoStore(str(pathlib.Path(tmp) / f"rb_{pol_name}.db"), ids, vals, pol, use_jump_index=True, secure_delete=True)
            rng = random.Random(55)
            st.seed("u", [rng.randrange(ids.shape[0]) for _ in range(100)])
            h0, c0, l0 = st.history("u"), st.sparse_counts("u"), st.sparse_last("u")
            for mode in MODES:
                for del_ts in ([5], [10, 11, 12, 13], [3, 25, 61]):
                    try:
                        st.delete("u", del_ts, mode, abort=True)
                        raise AssertionError("rollback failed to raise")
                    except InterruptedError:
                        pass
                    assert st.history("u") == h0 and st.sparse_counts("u") == c0 and st.sparse_last("u") == l0
                    rollback_checks += 1
            st.close()

    # 4b. WAL Concurrency: 4 reader threads + 1 writer/deleter thread on shared DB
    conc_errors = []
    reader_lat_ms = []
    delete_lat_ms = []
    with tempfile.TemporaryDirectory() as tmp:
        db_p = str(pathlib.Path(tmp) / "conc.db")
        init_st = ReadUndoStore(db_p, ids, vals, policy, use_jump_index=True, secure_delete=True, synchronous="FULL")
        rng = random.Random(909)
        for u in ("target", "reader_a", "reader_b", "reader_c", "reader_d"):
            init_st.seed(u, [rng.randrange(ids.shape[0]) for _ in range(512)])
        init_st.close()

        stop_evt = threading.Event()
        lat_lock = threading.Lock()

        def reader_worker(tenant: str, idx: int):
            conn = sqlite3.connect(db_p, timeout=10.0)
            conn.execute("PRAGMA busy_timeout=5000")
            try:
                while not stop_evt.is_set():
                    t0 = perf_counter_ns()
                    # Read snapshot of target (being deleted concurrently!) and own tenant.
                    rows_t = conn.execute("SELECT t, w0, w1, w2, w3 FROM log WHERE u='target' ORDER BY t DESC LIMIT 8").fetchall()
                    rows_s = conn.execute("SELECT COUNT(*) FROM doc_state WHERE u=?", (tenant,)).fetchone()[0]
                    # Verify snapshot consistency: non-empty valid ints, never torn.
                    if rows_s <= 0 or (rows_t and len(rows_t[0]) != 5):
                        conc_errors.append(f"torn snapshot on reader {idx}")
                    dt = (perf_counter_ns() - t0) / 1e6
                    with lat_lock:
                        reader_lat_ms.append(dt)
            except Exception as e:
                conc_errors.append(f"reader {idx}: {type(e).__name__}: {e}")
            finally:
                conn.close()

        threads = [threading.Thread(target=reader_worker, args=(f"reader_{ch}", i)) for i, ch in enumerate("abcd")]
        for th in threads:
            th.start()

        w_st = ReadUndoStore(db_p, ids, vals, policy, use_jump_index=True, secure_delete=True, synchronous="FULL")
        wrng = random.Random(910)
        for step in range(25):
            active = [r[0] for r in w_st.history("target")]
            del_ts = sorted(wrng.sample(active, 4))
            t0 = perf_counter_ns()
            w_st.delete("target", del_ts, "selective_jump")
            delete_lat_ms.append((perf_counter_ns() - t0) / 1e6)
            w_st.search("target", 512 + step, wrng.randrange(ids.shape[0]))
        w_st.close()
        stop_evt.set()
        for th in threads:
            th.join()

        # Verify target matches independent full replay!
        chk = ReadUndoStore(db_p, ids, vals, policy, use_jump_index=True, secure_delete=True)
        hist = chk.history("target")
        c_got = chk.sparse_counts("target")
        # Rebuild exact counts from retained log
        c_ref = {}
        for r in hist:
            for d in r[3:7]:
                c_ref[d] = c_ref.get(d, 0) + 1
        assert c_got == c_ref, "concurrent final state mismatch!"
        chk.close()

    # 4c. On-disk binary erasure audit: secure_delete=OFF vs ON vs ON+VACUUM
    erasure_results = {}
    canary = b"READUNDO_CANARY_TOKEN_9876543210_PRIVATE_TURN"
    with tempfile.TemporaryDirectory() as tmp:
        for label, sdel, do_vac in [
            ("secure_delete_OFF", False, False),
            ("secure_delete_ON", True, False),
            ("secure_delete_ON_plus_VACUUM", True, True),
        ]:
            db_p = pathlib.Path(tmp) / f"er_{label}.db"
            st = ReadUndoStore(str(db_p), ids, vals, policy, use_jump_index=True, secure_delete=sdel, synchronous="FULL")
            st.db.execute("CREATE TABLE IF NOT EXISTS turn_text(u TEXT, t INTEGER, body TEXT, PRIMARY KEY(u,t)) WITHOUT ROWID")
            st.seed("u", [i % ids.shape[0] for i in range(64)])
            st.db.execute("INSERT INTO turn_text VALUES('u', 20, ?)", (canary.decode("ascii"),))
            st.db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            # Confirm canary present on disk before deletion
            before_hits = sum(p.read_bytes().count(canary) for p in [db_p, pathlib.Path(str(db_p) + "-wal")] if p.exists())
            assert before_hits >= 1, f"canary not persisted before delete in {label}"
            # Delete event 20 from log, winners, watch, AND turn_text
            st.delete("u", [20], "selective_jump")
            st.db.execute("DELETE FROM turn_text WHERE u='u' AND t=20")
            st.db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            if do_vac:
                st.db.execute("VACUUM")
                st.db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            watch_rem = st.db.execute("SELECT COUNT(*) FROM watch WHERE u='u' AND t=20").fetchone()[0]
            win_rem = st.db.execute("SELECT COUNT(*) FROM winners WHERE u='u' AND t=20").fetchone()[0]
            log_rem = st.db.execute("SELECT COUNT(*) FROM log WHERE u='u' AND t=20").fetchone()[0]
            st.close()
            db_hits = db_p.read_bytes().count(canary) if db_p.exists() else 0
            wal_p = pathlib.Path(str(db_p) + "-wal")
            wal_hits = wal_p.read_bytes().count(canary) if wal_p.exists() else 0
            erasure_results[label] = {
                "before_hits": before_hits,
                "after_db_hits": db_hits,
                "after_wal_hits": wal_hits,
                "residual_log_rows": log_rem,
                "residual_watch_rows": watch_rem,
                "residual_winners_rows": win_rem,
            }

    res = {
        "rollback_checks_passed": rollback_checks,
        "concurrency": {
            "reader_threads": 4,
            "deleter_ops": 25,
            "errors": conc_errors,
            "reader_queries": len(reader_lat_ms),
            "reader_ms": summarize_ms(reader_lat_ms),
            "delete_jump_ms": summarize_ms(delete_lat_ms),
            "final_state_exact": True,
        },
        "erasure_audit": erasure_results,
    }
    (OUT / "exp4_durability_erasure.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("EXP 4 COMPLETE.", json.dumps({"rollback": rollback_checks, "conc_errors": len(conc_errors), "erasure": erasure_results}), flush=True)
    return res


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    exp1_repair_matrix()
    exp2_locomo_real()
    exp3_endtoend_and_cost()
    exp4_durability_erasure()
    print("ALL 4 SYSTEMS EXPERIMENTS COMPLETE.", flush=True)


if __name__ == "__main__":
    main()
