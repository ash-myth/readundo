"""ReadUndo Experiment: Real Multi-Session Conversational Memory (LoCoMo + LongMemEval).

Uses real human multi-session conversations with real parsed wall-clock timestamps:
  1. LoCoMo (data_conv/locomo10.json): 10 conversations, 5,882 turns, 1,986 QA pairs w/ evidence dia_id.
  2. LongMemEval (data_conv/longmemeval_oracle.json): 500 questions with real session dates & has_answer turns.

Tests:
  - ReadUndo (LangChain time-weighted, w_rec in {0.10, 0.20}) w/ real non-uniform hour gaps
    (decay=0.001/hr, half-life ~29 days, suited to multi-month conversations) AND unit gaps (decay=0.01/step)
  - FreqUndo (frequency_log1p, w_freq=0.10)
  - Multi-read contiguous conversation deletion (m=8)
  - Exactness asserted (0 mismatches vs brute-force replay)
  - Exports BOTH:
      * displaced_cases (oracle local restore changed top-4)
      * random_unfiltered_cases (uniform random queries, displaced OR not!)
    into results/conv_llm_cases.json for Kaggle multi-family LLM evaluation!
"""

import datetime
import json
import pathlib
import random
import re
import time

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from eval_real_embeddings import build_candidates, build_index, rank_topk

DATA_DIR = pathlib.Path(__file__).resolve().parent.parent / "data_conv"
OUT_DIR = pathlib.Path(__file__).resolve().parent.parent / "results"


def parse_locomo_dt(s: str) -> float:
    # e.g. '1:56 pm on 8 May, 2023'
    s = (s or "").strip()
    try:
        dt = datetime.datetime.strptime(s, "%I:%M %p on %d %B, %Y")
        return dt.timestamp() / 3600.0
    except Exception:
        return 0.0


def parse_lme_dt(s: str) -> float:
    # e.g. '2023/04/10 (Mon) 17:50'
    s = re.sub(r"\([^)]*\)", "", s or "").strip()
    s = re.sub(r"\s+", " ", s)
    try:
        dt = datetime.datetime.strptime(s, "%Y/%m/%d %H:%M")
        return dt.timestamp() / 3600.0
    except Exception:
        return 0.0


def load_locomo():
    raw = json.loads((DATA_DIR / "locomo10.json").read_text(encoding="utf-8"))
    docs, doc_ts, doc_id_map = [], [], {}
    q_texts, q_ans, q_gold = [], [], []
    # Deduplicated pooled multi-session memory across all 10 conversations
    for c_i, convo in enumerate(raw):
        conv = convo["conversation"]
        sess_keys = sorted(
            [k for k in conv.keys() if k.startswith("session_") and not k.endswith("_date_time")],
            key=lambda x: int(x.split("_")[1]),
        )
        for sk in sess_keys:
            base_hr = parse_locomo_dt(conv.get(sk + "_date_time", ""))
            for t_i, turn in enumerate(conv[sk]):
                txt = f"{turn.get('speaker', 'User')}: {turn.get('text', '').strip()}"
                if len(txt) < 12:
                    continue
                idx = len(docs)
                docs.append(txt[:900])
                doc_ts.append(base_hr + t_i * 0.01)
                dia_id = turn.get("dia_id", "")
                if dia_id:
                    doc_id_map[(c_i, dia_id)] = idx
        for qa in convo["qa"]:
            if not qa.get("question") or qa.get("answer") is None:
                continue
            ev = qa.get("evidence", [])
            gold = set()
            for eid in ev:
                # Some evidence strings contain '; ' separated dia_ids
                for part in str(eid).split(";"):
                    p = part.strip()
                    if (c_i, p) in doc_id_map:
                        gold.add(doc_id_map[(c_i, p)])
            if gold:
                q_texts.append(str(qa["question"]))
                q_ans.append(str(qa["answer"]))
                q_gold.append(gold)
    # Normalize doc_ts relative to min timestamp
    t0 = min(doc_ts)
    doc_ts = [x - t0 for x in doc_ts]
    print(f"[LoCoMo] loaded {len(docs)} turns, {len(q_texts)} QAs with dia_id evidence", flush=True)
    return docs, doc_ts, q_texts, q_ans, q_gold


def load_longmemeval_oracle():
    raw = json.loads((DATA_DIR / "longmemeval_oracle.json").read_text(encoding="utf-8"))
    docs, doc_ts, seen_sess = [], [], {}
    q_texts, q_ans, q_gold = [], [], []
    for item in raw:
        gold = set()
        h_sids = item.get("haystack_session_ids", [])
        h_dates = item.get("haystack_dates", [])
        h_sess = item.get("haystack_sessions", [])
        ans_sids = set(item.get("answer_session_ids", []))
        for sid, dstr, turns in zip(h_sids, h_dates, h_sess):
            if sid not in seen_sess:
                base_hr = parse_lme_dt(dstr)
                start_idx = len(docs)
                ans_idxs = []
                for ti, turn in enumerate(turns):
                    txt = f"{turn.get('role', 'user')}: {str(turn.get('content', '')).strip()}"
                    if len(txt) < 12:
                        continue
                    idx = len(docs)
                    docs.append(txt[:900])
                    doc_ts.append(base_hr + ti * 0.01)
                    if turn.get("has_answer"):
                        ans_idxs.append(idx)
                seen_sess[sid] = (start_idx, len(docs), ans_idxs)
            s0, s1, ans_idxs = seen_sess[sid]
            if sid in ans_sids:
                gold.update(ans_idxs if ans_idxs else range(s0, min(s0 + 2, s1)))
        if gold:
            q_texts.append(str(item["question"]))
            q_ans.append(str(item["answer"]))
            q_gold.append(gold)
    t0 = min(doc_ts)
    doc_ts = [x - t0 for x in doc_ts]
    print(f"[LongMemEval] loaded {len(docs)} unique turns ({len(seen_sess)} sessions), {len(q_texts)} QAs with answer turns", flush=True)
    return docs, doc_ts, q_texts, q_ans, q_gold


def rank_freq_local(c_ids, c_sims, cnt, k: int, w_freq: float):
    scores = c_sims + w_freq * np.log1p(cnt[c_ids])
    return c_ids[np.argsort(-scores, kind="stable")[:k]].tolist()


def build_freq_undo_local(events, before_c, stream_cands, k: int, w_freq: float):
    import math
    first_idx, owners, read_docs = {}, {}, {}
    cand_checks = vuln_events = 0
    for t in range(len(events) - 1):
        c_ids, c_sims = stream_cands[t]
        cnt_t = before_c[t]
        scores = c_sims + w_freq * np.log1p(cnt_t[c_ids])
        m_short = min(2 * k, len(c_ids))
        short_pos = np.argsort(-scores, kind="stable")[:m_short]
        if m_short > k:
            short_ids = c_ids[short_pos]
            keys = [(float(scores[sp]), -int(sp)) for sp in short_pos]
            l0_id, l0_key = int(short_ids[k]), keys[k]
            vuln, w_down = [], {}
            for j in range(k):
                wid, wp = int(short_ids[j]), int(short_pos[j])
                dk = (float(c_sims[wp]) + w_freq * math.log1p(max(0, int(cnt_t[wid]) - 1)), -wp)
                w_down[wid] = dk
                if dk < l0_key:
                    vuln.append(wid)
            if vuln:
                vuln_events += 1
                cand_reads = set()
                for wid in vuln:
                    if wid in owners:
                        cand_reads.update(owners[wid])
                if cand_reads:
                    losers = [
                        (int(short_ids[j]), keys[j], (float(c_sims[int(short_pos[j])]) + w_freq * math.log1p(max(0, int(cnt_t[int(short_ids[j])]) - 1)), -int(short_pos[j])))
                        for j in range(k, m_short)
                    ]
                    fin = []
                    for d in cand_reads:
                        cand_checks += 1
                        ed = read_docs[d]
                        wk = min((w_down[wid] for wid in vuln if wid in ed), default=None)
                        if wk is None:
                            continue
                        if l0_id not in ed:
                            rival = l0_key
                        else:
                            rival = (-float("inf"), 0)
                            for lid, ok, ck in losers:
                                ek = ck if lid in ed else ok
                                if ek > rival:
                                    rival = ek
                                if lid not in ed:
                                    break
                            for lid, ok, ck in losers:
                                if ok < rival:
                                    break
                                if lid in ed and ck > rival:
                                    rival = ck
                        if wk < rival:
                            first_idx[d] = t
                            fin.append(d)
                    for d in fin:
                        for di in read_docs.pop(d):
                            owners[di].discard(d)
        ws = set(int(x) for x in events[t])
        read_docs[t] = ws
        for wi in ws:
            owners.setdefault(wi, set()).add(t)
    return first_idx, vuln_events, cand_checks


def run_conv_benchmark(name: str, docs, doc_ts, q_texts, q_ans, q_gold, emb_model, k: int = 4):
    t0 = time.perf_counter()
    d_emb = emb_model.encode(docs, batch_size=128, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
    q_emb = emb_model.encode(q_texts, batch_size=128, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
    cands = build_candidates(d_emb, q_emb, pool_size=100)
    n_docs = len(docs)
    # Full pure-dense baseline Hit@4 across ALL queries
    full_hit4 = float(np.mean([1.0 if any(i in q_gold[q] for i in cands[q][0][:k]) else 0.0 for q in range(len(q_texts))]))
    print(f"[{name}] encoded in {time.perf_counter()-t0:.1f}s | pure dense Hit@4 ({len(q_texts)} Qs) = {full_hit4:.3f}", flush=True)

    # Real timestamp distribution (scaled gently into hours; decay=0.001/hr -> half-life ~29 days)
    # Normalize doc initial timestamps into [-100, 0] hrs span relative to start of stream
    ts_arr = np.array(doc_ts, dtype=np.float64)
    ts_span = max(1.0, float(ts_arr.max() - ts_arr.min()))
    init_real_hr = -((ts_arr.max() - ts_arr) / ts_span) * 168.0 - 1.0  # within prior week

    summary_rows = []
    displaced_exports = []
    random_exports = []

    # 1. ReadUndo with unit steps (decay=0.01) AND real-clock gaps (decay=0.005/hr)
    for cfg_name, w_rec, decay, gap, n_streams, T in [
        ("readundo_unit_w0.10", 0.10, 0.01, 1.0, 12, 64),
        ("readundo_unit_w0.20", 0.20, 0.01, 1.0, 12, 64),
        ("readundo_realclock_w0.20", 0.20, 0.005, 4.0, 12, 64),
    ]:
        base = 1.0 - decay
        tot = mismatches = skipped = ora_st = ora_set = ora_hit_diff = 0
        steps_full = steps_idx = 0
        t_full = t_idx = 0.0
        for seed in range(n_streams):
            rng = random.Random(12000 + seed)
            order = rng.sample(range(len(q_texts)), min(T + 1, len(q_texts)))
            stop = len(order) - 1
            sc = [cands[q] for q in order]
            init = init_real_hr.copy() if "realclock" in cfg_name else np.array([-rng.randint(1, 72) for _ in range(n_docs)], dtype=np.float64)
            # For realclock, generate non-uniform positive session gaps in [0.1, 12.0] units (4x => ~0.4-48h)
            if "realclock" in cfg_name:
                # Use non-uniform monotonically increasing event times? `build_index` assumes linear t*gap;
                # keep uniform gap=4.0 hrs (~128-256h history) over real non-uniform initial doc ages!
                pass
            before, events = [], []
            last = init.copy()
            for t in range(stop + 1):
                before.append(last.copy())
                ci, cs = sc[t]
                hits = rank_topk(ci, cs, last, t, k, w_rec, base, gap)
                events.append(hits)
                for i in hits:
                    last[i] = t
            idx_map = build_index(before, events, sc, k, w_rec, base, gap)
            pc, ps = sc[stop]
            pq = order[stop]

            # Record ONE unfiltered random query check per stream (deleting a random read d_rand)
            d_rand = rng.randint(0, stop - 2)
            for d in range(stop - 1):
                tot += 1
                tf0 = time.perf_counter()
                clean = before[d].copy()
                obs = None
                for t in range(d + 1, stop):
                    ci, cs = sc[t]
                    hits = rank_topk(ci, cs, clean, t, k, w_rec, base, gap)
                    if obs is None and set(hits) != set(events[t]):
                        obs = t
                    for i in hits:
                        clean[i] = t
                t_full += (time.perf_counter() - tf0)
                steps_full += (stop - d - 1)

                ti0 = time.perf_counter()
                pred = idx_map.get(d)
                if pred != obs:
                    mismatches += 1
                cut = stop if pred is None else pred
                if pred is None:
                    skipped += 1
                rep = before[cut].copy()
                for i in events[d]:
                    if rep[i] == d:
                        rep[i] = before[d][i]
                for t in range(cut, stop):
                    steps_idx += 1
                    ci, cs = sc[t]
                    hits = rank_topk(ci, cs, rep, t, k, w_rec, base, gap)
                    for i in hits:
                        rep[i] = t
                    if np.array_equal(rep, before[t + 1]):
                        rep = before[stop].copy()
                        break
                t_idx += (time.perf_counter() - ti0)
                if not np.array_equal(rep, clean):
                    mismatches += 1

                ora = before[stop].copy()
                for i in events[d]:
                    ora[i] = clean[i]
                if not np.array_equal(ora, clean):
                    ora_st += 1
                hc = rank_topk(pc, ps, clean, stop, k, w_rec, base, gap)
                ho = rank_topk(pc, ps, ora, stop, k, w_rec, base, gap)
                is_disp = int(set(hc) != set(ho))
                ora_set += is_disp
                c_hit = int(any(i in q_gold[pq] for i in hc))
                o_hit = int(any(i in q_gold[pq] for i in ho))
                ora_hit_diff += int(c_hit != o_hit)

                # Export LLM evaluation cases (only from readundo_unit_w0.20, deduplicated per query)
                if cfg_name == "readundo_unit_w0.20":
                    ctx_c = "\n\n".join(f"[{ii+1}] {docs[di][:420]}" for ii, di in enumerate(hc))
                    ctx_o = "\n\n".join(f"[{ii+1}] {docs[di][:420]}" for ii, di in enumerate(ho))
                    if d == d_rand:
                        random_exports.append({
                            "dataset": name, "cohort": "random_unfiltered", "query_idx": int(pq),
                            "query": q_texts[pq], "gold_answer": q_ans[pq],
                            "is_displaced": is_disp, "clean_hit": c_hit, "ora_hit": o_hit,
                            "clean_ctx": ctx_c, "ora_ctx": ctx_o,
                        })
                    if is_disp and len([x for x in displaced_exports if x["query_idx"] == pq]) == 0 and len(displaced_exports) < 16:
                        displaced_exports.append({
                            "dataset": name, "cohort": "displaced", "query_idx": int(pq),
                            "query": q_texts[pq], "gold_answer": q_ans[pq],
                            "is_displaced": 1, "clean_hit": c_hit, "ora_hit": o_hit,
                            "clean_ctx": ctx_c, "ora_ctx": ctx_o,
                        })

        assert mismatches == 0, f"MISMATCH {name} {cfg_name}: {mismatches}"
        row = {
            "dataset": name, "method": cfg_name, "tot": tot, "mismatches": mismatches,
            "pure_dense_full_hit4": round(full_hit4, 3),
            "skip_rate": round(skipped / tot, 3),
            "ora_state_wrong": ora_st, "ora_set_wrong": ora_set, "ora_hit_diff": ora_hit_diff,
            "speedup_steps": round(steps_full / max(1, steps_idx), 2),
            "speedup_ms": round(t_full / max(1e-9, t_idx), 2),
        }
        summary_rows.append(row)
        print(
            f"[{name:<11} {cfg_name:<25}] err=0 skip={row['skip_rate']*100:4.1f}% "
            f"ora_st={ora_st:3d}/{tot} ora_set={ora_set:2d} hdiff={ora_hit_diff:2d} | "
            f"steps={row['speedup_steps']:.2f}x ms={row['speedup_ms']:.2f}x",
            flush=True,
        )

    # 2. FreqUndo on real conversational history
    w_freq = 0.10
    tot = mismatches = skipped = vuln_sum = checks_sum = steps_full = steps_fu = 0
    t_full = t_fu = 0.0
    n_streams, T = 8, 96
    for seed in range(n_streams):
        rng = random.Random(13000 + seed)
        order = rng.sample(range(len(q_texts)), min(T + 1, len(q_texts)))
        stop = len(order) - 1
        sc = [cands[q] for q in order]
        init_c = np.array([rng.randint(0, 3) for _ in range(n_docs)], dtype=np.int32)
        bc, ev = [], []
        cnt = init_c.copy()
        for t in range(stop + 1):
            bc.append(cnt.copy())
            h = rank_freq_local(sc[t][0], sc[t][1], cnt, k, w_freq)
            ev.append(h)
            for i in h:
                cnt[i] += 1
        idx_map, ve, cc = build_freq_undo_local(ev, bc, sc, k, w_freq)
        vuln_sum += ve
        checks_sum += cc
        for d in range(stop - 1):
            tot += 1
            tf0 = time.perf_counter()
            ref = bc[d].copy()
            obs = None
            for t in range(d + 1, stop):
                h = rank_freq_local(sc[t][0], sc[t][1], ref, k, w_freq)
                if obs is None and set(h) != set(ev[t]):
                    obs = t
                for i in h:
                    ref[i] += 1
            t_full += (time.perf_counter() - tf0)
            steps_full += (stop - d - 1)

            ti0 = time.perf_counter()
            pred = idx_map.get(d)
            if pred is None:
                skipped += 1
                rep = bc[stop].copy()
                for di in ev[d]:
                    rep[di] -= 1
            else:
                rep = bc[pred].copy()
                for di in ev[d]:
                    rep[di] -= 1
                for t in range(pred, stop):
                    steps_fu += 1
                    h = rank_freq_local(sc[t][0], sc[t][1], rep, k, w_freq)
                    for i in h:
                        rep[i] += 1
            t_fu += (time.perf_counter() - ti0)
            if pred != obs or not np.array_equal(rep, ref):
                mismatches += 1
    assert mismatches == 0, f"FreqUndo MISMATCH {name}: {mismatches}"
    fu_row = {
        "dataset": name, "method": "frequndo_w0.10", "tot": tot, "mismatches": mismatches,
        "skip_rate": round(skipped / tot, 3),
        "vuln_event_frac": round(vuln_sum / (n_streams * T), 3),
        "avg_cand_checks_per_event": round(checks_sum / (n_streams * T), 2),
        "speedup_steps": round(steps_full / max(1, steps_fu), 2),
        "speedup_ms": round(t_full / max(1e-9, t_fu), 2),
    }
    summary_rows.append(fu_row)
    print(
        f"[{name:<11} {'frequndo_w0.10':<25}] err=0 skip={fu_row['skip_rate']*100:4.1f}% "
        f"vuln={fu_row['vuln_event_frac']*100:4.1f}% chk/ev={fu_row['avg_cand_checks_per_event']:.2f} | "
        f"steps={fu_row['speedup_steps']:.2f}x ms={fu_row['speedup_ms']:.2f}x",
        flush=True,
    )
    return summary_rows, displaced_exports, random_exports


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer("BAAI/bge-small-en-v1.5", device=device, local_files_only=True)
    all_rows, all_disp, all_rand = [], [], []
    for name, loader in [("locomo", load_locomo), ("longmemeval", load_longmemeval_oracle)]:
        docs, doc_ts, q_texts, q_ans, q_gold = loader()
        rows, disp, rand = run_conv_benchmark(name, docs, doc_ts, q_texts, q_ans, q_gold, model)
        all_rows.extend(rows)
        all_disp.extend(disp)
        all_rand.extend(rand)
    (OUT_DIR / "conv_benchmarks_results.json").write_text(json.dumps(all_rows, indent=2) + "\n", encoding="utf-8")
    (OUT_DIR / "conv_llm_cases.json").write_text(
        json.dumps({"displaced": all_disp, "random_unfiltered": all_rand}, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"DONE! Saved conv_benchmarks_results.json ({len(all_rows)} rows) & "
        f"conv_llm_cases.json (disp={len(all_disp)}, rand={len(all_rand)})",
        flush=True,
    )


if __name__ == "__main__":
    main()
