"""Comprehensive verification script for ReadUndo-Verification.md (Sections 1 & 2).

Verifies:
  1. SQLite subquery LIMIT behavior on SQLite version in use (10 qualifying rows, LIMIT 3),
     and truncation-safe counting for h=1, delta=-2 on original counts 2, 3, and 10
     (both ranking effective counts 0, 1, 1 and persistent raw count 8).
  2. Timeline preservation & full table invariants (log, doc_state, watch, winners) vs
     clean rebuild across:
       - multiple deletions of the same document
       - a recency difference that heals and recurs
       - a rank-only change (identical top-4 set, different ordering)
       - two documents scheduling the same future event
       - timestamp ties broken deterministically
       - deleted event never reranked as retained
  3. LoCoMo deletion semantics: prints one real session ID, two removed read IDs with a
     retained intervening read, timestamp mapping, multi-session membership, and counts of
     unique session requests vs 68/80 non-contiguous policy trials.
  4. Exact recomputation of all JSON numbers, unrounded ratios, per-policy comparable
     denominators (128 probes/trial), posting/seek/scan separation, KB vs KiB, and
     complete scaling table (T=256..8,192) with P50, P95, n, and pair win counts.
  5. Canary wal_checkpoint(TRUNCATE) return tuple & concurrent reader single-transaction
     snapshot test (re-run explicitly with BEGIN read snapshot!).
"""
from __future__ import annotations

import json
import pathlib
import random
import sqlite3
import statistics
import sys
import tempfile
import threading
from collections import defaultdict
from time import perf_counter_ns

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from readundo_store import Policy, ReadUndoStore

RES = HERE / "results"
CACHE = HERE / "cache"


def normalize_tables(store: ReadUndoStore, user: str):
    log = store.db.execute(
        "SELECT t, q, ts, w0, w1, w2, w3 FROM log WHERE u=? ORDER BY t", (user,)
    ).fetchall()
    ds = store.db.execute(
        "SELECT doc_id, cnt, last_t, last_ts FROM doc_state WHERE u=? ORDER BY doc_id", (user,)
    ).fetchall()
    wt = store.db.execute(
        "SELECT doc_id, t FROM watch WHERE u=? ORDER BY doc_id, t", (user,)
    ).fetchall()
    wn = store.db.execute(
        "SELECT doc_id, t, ts FROM winners WHERE u=? ORDER BY doc_id, t", (user,)
    ).fetchall()
    return log, ds, wt, wn


def assert_matches_clean_rebuild(store: ReadUndoStore, user: str, ids, vals, policy: Policy, label: str):
    got = normalize_tables(store, user)
    kept_q = [r[1] for r in got[0]]
    kept_t = [r[0] for r in got[0]]
    kept_ts = [r[2] for r in got[0]]
    # Build fresh tenant with exact same retained queries and timestamps mapped onto original t IDs.
    with tempfile.TemporaryDirectory() as tmp:
        ref = ReadUndoStore(str(pathlib.Path(tmp) / "ref.db"), ids, vals, policy, use_jump_index=True)
        # Replay directly using exact original event IDs via search() so t matches 1:1.
        for t, q, ts in zip(kept_t, kept_q, kept_ts):
            ref.search("r", t, q, ev_ts=ts)
        want = normalize_tables(ref, "r")
        ref.close()
    assert got[0] == want[0], f"{label}: log mismatch\ngot={got[0]}\nwant={want[0]}"
    assert got[1] == want[1], f"{label}: doc_state mismatch\ngot={got[1]}\nwant={want[1]}"
    assert got[2] == want[2], f"{label}: watch mismatch"
    assert got[3] == want[3], f"{label}: winners mismatch"


def section1_limit_and_counts():
    print("=== 1A. SQLITE LIMIT BEHAVIOR & TRUNCATION-SAFE COUNTING ===")
    print("SQLite version:", sqlite3.sqlite_version)
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE winners(u TEXT, doc_id INT, t INT, ts REAL, PRIMARY KEY(u, doc_id, t)) WITHOUT ROWID")
    conn.executemany("INSERT INTO winners VALUES('u', 7, ?, ?)", [(i, float(i)) for i in range(10)])
    outer = conn.execute("SELECT COUNT(*) FROM winners WHERE u='u' AND doc_id=7 AND t<100 LIMIT 3").fetchone()[0]
    inner = conn.execute("SELECT COUNT(*) FROM (SELECT 1 FROM winners WHERE u='u' AND doc_id=7 AND t<100 LIMIT 3)").fetchone()[0]
    print(f"  10 qualifying rows: outer LIMIT 3 -> {outer}; subquery LIMIT 3 -> {inner}")
    conn.close()

    # Test h=1, delta=-2 on original counts 2, 3, and 10
    for orig_c in (2, 3, 10):
        # Single doc 0 winning orig_c times (docs 2,3,4 fill slots 2-4); doc 1 has 0 wins!
        # Then query 1 pits doc 0 (0.50) vs doc 1 (0.52) with margin 0.02 < cap 0.04.
        ids = np.array([[0, 2, 3, 4, 1], [1, 0, 2, 3, 4]], dtype=np.int32)
        vals = np.array([[0.9, 0.5, 0.4, 0.3, 0.1], [0.52, 0.50, 0.4, 0.3, 0.2]], dtype=np.float64)
        pol = Policy("freq_cap", weight=0.10, cap=0.04)
        with tempfile.TemporaryDirectory() as tmp:
            st = ReadUndoStore(str(pathlib.Path(tmp) / "lim.db"), ids, vals, pol, use_jump_index=True)
            try:
                qs = [0] * orig_c + [1]
                st.seed("u", qs)
                st.delete("u", [0, 1], "selective_jump")
                assert_matches_clean_rebuild(st, "u", ids, vals, pol, f"limit_orig_{orig_c}")
                raw_cnt = st.sparse_counts("u").get(0, 0)
                q1_row = [r for r in st.history("u") if r[0] == orig_c][0]
                eff_rank = 1 if (orig_c - 2) >= 1 else 0
                raw_before_q1 = raw_cnt - 1
                assert raw_before_q1 == orig_c - 2, f"expected {orig_c-2}, got {raw_before_q1}"
                expected_doc0_first = eff_rank == 1
                got_doc0_first = (q1_row[3] == 0)
                assert got_doc0_first == expected_doc0_first
                print(f"  orig_c={orig_c}, delta=-2: rank_eff={eff_rank}, doc0_first={got_doc0_first}, persistent_raw_before_q1={raw_before_q1}, raw_final={raw_cnt} [PASS]")
            finally:
                st.close()


def section1_invariants():
    print("=== 1B. TIMELINE & AUXILIARY TABLE INVARIANTS ===")
    pol_f = Policy("freq_cap", weight=0.10, cap=0.04)
    pol_r = Policy("recency_exp", weight=0.20, base=0.90, gap=1.0)

    # (1) Rank-only change (identical top-4 set, swapped order) + multiple deletions of same doc + two docs scheduling same event
    ids = np.array([
        [0, 2, 3, 4, 1],  # q0: promotes 0,2,3,4 (NOT 1!)
        [4, 0, 2, 3, 1],  # q1: promotes 4,0,2,3
        [1, 0, 2, 3, 4],  # q2: doc 0 (0.50+0.04) beats doc 1 (0.52) iff doc 0 has >=1 win!
    ], dtype=np.int32)
    vals = np.array([
        [0.9, 0.8, 0.7, 0.6, 0.1],
        [0.9, 0.8, 0.7, 0.6, 0.1],
        [0.52, 0.50, 0.4, 0.3, 0.2],
    ], dtype=np.float64)
    with tempfile.TemporaryDirectory() as tmp:
        st = ReadUndoStore(str(pathlib.Path(tmp) / "inv1.db"), ids, vals, pol_f, use_jump_index=True)
        try:
            st.seed("u", [0, 0, 2])
            before_q2 = st.history("u")[-1][3:7]
            st.delete("u", [0, 1], "selective_jump")
            after_q2 = st.history("u")[-1][3:7]
            assert set(before_q2) == set(after_q2) and before_q2 != after_q2, (before_q2, after_q2)
            assert_matches_clean_rebuild(st, "u", ids, vals, pol_f, "rank_only_change")
            print(f"  Rank-only swap {before_q2} -> {after_q2} persisted & watch/winners match rebuild [PASS]")
        finally:
            st.close()

    # (2) Recency difference that heals and recurs + non-contiguous deletion + timestamp ties
    ids2 = np.array([
        [0, 1, 2, 3, 4],
        [5, 0, 1, 2, 3],
        [0, 5, 1, 2, 3],
        [2, 0, 1, 3, 4],
    ], dtype=np.int32)
    vals2 = np.array([
        [0.50, 0.48, 0.47, 0.46, 0.45],
        [0.50, 0.49, 0.48, 0.47, 0.46],
        [0.51, 0.50, 0.48, 0.47, 0.46],
        [0.52, 0.44, 0.43, 0.42, 0.41],
    ], dtype=np.float64)
    with tempfile.TemporaryDirectory() as tmp:
        st = ReadUndoStore(str(pathlib.Path(tmp) / "inv2.db"), ids2, vals2, pol_r, use_jump_index=True)
        # Tied timestamps on consecutive events (2.0, 2.0) + heal at t=2 + recur via delete t=4!
        st.seed("u", [0, 1, 2, 3, 0, 2, 1], timestamps=[1.0, 2.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        st.delete("u", [0, 4], "selective_jump")
        assert_matches_clean_rebuild(st, "u", ids2, vals2, pol_r, "recency_heal_recur_tie")
        kept_ts = [r[0] for r in st.history("u")]
        assert 0 not in kept_ts and 4 not in kept_ts
        print("  Recency heal+recur + non-contiguous + tied timestamps + deleted-not-reranked [PASS]")
        st.close()

    # (3) 40 randomized full-4-table rebuild checks (log, doc_state, watch, winners!) across all 3 policy kinds
    rng = random.Random(2026)
    rng_np = np.random.default_rng(2026)
    raw = np.round(rng_np.uniform(0.20, 0.45, size=(20, 30)), 3)
    ord_i = np.argsort(-raw, axis=1, kind="stable")[:, :12].astype(np.int32)
    ord_v = np.take_along_axis(raw, ord_i, axis=1).astype(np.float64)
    checked = 0
    for pname, pol in [
        ("freq_cap_h1", pol_f),
        ("freq_uncapped", Policy("freq_uncapped", weight=0.10)),
        ("recency_exp", pol_r),
    ]:
        with tempfile.TemporaryDirectory() as tmp:
            st = ReadUndoStore(str(pathlib.Path(tmp) / f"rb_{pname}.db"), ord_i, ord_v, pol, use_jump_index=True)
            for ep in range(4):
                T = 24
                qs = [rng.randrange(20) for _ in range(T)]
                ts = sorted([float(rng.randint(1, 15)) for _ in range(T)])  # intentional ties!
                u = f"u{ep}"
                st.seed(u, qs, ts)
                for step in range(4):
                    act = [r[0] for r in st.history(u)]
                    del_ts = sorted(rng.sample(act, rng.choice([1, 2, 4])))
                    st.delete(u, del_ts, "selective_jump")
                    assert_matches_clean_rebuild(st, u, ord_i, ord_v, pol, f"{pname}_ep{ep}_s{step}")
                    checked += 1
            st.close()
    print(f"  Full 4-table (log, doc_state, watch, winners) rebuild equality: {checked}/{checked} [PASS]")


def section1_locomo_semantics():
    print("=== 1C. LOCOMO DELETION SEMANTICS ===")
    meta = json.loads((CACHE / "locomo_meta.json").read_text(encoding="utf-8"))
    e2 = json.loads((RES / "exp2_locomo_real.json").read_text(encoding="utf-8"))
    rows = e2["rows"]
    uniq_sessions = {(r["sample_id"], r["session"]) for r in rows}
    uniq_noncontig = {(r["sample_id"], r["session"]) for r in rows if not r["contiguous"]}
    print(f"  Total policy trials: {len(rows)} ({sum(1 for r in rows if not r['contiguous'])} non-contiguous policy trials)")
    print(f"  Unique (conv, session) pairs: {len(uniq_sessions)} ({len(uniq_noncontig)} non-contiguous unique sessions)")

    # Print one concrete non-contiguous session example with two removed read IDs and a retained intervening read.
    for conv in meta:
        qas = conv["qas"]
        turns = conv["turns"]
        qa_order = sorted(range(len(qas)), key=lambda qi: (max(qas[qi]["ev_sessions"]), qi))
        split = int(0.75 * len(qa_order))
        hist_q = qa_order[:split]
        sess_to_pos = defaultdict(list)
        for pos, qi in enumerate(hist_q):
            for sn in qas[qi]["ev_sessions"]:
                sess_to_pos[sn].append(pos)
        for sn, ps in sorted(sess_to_pos.items()):
            ps = sorted(ps)
            if 2 <= len(ps) <= 15 and ps != list(range(ps[0], ps[0] + len(ps))):
                # Find gap
                for a, b in zip(ps, ps[1:]):
                    if b - a > 1:
                        mid = a + 1
                        print(f"  Example: sample_id={conv['sample_id']}, session={sn}, removed_positions={ps}")
                        print(f"    Removed read t={a}: qa_idx={hist_q[a]}, ev_sessions={qas[hist_q[a]]['ev_sessions']}, latest_turn_ts_hr={turns[max(qas[hist_q[a]]['evidence'])]['ts_hr']:.3f}")
                        print(f"    Retained read t={mid}: qa_idx={hist_q[mid]}, ev_sessions={qas[hist_q[mid]]['ev_sessions']}, latest_turn_ts_hr={turns[max(qas[hist_q[mid]]['evidence'])]['ts_hr']:.3f}")
                        print(f"    Removed read t={b}: qa_idx={hist_q[b]}, ev_sessions={qas[hist_q[b]]['ev_sessions']}, latest_turn_ts_hr={turns[max(qas[hist_q[b]]['evidence'])]['ts_hr']:.3f}")
                        print("  Note: source conversation turns remain searchable in this read-history experiment; membership = session in qa.ev_sessions.")
                        return


def section2_json_recompute():
    print("=== 2. EXACT JSON RECOMPUTATION & CHECKS ===")
    e1 = json.loads((RES / "exp1_repair_matrix.json").read_text(encoding="utf-8"))
    e2 = json.loads((RES / "exp2_locomo_real.json").read_text(encoding="utf-8"))
    e3 = json.loads((RES / "exp3_endtoend_and_cost.json").read_text(encoding="utf-8"))
    e4 = json.loads((RES / "exp4_durability_erasure.json").read_text(encoding="utf-8"))
    e5 = json.loads((RES / "exp5_api_llm.json").read_text(encoding="utf-8"))

    all_t = e1["trials_compact"]
    main = [r for r in all_t if not r["corpus"].endswith("_scale")]
    scale = [r for r in all_t if r["corpus"].endswith("_scale")]
    print(f"  Trial count breakdown: main={len(main)} + scale={len(scale)} + locomo={len(e2['rows'])} = {len(main)+len(scale)+len(e2['rows'])}")
    print(f"  Distinct seeds: main={len({r['seed'] for r in main})}, scale={len({r['seed'] for r in scale})}, distinct probe_counts in main={set(r['probes'] for r in main)}, scale={set(r['probes'] for r in scale)}")

    print("  FULL SCALING TABLE (T=256..8192, n=20 per row, unrounded ratios):")
    for corp in ("api_bge_scale", "scifact_bge_scale"):
        for sync in ("FULL", "MEM"):
            for T in (256, 1024, 2048, 4096, 8192):
                sub = [r for r in scale if r["corpus"] == corp and r["sync"] == sync and r["T"] == T]
                f50 = statistics.median(r["full_pair_ms"] for r in sub)
                sf50 = statistics.median(r["suffix_pair_ms"] for r in sub)
                sc50 = statistics.median(r["selective_scan_pair_ms"] for r in sub)
                j50 = statistics.median(r["selective_jump_pair_ms"] for r in sub)
                j95 = np.percentile([r["selective_jump_pair_ms"] for r in sub], 95)
                sc95 = np.percentile([r["selective_scan_pair_ms"] for r in sub], 95)
                jwins = sum(1 for r in sub if r["selective_jump_pair_ms"] < r["selective_scan_pair_ms"])
                post = statistics.mean(r["selective_jump_postings"] for r in sub)
                seeks = statistics.mean(r["selective_jump_seeks"] for r in sub)
                scan_r = statistics.mean(r["selective_jump_scanned"] for r in sub)
                print(f"    {corp:17s} {sync:4s} T={T:4d} n={len(sub)} f={f50:6.2f} sf={sf50:6.2f} sc={sc50:5.2f} (p95 {sc95:5.2f}) j={j50:5.2f} (p95 {j95:5.2f}) f/j={f50/j50:5.2f}x sc/j={sc50/j50:5.2f}x j<sc={jwins}/{len(sub)} rows={scan_r:5.1f} post={post:5.1f} seek={seeks:6.1f}")

    print("  COMPARABLE POLICY CHECK (api_bge T=2048, SAME seeds [2001,2002] vs [1001..1003], single vs scattered8 separately!):")
    for del_k in ("single", "scattered8"):
        for pol in ("freq_cap_h1", "freq_cap_h7", "freq_uncapped", "recency_exp"):
            sub = [r for r in main if r["corpus"] == "api_bge" and r["T"] == 2048 and r["policy"] == pol and r["del_kind"] == del_k]
            pr = sum(r["probes"] for r in sub)
            sd = sum(r["oracle_sets"] for r in sub)
            hf = sum(r["oracle_gain"] + r["oracle_loss"] for r in sub)
            j50 = statistics.median(r["selective_jump_pair_ms"] for r in sub)
            sc50 = statistics.median(r["selective_scan_pair_ms"] for r in sub)
            jwins = sum(1 for r in sub if r["selective_jump_pair_ms"] < r["selective_scan_pair_ms"])
            post = statistics.mean(r["selective_jump_postings"] for r in sub)
            seeks = statistics.mean(r["selective_jump_seeks"] for r in sub)
            print(f"    {del_k:10s} {pol:13s} n={len(sub):2d} seeds={sorted({r['seed'] for r in sub})} probes={pr:4d} sc={sc50:5.2f} j={j50:6.2f} j<sc={jwins:2d}/{len(sub):2d} post={post:6.1f} seek={seeks:7.1f} sets={sd:4d} ({100*sd/pr:5.2f}%) hits={hf:3d} ({100*hf/pr:4.2f}%)")

    print("  STORAGE UNITS (KiB = bytes / 1024; decimal KB = bytes / 1000):")
    for k, v in e3["storage_footprint"].items():
        b_pt = v["db_bytes_total"] / 50.0
        print(f"    {k:24s} bytes/tenant={b_pt:9.1f}  KiB={b_pt/1024:6.2f}  KB={b_pt/1000:6.2f}  avg_watch={v['avg_viable_candidates']}")
    print(f"  EXP 3 commit P50 ms: h1_no_idx={e3['search_commit_ms']['freq_cap_h1|no_idx']['p50']:.4f} h1_jump={e3['search_commit_ms']['freq_cap_h1|jump_idx']['p50']:.4f} diff={e3['search_commit_ms']['freq_cap_h1|jump_idx']['p50']-e3['search_commit_ms']['freq_cap_h1|no_idx']['p50']:.4f}")
    print(f"  EXP 4 concurrent reader_ms note: original bench_systems.py executed two separate SELECTs without explicit BEGIN snapshot transaction.")
    print(f"  EXP 5 API LLM: selected={e5['n_selected']} hit_flips={e5['n_hit_flips_in_selected']} ctrl={e5['control_diffs']}/{e5['n_controls']} diffs={e5['answer_diffs']} abs_flips={e5['abstention_flips']} target_mention_flips={e5['target_mention_flips']}")


def section2_checkpoint_and_snapshot_rerun():
    print("=== 2B. WAL CHECKPOINT RETURN VALUE & SINGLE-TXN CONCURRENT READER CHECK ===")
    bge = np.load(CACHE / "api_bge_top32.npz")
    ids, vals = bge["ids"], bge["vals"]
    pol = Policy("freq_cap", 0.10, 0.04)
    canary = b"READUNDO_CANARY_VERIFY_1234567890"
    with tempfile.TemporaryDirectory() as tmp:
        for sdel in (False, True):
            db_p = pathlib.Path(tmp) / f"ck_{int(sdel)}.db"
            st = ReadUndoStore(str(db_p), ids, vals, pol, use_jump_index=True, secure_delete=sdel)
            st.db.execute("CREATE TABLE turn_text(u TEXT, t INT, body TEXT, PRIMARY KEY(u,t)) WITHOUT ROWID")
            st.seed("u", [i % ids.shape[0] for i in range(64)])
            st.db.execute("INSERT INTO turn_text VALUES('u', 20, ?)", (canary.decode("ascii"),))
            ck1 = st.db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()
            st.delete("u", [20], "selective_jump")
            st.db.execute("DELETE FROM turn_text WHERE u='u' AND t=20")
            ck2 = st.db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()
            st.close()
            db_h = db_p.read_bytes().count(canary)
            wal_p = pathlib.Path(str(db_p) + "-wal")
            wal_h = wal_p.read_bytes().count(canary) if wal_p.exists() else 0
            print(f"  secure_delete={sdel}: ck_before={ck1} ck_after={ck2} db_hits={db_h} wal_hits={wal_h} wal_bytes={wal_p.stat().st_size if wal_p.exists() else 0}")

    # Proper single-BEGIN read transaction snapshot check under WAL!
    with tempfile.TemporaryDirectory() as tmp:
        db_p = str(pathlib.Path(tmp) / "snap.db")
        st0 = ReadUndoStore(db_p, ids, vals, pol, use_jump_index=True, secure_delete=True)
        rng = random.Random(42)
        st0.seed("target", [rng.randrange(ids.shape[0]) for _ in range(512)])
        st0.close()
        stop = threading.Event()
        errs = []
        lats = []
        lock = threading.Lock()

        def rworker():
            c = sqlite3.connect(db_p, isolation_level=None, timeout=10.0)
            c.execute("PRAGMA busy_timeout=5000")
            try:
                while not stop.is_set():
                    t0 = perf_counter_ns()
                    c.execute("BEGIN")  # explicit read snapshot!
                    try:
                        hist = c.execute("SELECT w0,w1,w2,w3 FROM log WHERE u='target'").fetchall()
                        ds = c.execute("SELECT doc_id, cnt FROM doc_state WHERE u='target'").fetchall()
                    finally:
                        c.execute("COMMIT")
                    # Exact snapshot invariant: doc_state sums MUST match log winners inside the SAME snapshot!
                    rebuilt = {}
                    for r in hist:
                        for d in r:
                            rebuilt[d] = rebuilt.get(d, 0) + 1
                    got = {int(d): int(v) for d, v in ds}
                    if rebuilt != got:
                        errs.append("snapshot invariant violated!")
                    with lock:
                        lats.append((perf_counter_ns() - t0) / 1e6)
            except Exception as e:
                errs.append(f"{type(e).__name__}: {e}")
            finally:
                c.close()

        ths = [threading.Thread(target=rworker) for _ in range(4)]
        for th in ths:
            th.start()
        wst = ReadUndoStore(db_p, ids, vals, pol, use_jump_index=True, secure_delete=True)
        for step in range(25):
            act = [r[0] for r in wst.history("target")]
            wst.delete("target", sorted(rng.sample(act, 4)), "selective_jump")
            wst.search("target", 512 + step, rng.randrange(ids.shape[0]))
        wst.close()
        stop.set()
        for th in ths:
            th.join()
        print(f"  Single-BEGIN snapshot concurrency: queries={len(lats)} errors={len(errs)} p50={np.percentile(lats,50):.2f}ms p95={np.percentile(lats,95):.2f}ms p99={np.percentile(lats,99):.2f}ms")


def main():
    section1_limit_and_counts()
    section1_invariants()
    section1_locomo_semantics()
    section2_json_recompute()
    section2_checkpoint_and_snapshot_rerun()


if __name__ == "__main__":
    main()
