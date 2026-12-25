"""Exhaustive randomized correctness & edge-case tests for ReadUndoStore.

Tests all 4 modes (full, suffix, selective_scan, selective_jump) across:
  - freq_cap (h=1, h=7)
  - freq_uncapped (w=0.10)
  - recency_exp (w=0.20, base=0.95, real irregular timestamps)
  - contiguous block deletions (m=1, 4, 8)
  - scattered non-contiguous conversation deletions (m=3, 8, 12)
  - sequential chained deletions + interleaved live searches
  - multi-tenant isolation & intentional pre-commit rollback
  - tight ties & duplicate query streams
"""
from __future__ import annotations

import pathlib
import random
import tempfile
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from readundo_store import Policy, ReadUndoStore

MODES = ("full", "suffix", "selective_scan", "selective_jump")


def make_synth(seed: int, n_docs: int = 80, n_q: int = 40, cand_k: int = 16):
    rng = np.random.default_rng(seed)
    # Create tight scores with intentional exact ties to stress tie-breaking.
    raw = np.round(rng.uniform(0.10, 0.35, size=(n_q, n_docs)), 3)
    order = np.argsort(-raw, axis=1, kind="stable")[:, :cand_k]
    vals = np.take_along_axis(raw, order, axis=1)
    return order.astype(np.int32), vals.astype(np.float64)


def check_policy(policy: Policy, label: str, n_trials: int = 200, seed: int = 1) -> int:
    ids, vals = make_synth(seed)
    rng = random.Random(seed * 997)
    checks = 0
    with tempfile.TemporaryDirectory() as tmp:
        db_path = str(pathlib.Path(tmp) / f"{label}.db")
        store = ReadUndoStore(db_path, ids, vals, policy, use_jump_index=True, secure_delete=True)
        try:
            # Sentinel tenant to confirm isolation across all deletions.
            sentinel_q = [rng.randrange(ids.shape[0]) for _ in range(30)]
            store.seed("sentinel", sentinel_q)
            s_hist = store.history("sentinel")
            s_cnt = store.sparse_counts("sentinel")
            s_last = store.sparse_last("sentinel")

            for ep in range(25):
                T = rng.choice([24, 48, 80])
                qs = [rng.randrange(ids.shape[0]) for _ in range(T)]
                # Irregular strictly increasing timestamps for recency testing.
                ts = []
                cur_t = 0.0
                for _ in range(T):
                    cur_t += rng.choice([0.2, 0.5, 1.0, 3.0, 12.0])
                    ts.append(cur_t)

                for mname in MODES:
                    store.seed(f"u{ep}_{mname}", qs, ts)

                # Test rollback on first mode set.
                if ep == 0:
                    for mname in MODES:
                        u0 = f"u0_{mname}"
                        h0, c0, l0 = store.history(u0), store.sparse_counts(u0), store.sparse_last(u0)
                        try:
                            store.delete(u0, [2, 3, 5], mname, abort=True)
                            raise AssertionError("rollback did not raise")
                        except InterruptedError:
                            pass
                        assert store.history(u0) == h0
                        assert store.sparse_counts(u0) == c0
                        assert store.sparse_last(u0) == l0

                next_t = T
                next_ts = cur_t
                for step in range(n_trials // 25):
                    active_ts = [r[0] for r in store.history(f"u{ep}_full")]
                    if len(active_ts) <= 5:
                        break
                    kind = rng.choice(["single", "contig", "scattered"])
                    if kind == "single":
                        del_ts = [rng.choice(active_ts)]
                    elif kind == "contig":
                        m = min(rng.choice([2, 4, 8]), len(active_ts) - 2)
                        s = rng.randrange(len(active_ts) - m + 1)
                        del_ts = active_ts[s : s + m]
                    else:
                        m = min(rng.choice([3, 6, 10]), len(active_ts) - 2)
                        del_ts = sorted(rng.sample(active_ts, m))

                    snaps = {}
                    fq = rng.randrange(ids.shape[0])
                    next_ts += rng.choice([0.5, 1.0, 4.0])
                    for mname in MODES:
                        u = f"u{ep}_{mname}"
                        store.delete(u, del_ts, mname)
                        nxt = store.search(u, next_t, fq, ev_ts=next_ts)
                        snaps[mname] = (
                            store.history(u),
                            store.sparse_counts(u),
                            store.sparse_last(u),
                            nxt,
                        )
                    ref = snaps["full"]
                    for mname in MODES[1:]:
                        assert snaps[mname] == ref, (
                            f"MISMATCH {label} ep={ep} step={step} mode={mname} del={del_ts}\n"
                            f"ref_cnt={ref[1]}\ngot_cnt={snaps[mname][1]}\n"
                            f"ref_last={ref[2]}\ngot_last={snaps[mname][2]}\n"
                            f"ref_nxt={ref[3]} got_nxt={snaps[mname][3]}"
                        )
                    next_t += 1
                    checks += 1

            assert store.history("sentinel") == s_hist
            assert store.sparse_counts("sentinel") == s_cnt
            assert store.sparse_last("sentinel") == s_last
        finally:
            store.close()
    print(f"PASS {label}: {checks} chained delete+search steps x 4 modes (0 mismatches)")
    return checks


def main() -> None:
    total = 0
    total += check_policy(Policy("freq_cap", weight=0.10, cap=0.04), "freq_cap_h1", n_trials=200, seed=11)
    total += check_policy(Policy("freq_cap", weight=0.02, cap=0.04), "freq_cap_h7", n_trials=200, seed=22)
    total += check_policy(Policy("freq_uncapped", weight=0.10), "freq_uncapped", n_trials=200, seed=33)
    total += check_policy(Policy("recency_exp", weight=0.20, base=0.95, gap=1.0), "recency_exp", n_trials=200, seed=44)
    print(f"ALL PASS: {total} steps ({total * 4} mode executions), 0 mismatches.")


if __name__ == "__main__":
    main()
