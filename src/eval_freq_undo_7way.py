"""Controlled 7-way benchmark: Forward, Reverse, Eager, Lazy, Archive, Budget (B=k, B=k^2).

Benchmarks all seven cumulative-frequency exact indexers on identical precomputed top-2k rows:
  1. forward       : `fwd_inline_on_rows` (exact inline loop matching `src/eval_freq_undo.py`)
  2. reverse_dense : `src/freq_undo_reverse.py:first_changes` (offline O(N + Tk^2))
  3. online_eager  : `src/freq_undo_online.py:OnlineFreqUndo` (online amortized O(Tk^2))
  4. online_lazy   : `src/freq_undo_lazy.py:LazyFreqUndo` (online deterministic O(k^2)/O(k^2), O(Tk^2))
  5. online_archive: `src/freq_undo_archive.py:ArchiveFreqUndo` (online deterministic O(k^2)/O(k^2), O(Tk+Uk^1.5))
  6. budget_k      : `src/freq_undo_budget.py:QuadraticTimeFreqUndo` (B=k, O(k^2)/O(k^2), O(Tk+P))
  7. budget_k2     : `src/freq_undo_budget.py:BudgetFreqUndo` (B=k^2, O(k^2)/O(k^3), O(Tk))

Diagnostics (measured separately from timed/traced runs so verbatim code has zero overhead):
  - U, M, winner emission histogram (mean, p50, p95, max, bins)
  - P (total scan charge), actual checkpoint count, terminal count by reason (`size_k_uncond` vs `k_distinct_cond`)
  - Raw labels examined per query (mean, p50, p95, max)
  - Initialization, append/build, `flip_event_us` (separate from `max_us`), `lookup_all_ms`, per-query p50/p95/max
  - Retained and peak `tracemalloc` KiB (inputs allocated before tracing)

Sections:
  1. Synthetic churn/reuse/15-rival/alternating-rival sweep (`T=400`, `k in {4, 16}`)
  2. Alternating-rival scaling (`T in {200, 400, 800}`, `k=16`) verifying B=k Theta(Tk^2) vs B=k^2 O(Tk)
  3. Simultaneous-flip spike (`r in {500, 2000, 10000}`, 5 online variants)
  4. Block worst case (`T in {300, 600, 1200, 2400}`, `k=2`, 7-way)
  5. Real BEIR (`SciFact`, `NFCorpus`) x 3 embeddings (`T=128, k=4`, 10 streams/cell)
  6. Real Conversational (`LoCoMo`, `LongMemEval`, `T=96, k=4`, 8 streams/cell)
  7. Real-corpus `k` sweep (`SciFact`, `NFCorpus`, `bge-small-en-v1.5`, `T=256, k in {1,2,4,8,16}`, 3 streams/cell)
  8. Long-history / skewed-reuse real-corpus probe (`T=1000, k=4`, uniform vs Zipfian query replay, `w_freq=0.10` & `0.30`)

Writes ONLY to `results/frequndo_7way_results.json` (earlier Phase 1-5 JSONs untouched).
"""

import gc
import json
import math
import pathlib
import random
import statistics
import time
import tracemalloc
from collections import Counter

import numpy as np
import torch

from bench_freq_undo_timing_fix import fwd_inline_on_rows
from eval_architectures_and_embeddings import EMB_MODELS, encode_cands
from eval_conv_benchmarks import load_locomo, load_longmemeval_oracle
from eval_freq_undo import rank_freq
from eval_frequndo_worstcase import make_quadratic_trace
from eval_real_embeddings import build_candidates, load_beir
from freq_undo_archive import ArchiveFreqUndo
from freq_undo_budget import BudgetFreqUndo, QuadraticTimeFreqUndo
from freq_undo_lazy import LazyFreqUndo
from freq_undo_online import OnlineFreqUndo
from freq_undo_reverse import extract_shortlist_rows, first_changes
from sentence_transformers import SentenceTransformer

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "results"
N_REPEATS = 7


def run_eager(rows, k):
    idx = OnlineFreqUndo(k)
    for r in rows:
        idx.append(r)
    end = len(rows)
    return [end if v is None else v for v in idx.first]


def run_cls_build(cls, rows, n, k):
    idx = cls(n, k, len(rows))
    for r in rows:
        idx.append(r)
    return idx


def lookup_all(idx, T):
    return [T if (v := idx.first(d)) is None else v for d in range(T)]


def pct(sorted_vals, p):
    if not sorted_vals:
        return 0.0
    i = min(len(sorted_vals) - 1, max(0, math.ceil(p * len(sorted_vals)) - 1))
    return sorted_vals[i]


def timed_med(fn, reps=N_REPEATS):
    gc.disable()
    try:
        out = fn()  # warmup
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter_ns()
            out = fn()
            ts.append((time.perf_counter_ns() - t0) / 1e6)
    finally:
        gc.enable()
    ts.sort()
    return out, round(float(statistics.median(ts)), 4)


def timed_init_and_append(cls, rows, n, k, reps=5):
    gc.disable()
    try:
        # warmup
        idx = cls(n, k, len(rows))
        for r in rows:
            idx.append(r)
        t_init, t_app = [], []
        for _ in range(reps):
            t0 = time.perf_counter_ns()
            idx = cls(n, k, len(rows))
            t1 = time.perf_counter_ns()
            for r in rows:
                idx.append(r)
            t2 = time.perf_counter_ns()
            t_init.append((t1 - t0) / 1e6)
            t_app.append((t2 - t1) / 1e6)
    finally:
        gc.enable()
    return idx, round(float(statistics.median(t_init)), 4), round(float(statistics.median(t_app)), 4)


def timed_queries(idx, T):
    gc.disable()
    try:
        qs = []
        out = []
        for d in range(T):
            t0 = time.perf_counter_ns()
            v = idx.first(d)
            qs.append((time.perf_counter_ns() - t0) / 1000.0)
            out.append(T if v is None else v)
    finally:
        gc.enable()
    qs.sort()
    return out, {
        "total_ms": round(sum(qs) / 1000.0, 4),
        "p50_us": round(float(pct(qs, 0.50)), 2),
        "p95_us": round(float(pct(qs, 0.95)), 2),
        "max_us": round(float(qs[-1]) if qs else 0.0, 2),
    }


def mem_kib(fn):
    gc.collect()
    tracemalloc.start()
    try:
        obj = fn()
        cur, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    del obj
    return round(cur / 1024.0, 2), round(peak / 1024.0, 2)


def winner_reuse_stats(rows, k):
    cnt = Counter()
    M = 0
    for row in rows:
        for w, _, _ in row[:k]:
            cnt[w] += 1
            M += 1
    freqs = sorted(cnt.values())
    U = len(freqs)
    if U == 0:
        return {"U": 0, "M": 0, "mean": 0.0, "p50": 0, "p95": 0, "max": 0, "hist_bins": {}}
    return {
        "U": U,
        "M": M,
        "mean": round(M / U, 2),
        "p50": freqs[U // 2],
        "p95": pct(freqs, 0.95),
        "max": freqs[-1],
        "hist_bins": {
            "1": sum(1 for x in freqs if x == 1),
            "2": sum(1 for x in freqs if x == 2),
            "3_4": sum(1 for x in freqs if 3 <= x <= 4),
            "5_15": sum(1 for x in freqs if 5 <= x <= 15),
            "16_plus": sum(1 for x in freqs if x >= 16),
        },
    }


class InstrumentedBudgetFreqUndo(BudgetFreqUndo):
    """Records P, checkpoints, terminals by reason, and raw labels checked per query."""

    def __init__(self, n, k, capacity, budget=None):
        super().__init__(n, k, capacity, budget)
        self.P = 0
        self.checkpoints = 0
        self.terminals_uncond = 0
        self.terminals_k_cond = 0
        self.non_terminal_batches = 0
        self.trimmed_zero_batches = 0

    def append(self, row):
        losers = row[self.k:]
        ids = tuple(x for x, _, _ in losers)
        winners = []
        for w, _, down in row[:self.k]:
            state = self.tail[w]
            if state is None:
                state = ([None], 0, (), 0)
            elif losers and losers[0][1] > down:
                link, spent, prev, width = state
                size = 0
                uncond = False
                for _, key, reduced in losers:
                    if key <= down:
                        break
                    if reduced > down:
                        size = self.k
                        uncond = True
                        break
                    size += 1
                nxt = [None]
                if size == self.k:
                    if uncond:
                        self.terminals_uncond += 1
                    else:
                        self.terminals_k_cond += 1
                    if self.slots[w] is not None:
                        self._advance(w, [-1])
                        self.slots[w] = None
                    link[0] = (self.t, (), 0, 0, 0, None, None)
                    spent = 0
                else:
                    a, b = self._span(ids, size, prev, width)
                    charge = max(1, b - a)
                    self.P += charge
                    self.non_terminal_batches += 1
                    if b == a:
                        self.trimmed_zero_batches += 1
                    spent += charge
                    checkpoint = None
                    if self.slots[w] is not None:
                        self._advance(w, ids[:size])
                    if spent >= self.budget:
                        checkpoint = self.slots[w]
                        if checkpoint is None:
                            checkpoint = self._advance(w, ())
                        self.checkpoints += 1
                        spent = 0
                    link[0] = (self.t, ids, size, a, b, None if checkpoint else nxt, checkpoint)
                state = (nxt, spent, ids, size) if size < self.k else (nxt, 0, (), 0)
            self.tail[w] = state
            winners.append((w, state[0]))
        self.history[self.t] = winners
        self.t += 1
        return self.t - 1

    def first_with_raw_count(self, d):
        winners = self.history[d]
        for w, _ in winners:
            self.mark[w] = True
        best = self.t
        raw_labels = 0
        for _, link in winners:
            initial = True
            while link[0] is not None:
                t, ids, size, a, b, nxt, checkpoint = link[0]
                if t >= best:
                    break
                if initial:
                    a, b = 0, size
                    initial = False
                if not size:
                    best = t
                    break
                hit = False
                for i in range(a, b):
                    raw_labels += 1
                    if not self.mark[ids[i]]:
                        hit = True
                        break
                if hit:
                    best = t
                    break
                if checkpoint is not None:
                    for _, cell in checkpoint:
                        if cell[0] is not None:
                            x, t2 = cell[0]
                            if t2 < best and not self.mark[x]:
                                best = t2
                    break
                link = nxt
        for w, _ in winners:
            self.mark[w] = False
        return (None if best == self.t else best), raw_labels


def budget_diagnostics(rows, n, k, budget):
    idx = InstrumentedBudgetFreqUndo(n, k, len(rows), budget)
    for r in rows:
        idx.append(r)
    raws = []
    for d in range(len(rows)):
        _, rl = idx.first_with_raw_count(d)
        raws.append(rl)
    raws.sort()
    return {
        "budget": budget,
        "P": idx.P,
        "non_terminal_batches": idx.non_terminal_batches,
        "trimmed_zero_batches": idx.trimmed_zero_batches,
        "checkpoints": idx.checkpoints,
        "terminals_uncond": idx.terminals_uncond,
        "terminals_k_cond": idx.terminals_k_cond,
        "raw_labels_per_query": {
            "mean": round(sum(raws) / max(1, len(raws)), 2),
            "p50": raws[len(raws) // 2] if raws else 0,
            "p95": pct(raws, 0.95),
            "max": raws[-1] if raws else 0,
        },
    }


def make_budget_bench_rows(k, t, run, width):
    """Exact synthetic workload matching FreqUndoBudget/bench.py (width=0 => alternating halves)."""
    rivals = [(i, (0.5, -i), (-0.5, -i)) for i in range(k)]
    data = [[(i, (0.0, -i), (0.0, -i)) for i in range(k)]]
    truth = [None]
    start = k
    for i in range(t - 1):
        start = (1 + i // run) * k
        winners = [(x, (1.0, -x), (float(int(i % run == 0)), -x)) for x in range(start, start + k)]
        tail = rivals[:width] if width > 0 else rivals[(i % 2) * (k // 2):(1 + i % 2) * (k // 2)]
        data.append(winners + tail)
        truth.append(i + 2 if i + 2 < t and (i + 1) % run else None)
    return data, truth, start + k


def bench_synthetic():
    print("\n=== 1. Synthetic Churn / Reuse / 15-Rival / Alternating Sweep (T=400) ===", flush=True)
    out = []
    configs = []
    for k in (4, 16):
        for run in (2, 399):
            widths = (k, k - 1, 0) if run > 2 else (k, k - 1)
            for width in widths:
                configs.append((k, 400, run, width))
    for k, T, run, width in configs:
        rows, truth, n = make_budget_bench_rows(k, T, run, width)
        expected = [T if v is None else v for v in truth]
        algos = [
            ("lazy", LazyFreqUndo),
            ("archive", ArchiveFreqUndo),
            ("budget_k", QuadraticTimeFreqUndo),
            ("budget_k2", BudgetFreqUndo),
        ]
        res = {
            "k": k, "T": T, "winner_run": run, "width": width,
            "reuse": winner_reuse_stats(rows, k),
            "peak_kib": {}, "retained_kib": {},
            "init_ms": {}, "append_ms": {}, "lookup_all_ms": {}, "qry_stats": {},
            "mismatches": 0,
        }
        (fl, fchk), f_ms = timed_med(lambda: fwd_inline_on_rows(rows, k), reps=5)
        assert fl == expected
        res["fwd_ms"] = f_ms
        res["fwd_checks"] = fchk
        _, res["peak_kib"]["fwd"] = mem_kib(lambda: fwd_inline_on_rows(rows, k))
        for name, cls in algos:
            ret, pk = mem_kib(lambda c=cls: run_cls_build(c, rows, n, k))
            idx, init_ms, app_ms = timed_init_and_append(cls, rows, n, k, reps=5)
            ans, qst = timed_queries(idx, T)
            assert ans == expected, (name, k, run, width)
            res["retained_kib"][name] = ret
            res["peak_kib"][name] = pk
            res["init_ms"][name] = init_ms
            res["append_ms"][name] = app_ms
            res["lookup_all_ms"][name] = qst["total_ms"]
            res["qry_stats"][name] = qst
        res["diag_budget_k"] = budget_diagnostics(rows, n, k, k)
        res["diag_budget_k2"] = budget_diagnostics(rows, n, k, k * k)
        out.append(res)
        pk = res["peak_kib"]
        dk, dk2 = res["diag_budget_k"], res["diag_budget_k2"]
        print(
            f"[SYN k={k:2d} run={run:3d} w={width:2d}] pkKiB: f={pk['fwd']:6.1f} l={pk['lazy']:8.1f} "
            f"a={pk['archive']:8.1f} bk={pk['budget_k']:7.1f} bk2={pk['budget_k2']:6.1f} | "
            f"P={dk['P']:5d} ckpt(k/k2)={dk['checkpoints']}/{dk2['checkpoints']} "
            f"term(u/kc)={dk['terminals_uncond']}/{dk['terminals_k_cond']} err=0",
            flush=True,
        )
    return out


def bench_alt_scaling():
    print("\n=== 2. Alternating-Rival Scaling (k=16, T in 200, 400, 800) ===", flush=True)
    out = []
    for T in (200, 400, 800):
        rows, truth, n = make_budget_bench_rows(16, T, T - 1, 0)
        expected = [T if v is None else v for v in truth]
        rec = {"k": 16, "T": T, "width": 0, "peak_kib": {}, "append_ms": {}, "lookup_all_ms": {}, "mismatches": 0}
        (fl, _), rec["fwd_ms"] = timed_med(lambda: fwd_inline_on_rows(rows, 16), reps=3)
        assert fl == expected
        _, rec["peak_kib"]["fwd"] = mem_kib(lambda: fwd_inline_on_rows(rows, 16))
        for name, cls in [("lazy", LazyFreqUndo), ("archive", ArchiveFreqUndo), ("budget_k", QuadraticTimeFreqUndo), ("budget_k2", BudgetFreqUndo)]:
            _, pk = mem_kib(lambda c=cls: run_cls_build(c, rows, n, 16))
            idx, init_ms, app_ms = timed_init_and_append(cls, rows, n, 16, reps=3)
            ans, qst = timed_queries(idx, T)
            assert ans == expected
            rec["peak_kib"][name] = pk
            rec["append_ms"][name] = app_ms
            rec["lookup_all_ms"][name] = qst["total_ms"]
        rec["diag_budget_k"] = budget_diagnostics(rows, n, 16, 16)
        rec["diag_budget_k2"] = budget_diagnostics(rows, n, 16, 256)
        out.append(rec)
        pk = rec["peak_kib"]
        print(
            f"[ALT T={T:3d} k=16] pkKiB: f={pk['fwd']:6.1f} l={pk['lazy']:8.1f} a={pk['archive']:7.1f} "
            f"bk={pk['budget_k']:8.1f} bk2={pk['budget_k2']:7.1f} | "
            f"ckpt(k/k2)={rec['diag_budget_k']['checkpoints']}/{rec['diag_budget_k2']['checkpoints']} err=0",
            flush=True,
        )
    return out


def bench_spike():
    print("\n=== 3. Simultaneous-Flip Event Latency (5 online variants, flip vs max) ===", flush=True)
    out = []
    for r in (500, 2000, 10000):
        rows = [[(0, float(i + 1), float(max(0, i - 1) + 1)), (1, float(i), float(max(0, i - 1)))] for i in range(r)]
        rows.append([(2, float(r + 1), float(r + 1)), (0, float(r), float(r - 1)), (3, float(r - 0.5), float(r - 0.5))])
        n = 4

        def measure_one(mode):
            gc.disable()
            try:
                if mode == "eager":
                    idx = OnlineFreqUndo(2)
                elif mode == "lazy":
                    idx = LazyFreqUndo(n, 2, r + 1)
                elif mode == "archive":
                    idx = ArchiveFreqUndo(n, 2, r + 1)
                elif mode == "budget_k":
                    idx = QuadraticTimeFreqUndo(n, 2, r + 1)
                else:
                    idx = BudgetFreqUndo(n, 2, r + 1)
                app_ns = []
                for row in rows:
                    t0 = time.perf_counter_ns()
                    idx.append(row)
                    app_ns.append(time.perf_counter_ns() - t0)
                flip_us = app_ns[-1] / 1000.0
                s = sorted(app_ns)
                p50_us = s[len(s) // 2] / 1000.0
                max_us = s[-1] / 1000.0
                if mode == "eager":
                    first = [r + 1 if v is None else v for v in idx.first]
                    qry_p50_us = 0.0
                else:
                    q_ns = []
                    first = []
                    for d in range(r + 1):
                        t0 = time.perf_counter_ns()
                        v = idx.first(d)
                        q_ns.append(time.perf_counter_ns() - t0)
                        first.append(r + 1 if v is None else v)
                    qry_p50_us = sorted(q_ns)[len(q_ns) // 2] / 1000.0
            finally:
                gc.enable()
            assert first == [r] * r + [r + 1]
            return {"p50_us": round(p50_us, 2), "flip_event_us": round(flip_us, 2), "max_us": round(max_us, 2), "qry_p50_us": round(qry_p50_us, 2)}

        rec = {"r": r}
        for mode in ("eager", "lazy", "archive", "budget_k", "budget_k2"):
            rec[mode] = measure_one(mode)
        out.append(rec)
        print(
            f"[SPIKE r={r:5d}] flip_us: e={rec['eager']['flip_event_us']:7.1f} l={rec['lazy']['flip_event_us']:5.1f} "
            f"a={rec['archive']['flip_event_us']:5.1f} bk={rec['budget_k']['flip_event_us']:5.1f} bk2={rec['budget_k2']['flip_event_us']:5.1f} | "
            f"max_us: e={rec['eager']['max_us']:7.1f} bk={rec['budget_k']['max_us']:5.1f} bk2={rec['budget_k2']['max_us']:5.1f}",
            flush=True,
        )
    return out


def bench_block():
    print("\n=== 4. Block Worst Case (7-way, k=2) ===", flush=True)
    out = []
    for T in (300, 600, 1200, 2400):
        cands, _ = make_quadratic_trace(T, w_freq=0.5, k=2)
        cnt = np.zeros(4, dtype=np.int32)
        bc, ev = [], []
        for ci, cs in cands:
            bc.append(cnt.copy())
            hits = rank_freq(ci, cs, cnt, 2, 0.5)
            ev.append(hits)
            for i in hits:
                cnt[i] += 1
        rows, _ = extract_shortlist_rows(ev, bc, cands, 2, 0.5)
        n = 4
        reps = 5 if T >= 1200 else N_REPEATS
        (fl, fchk), t_f = timed_med(lambda: fwd_inline_on_rows(rows, 2), reps)
        rl, t_r = timed_med(lambda: first_changes(rows, 2), reps)
        el, t_e = timed_med(lambda: run_eager(rows, 2), reps)
        l_idx, t_lb = timed_med(lambda: run_cls_build(LazyFreqUndo, rows, n, 2), reps)
        a_idx, t_ab = timed_med(lambda: run_cls_build(ArchiveFreqUndo, rows, n, 2), reps)
        bk_idx, t_bkb = timed_med(lambda: run_cls_build(QuadraticTimeFreqUndo, rows, n, 2), reps)
        bk2_idx, t_bk2b = timed_med(lambda: run_cls_build(BudgetFreqUndo, rows, n, 2), reps)
        lf, t_lq = timed_med(lambda: lookup_all(l_idx, len(rows)), reps)
        af, t_aq = timed_med(lambda: lookup_all(a_idx, len(rows)), reps)
        bkf, t_bkq = timed_med(lambda: lookup_all(bk_idx, len(rows)), reps)
        bk2f, t_bk2q = timed_med(lambda: lookup_all(bk2_idx, len(rows)), reps)
        assert fl == rl == el == lf == af == bkf == bk2f
        _, pk_f = mem_kib(lambda: fwd_inline_on_rows(rows, 2))
        _, pk_r = mem_kib(lambda: first_changes(rows, 2))
        _, pk_e = mem_kib(lambda: run_eager(rows, 2))
        _, pk_l = mem_kib(lambda: run_cls_build(LazyFreqUndo, rows, n, 2))
        _, pk_a = mem_kib(lambda: run_cls_build(ArchiveFreqUndo, rows, n, 2))
        _, pk_bk = mem_kib(lambda: run_cls_build(QuadraticTimeFreqUndo, rows, n, 2))
        _, pk_bk2 = mem_kib(lambda: run_cls_build(BudgetFreqUndo, rows, n, 2))
        rec = {
            "T": T, "fwd_checks": fchk, "mismatches": 0,
            "fwd_ms": t_f, "rev_ms": t_r, "eager_ms": t_e,
            "lazy_build_ms": t_lb, "lazy_lkp_ms": t_lq,
            "archive_build_ms": t_ab, "archive_lkp_ms": t_aq,
            "budget_k_build_ms": t_bkb, "budget_k_lkp_ms": t_bkq,
            "budget_k2_build_ms": t_bk2b, "budget_k2_lkp_ms": t_bk2q,
            "peak_kib": {"fwd": pk_f, "rev": pk_r, "eager": pk_e, "lazy": pk_l, "archive": pk_a, "budget_k": pk_bk, "budget_k2": pk_bk2},
            "diag_budget_k": budget_diagnostics(rows, n, 2, 2),
            "diag_budget_k2": budget_diagnostics(rows, n, 2, 4),
        }
        out.append(rec)
        print(
            f"[BLOCK T={T:4d}] f={t_f:6.2f} r={t_r:4.2f} e={t_e:4.2f} l={t_lb:4.2f} a={t_ab:4.2f} "
            f"bk={t_bkb:4.2f} bk2={t_bk2b:4.2f}ms | pkKiB bk={pk_bk:.0f} bk2={pk_bk2:.0f} err=0",
            flush=True,
        )
    return out


def zipf_sample(rng, m, length, alpha=1.2):
    weights = [1.0 / ((i + 1) ** alpha) for i in range(m)]
    return rng.choices(range(m), weights=weights, k=length)


def bench_real_suite(label, cands_all, n_docs, T, n_streams, k=4, w_freq=0.10, seed_base=4000, sampling="without_replacement"):
    keys = ["fwd", "rev", "eager", "lazy", "archive", "budget_k", "budget_k2"]
    bld_lists = {x: [] for x in keys}
    lkp_lists = {x: [] for x in ["lazy", "archive", "budget_k", "budget_k2"]}
    pk_lists = {x: [] for x in keys}
    ret_lists = {x: [] for x in ["budget_k", "budget_k2"]}
    u_l, m_l, fchk_l = [], [], []
    dk_P, dk_ckpt, dk_tu, dk_tkc, dk_raw_mean, dk_raw_p95, dk_raw_max = [], [], [], [], [], [], []
    dk2_ckpt, dk2_raw_mean, dk2_raw_p95, dk2_raw_max = [], [], [], []
    bf_tot = 0
    for seed in range(n_streams):
        rng = random.Random(seed_base + seed)
        if sampling == "without_replacement":
            order = rng.sample(range(len(cands_all)), T + 1)
        elif sampling == "uniform_replace":
            order = [rng.randrange(len(cands_all)) for _ in range(T + 1)]
        elif sampling == "zipf_1.2":
            order = zipf_sample(rng, len(cands_all), T + 1, 1.2)
        else:
            raise ValueError(sampling)
        sc = [cands_all[q] for q in order]
        cnt = np.array([rng.randint(0, 3) for _ in range(n_docs)], dtype=np.int32)
        bc, ev = [], []
        for ci, cs in sc:
            bc.append(cnt.copy())
            hits = rank_freq(ci, cs, cnt, k, w_freq)
            ev.append(hits)
            for i in hits:
                cnt[i] += 1
        rows, _ = extract_shortlist_rows(ev, bc, sc, k, w_freq)
        end = len(rows)

        (fl, fchk), tf = timed_med(lambda: fwd_inline_on_rows(rows, k), reps=5 if T >= 500 else N_REPEATS)
        rl, tr = timed_med(lambda: first_changes(rows, k), reps=5 if T >= 500 else N_REPEATS)
        el, te = timed_med(lambda: run_eager(rows, k), reps=5 if T >= 500 else N_REPEATS)
        l_idx, tlb = timed_med(lambda: run_cls_build(LazyFreqUndo, rows, n_docs, k), reps=5 if T >= 500 else N_REPEATS)
        a_idx, tab = timed_med(lambda: run_cls_build(ArchiveFreqUndo, rows, n_docs, k), reps=5 if T >= 500 else N_REPEATS)
        bk_idx, tbkb = timed_med(lambda: run_cls_build(QuadraticTimeFreqUndo, rows, n_docs, k), reps=5 if T >= 500 else N_REPEATS)
        bk2_idx, tbk2b = timed_med(lambda: run_cls_build(BudgetFreqUndo, rows, n_docs, k), reps=5 if T >= 500 else N_REPEATS)

        lf, tlq = timed_med(lambda: lookup_all(l_idx, end), reps=5 if T >= 500 else N_REPEATS)
        af, taq = timed_med(lambda: lookup_all(a_idx, end), reps=5 if T >= 500 else N_REPEATS)
        bkf, tbkq = timed_med(lambda: lookup_all(bk_idx, end), reps=5 if T >= 500 else N_REPEATS)
        bk2f, tbk2q = timed_med(lambda: lookup_all(bk2_idx, end), reps=5 if T >= 500 else N_REPEATS)
        assert fl == rl == el == lf == af == bkf == bk2f

        if seed == 0:
            step = max(1, (end - 1) // 255) if T >= 500 else 1
            for d in range(0, end - 1, step):
                ref = bc[d].copy()
                obs = end
                for t in range(d + 1, end):
                    hits = rank_freq(sc[t][0], sc[t][1], ref, k, w_freq)
                    if obs == end and set(hits) != set(ev[t]):
                        obs = t
                        break
                    for i in hits:
                        ref[i] += 1
                assert bkf[d] == obs and bk2f[d] == obs
                bf_tot += 1

        ru = winner_reuse_stats(rows, k)
        u_l.append(ru["U"]); m_l.append(ru["M"]); fchk_l.append(fchk)
        dk = budget_diagnostics(rows, n_docs, k, k)
        dk2 = budget_diagnostics(rows, n_docs, k, k * k)
        dk_P.append(dk["P"]); dk_ckpt.append(dk["checkpoints"])
        dk_tu.append(dk["terminals_uncond"]); dk_tkc.append(dk["terminals_k_cond"])
        dk_raw_mean.append(dk["raw_labels_per_query"]["mean"])
        dk_raw_p95.append(dk["raw_labels_per_query"]["p95"])
        dk_raw_max.append(dk["raw_labels_per_query"]["max"])
        dk2_ckpt.append(dk2["checkpoints"])
        dk2_raw_mean.append(dk2["raw_labels_per_query"]["mean"])
        dk2_raw_p95.append(dk2["raw_labels_per_query"]["p95"])
        dk2_raw_max.append(dk2["raw_labels_per_query"]["max"])

        _, pf = mem_kib(lambda: fwd_inline_on_rows(rows, k))
        _, pr = mem_kib(lambda: first_changes(rows, k))
        _, pe = mem_kib(lambda: run_eager(rows, k))
        _, pl = mem_kib(lambda: run_cls_build(LazyFreqUndo, rows, n_docs, k))
        _, pa = mem_kib(lambda: run_cls_build(ArchiveFreqUndo, rows, n_docs, k))
        rbk, pbk = mem_kib(lambda: run_cls_build(QuadraticTimeFreqUndo, rows, n_docs, k))
        rbk2, pbk2 = mem_kib(lambda: run_cls_build(BudgetFreqUndo, rows, n_docs, k))

        for nm, val in [("fwd", tf), ("rev", tr), ("eager", te), ("lazy", tlb), ("archive", tab), ("budget_k", tbkb), ("budget_k2", tbk2b)]:
            bld_lists[nm].append(val)
        for nm, val in [("lazy", tlq), ("archive", taq), ("budget_k", tbkq), ("budget_k2", tbk2q)]:
            lkp_lists[nm].append(val)
        for nm, val in [("fwd", pf), ("rev", pr), ("eager", pe), ("lazy", pl), ("archive", pa), ("budget_k", pbk), ("budget_k2", pbk2)]:
            pk_lists[nm].append(val)
        ret_lists["budget_k"].append(rbk)
        ret_lists["budget_k2"].append(rbk2)

    med = lambda xs: round(float(statistics.median(xs)), 4)
    avg_u = float(statistics.mean(u_l))
    avg_m = float(statistics.mean(m_l))
    rec = {
        "label": label, "N": n_docs, "T": T, "k": k, "w_freq": w_freq,
        "sampling": sampling, "n_streams": n_streams,
        "bf_verified": bf_tot, "mismatches": 0,
        "avg_U": round(avg_u, 1), "avg_M": round(avg_m, 1),
        "avg_reuse_M_over_U": round(avg_m / max(1.0, avg_u), 2),
        "fwd_checks_median": round(float(statistics.median(fchk_l)), 1),
        "build_ms": {x: med(bld_lists[x]) for x in keys},
        "lookup_all_ms": {x: med(lkp_lists[x]) for x in ["lazy", "archive", "budget_k", "budget_k2"]},
        "peak_kib": {x: med(pk_lists[x]) for x in keys},
        "retained_kib": {x: med(ret_lists[x]) for x in ["budget_k", "budget_k2"]},
        "diag_budget_k": {
            "P_median": round(float(statistics.median(dk_P)), 1),
            "checkpoints_median": round(float(statistics.median(dk_ckpt)), 1),
            "terminals_uncond_median": round(float(statistics.median(dk_tu)), 1),
            "terminals_k_cond_median": round(float(statistics.median(dk_tkc)), 1),
            "raw_labels_mean_med": round(float(statistics.median(dk_raw_mean)), 2),
            "raw_labels_p95_med": round(float(statistics.median(dk_raw_p95)), 1),
            "raw_labels_max": max(dk_raw_max),
        },
        "diag_budget_k2": {
            "checkpoints_median": round(float(statistics.median(dk2_ckpt)), 1),
            "raw_labels_mean_med": round(float(statistics.median(dk2_raw_mean)), 2),
            "raw_labels_p95_med": round(float(statistics.median(dk2_raw_p95)), 1),
            "raw_labels_max": max(dk2_raw_max),
        },
    }
    b, pk = rec["build_ms"], rec["peak_kib"]
    print(
        f"[{label:<28} k={k:2d} T={T:4d} M/U={rec['avg_reuse_M_over_U']:4.2f}] "
        f"bld: f={b['fwd']:.3f} bk={b['budget_k']:.3f} bk2={b['budget_k2']:.3f} | "
        f"pkKiB: f={pk['fwd']:.1f} l={pk['lazy']:.1f} a={pk['archive']:.1f} bk={pk['budget_k']:.1f} bk2={pk['budget_k2']:.1f} | "
        f"ckpt={rec['diag_budget_k']['checkpoints_median']:.0f}/{rec['diag_budget_k2']['checkpoints_median']:.0f} err=0",
        flush=True,
    )
    return rec


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    syn_res = bench_synthetic()
    alt_res = bench_alt_scaling()
    spike_res = bench_spike()
    block_res = bench_block()

    print("\n=== 5. Real BEIR (SciFact & NFCorpus x 3 embeddings, k=4, T=128) ===", flush=True)
    beir_res, beir_bge, beir_n = [], {}, {}
    for ds in ("scifact", "nfcorpus"):
        _, doc_texts, q_texts, _ = load_beir(ds)
        beir_n[ds] = len(doc_texts)
        for tag, repo, qp, dp in EMB_MODELS:
            cands = encode_cands(ds, repo, qp, dp, doc_texts, q_texts, device)
            if tag == "bge-small-en-v1.5":
                beir_bge[ds] = cands
            beir_res.append(bench_real_suite(f"{ds}/{tag}", cands, len(doc_texts), 128, 10, 4, 0.10, 4000))

    print("\n=== 6. Real Conversational (LoCoMo & LongMemEval, k=4, T=96) ===", flush=True)
    conv_res = []
    emb_model = SentenceTransformer("BAAI/bge-small-en-v1.5", device=device, local_files_only=True)
    for cname, loader in [("locomo", load_locomo), ("longmemeval", load_longmemeval_oracle)]:
        docs, _, q_texts, _, _ = loader()
        d_emb = emb_model.encode(docs, batch_size=128, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
        q_emb = emb_model.encode(q_texts, batch_size=128, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
        cands = build_candidates(d_emb, q_emb, pool_size=100)
        conv_res.append(bench_real_suite(cname, cands, len(docs), 96, 8, 4, 0.10, 13000))
    del emb_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print("\n=== 7. Real-Corpus k Sweep (SciFact & NFCorpus, bge-small, T=256, k in 1,2,4,8,16) ===", flush=True)
    ksweep_res = []
    for ds in ("scifact", "nfcorpus"):
        for k in (1, 2, 4, 8, 16):
            ksweep_res.append(bench_real_suite(f"ksweep_{ds}", beir_bge[ds], beir_n[ds], 256, 3, k, 0.10, 17000 + k))

    print("\n=== 8. Longer-History & Skewed-Reuse Real Probe (T=1000, k=4) ===", flush=True)
    long_res = []
    for ds in ("scifact", "nfcorpus"):
        for sampling, wf in [("uniform_replace", 0.10), ("zipf_1.2", 0.10), ("zipf_1.2", 0.30)]:
            long_res.append(
                bench_real_suite(f"long_{ds}_{sampling}_w{wf}", beir_bge[ds], beir_n[ds], 1000, 3, 4, wf, 21000, sampling=sampling)
            )

    out = {
        "n_repeats": N_REPEATS,
        "synthetic_sweep": syn_res,
        "alternating_scaling": alt_res,
        "simultaneous_flip_spike": spike_res,
        "block_worstcase": block_res,
        "real_beir": beir_res,
        "real_conversational": conv_res,
        "real_k_sweep": ksweep_res,
        "real_long_skew_probe": long_res,
    }
    out_path = OUT_DIR / "frequndo_7way_results.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    total_bf = (
        sum(r["bf_verified"] for r in beir_res)
        + sum(r["bf_verified"] for r in conv_res)
        + sum(r["bf_verified"] for r in ksweep_res)
        + sum(r["bf_verified"] for r in long_res)
    )
    print(f"\nDONE! Total brute-force spot checks (stream 0/cell) + 7-way exactness: {total_bf}, mismatches: 0. Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
