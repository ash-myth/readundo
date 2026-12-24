"""Independent Tightness Construction for OnlineFreqUndo (Proposition 5b).

Shows the upper bound `T * (k*(k - 1) + 1)` on membership tests for `OnlineFreqUndo`
is asymptotically tight (matching lower bound `Omega(T * k^2)`), approaching ratio 1.0
arbitrarily closely as r -> infinity for every k >= 1.

Construction (T = r + k + 1, linear bonus f(c) = c, deterministic tie order):
  - Seed phase (r events, t = 0..r-1): all return S = {0, ..., k-1} (every seed has A_d = S).
  - Rotation phase (k events, j = 0..k-1): loser is l_j = j in S, winners are
    {u_j} cup (S \\ {j}) where u_j is a fresh high-score dummy item (u_j = k + 1 + j).
    With base(w) = 1.0 - c_w (so K(w)=1.0, D(w)=0.0) and base(l_j) = 0.5 - c_{l_j}
    (so K(l_j)=0.5, D(l_j)=-0.5), every (w, l_j) emits conditional label l_j in S,
    forcing every seed d in 0..r-1 to pass all k*(k - 1) distinct membership tests
    without finalizing.
  - Finalizer (1 event, t = r + k): winners are S (K=1.0, D=0.0); loser is fresh
    zero-count item z = k (K=D=0.5 > 0.0), emitting sentinel -1 on the first winner
    and finalizing all r seeds in exactly +1 test each -> exactly k*(k - 1) + 1 tests!

Note: This establishes tightness for `OnlineFreqUndo`'s worst-case membership tests,
NOT a universal lower bound over all possible algorithms.
"""

from collections import OrderedDict, defaultdict
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "results"


def make_tight_trace(k: int, r: int):
    """Build T = r + k + 1 event trace with f(c) = c."""
    S = list(range(k))
    counts = defaultdict(int)
    trace = []

    def add_event(event_pairs):
        # event_pairs: list of (doc_id, base_score)
        keys = []
        for pos, (di, base) in enumerate(event_pairs):
            c = counts[di]
            ok = (base + c, -pos)
            dk = (base + max(0, c - 1), -pos)
            keys.append((di, ok, dk))
        ranked = sorted(keys, key=lambda x: x[1], reverse=True)
        row = ranked[: 2 * k]
        trace.append((event_pairs, row))
        for di, _, _ in ranked[:k]:
            counts[di] += 1

    # Phase 1: r seed reads returning S = {0..k-1}
    for _ in range(r):
        add_event([(i, 1.0) for i in S])

    # Phase 2: k rotation events, loser l_j = j, dummy winner u_j = k + 1 + j
    for j in range(k):
        u_j = k + 1 + j
        ev = [(u_j, 1000.0)]
        for w in S:
            if w != j:
                ev.append((w, 1.0 - counts[w]))
        ev.append((j, 0.5 - counts[j]))
        add_event(ev)

    # Phase 3: 1 finalizer event with zero-count item z = k (K=D=0.5 > D(w)=0.0)
    z = k
    ev_fin = [(w, 1.0 - counts[w]) for w in S] + [(z, 0.5)]
    add_event(ev_fin)
    return trace


def make_tight_trace_log1p(k: int, r: int, w_freq: float = 0.1):
    """Concave f(c) = w_freq * log(1+c) tightness witness (T = r + k + 1).

    Uses k-1 filler items B (always win), focal winner w in A={0..k-1}, and z = 2k-1.
    At step w, decrementing both w and any rival in A leaves w above rival because
    delta_{r+1} > delta_r / 2  <=>  (1 + 1/(r+1))^2 > 1 + 1/r (r^2 + r - 1 > 0 for r >= 1).
    """
    import math

    def bonus(c):
        return w_freq * math.log1p(c)

    f_r = bonus(r)
    f_rp1 = bonus(r + 1)
    delta_r = f_r - bonus(r - 1)
    fillers = [(i, f_rp1 + 1.0) for i in range(k, 2 * k - 1)]
    z = 2 * k - 1
    counts = defaultdict(int)
    trace = []

    def add_event(event_pairs):
        keys = []
        for pos, (di, base) in enumerate(event_pairs):
            c = counts[di]
            ok = (base + bonus(c), -pos)
            dk = (base + bonus(max(0, c - 1)), -pos)
            keys.append((di, ok, dk))
        ranked = sorted(keys, key=lambda x: x[1], reverse=True)
        row = ranked[: 2 * k]
        trace.append((event_pairs, row))
        for di, _, _ in ranked[:k]:
            counts[di] += 1

    # Phase 1: r seed reads returning A = {0..k-1}
    for _ in range(r):
        add_event([(i, 0.0) for i in range(k)])

    # Phase 2: k events, one focal w in A with all k-1 rivals in A
    for w in range(k):
        ev = list(fillers)
        ev.append((w, delta_r / 2.0))
        for rival in range(k):
            if rival != w:
                offset = (f_r - f_rp1) if rival < w else 0.0
                ev.append((rival, offset))
        add_event(ev)

    # Phase 3: finalizer with B, w=0 (count r+1), and zero-count z halfway between K and D
    w0_orig = f_rp1 + delta_r / 2.0
    w0_down = f_r + delta_r / 2.0
    ev_fin = list(fillers) + [(0, delta_r / 2.0), (z, 0.5 * (w0_orig + w0_down))]
    add_event(ev_fin)
    return trace, bonus


def replay(raw_events, k: int, omit: int, bonus_fn=lambda c: c):
    counts = defaultdict(int)
    winners = []
    for t, event_pairs in enumerate(raw_events):
        if t == omit:
            winners.append(set())
            continue
        ranked = sorted(
            ((event_pairs[pos][1] + bonus_fn(counts[event_pairs[pos][0]]), -pos, event_pairs[pos][0]) for pos in range(len(event_pairs))),
            reverse=True,
        )
        ws = {di for _, _, di in ranked[:k]}
        winners.append(ws)
        for di in ws:
            counts[di] += 1
    return winners, counts


def audit(k: int, r: int, mode: str = "linear"):
    if mode == "log1p":
        full, bonus_fn = make_tight_trace_log1p(k, r)
    else:
        full, bonus_fn = make_tight_trace(k, r), (lambda c: c)
    raw_events = [ep for ep, _ in full]
    rows = [row for _, row in full]
    winners = [{di for di, _, _ in row[:k]} for row in rows]

    # Exact OnlineFreqUndo tracking per-deletion tests
    active = defaultdict(OrderedDict)
    past = defaultdict(OrderedDict)
    first = [None] * len(rows)
    tests = [0] * len(rows)

    for t, row in enumerate(rows):
        for w, _, down in row[:k]:
            for rival, key, reduced in row[k:]:
                if key <= down:
                    break
                label = -1 if reduced > down else rival
                cursor = past[w].get(label, -1)
                dead = []
                for d in reversed(active[w]):
                    if d < cursor:
                        break
                    tests[d] += 1
                    if label not in winners[d]:
                        dead.append(d)
                for d in dead:
                    first[d] = t
                    for i in winners[d]:
                        del active[i][d]
                past[w][label] = t
                past[w].move_to_end(label)
                if len(past[w]) > k:
                    past[w].popitem(last=False)
                if label == -1:
                    break
        for i in winners[t]:
            active[i][t] = None

    for d in range(len(rows)):
        clean, _ = replay(raw_events, k, d, bonus_fn)
        expected = next((t for t in range(d + 1, len(rows)) if winners[t] != clean[t]), None)
        assert first[d] == expected, (mode, k, r, d, first[d], expected)

    bound = k * (k - 1) + 1
    assert first[:r] == [len(rows) - 1] * r, f"first[:r] mismatch for {mode} k={k}, r={r}"
    assert tests[:r] == [bound] * r and max(tests) == bound, f"{mode} tests[:r]={tests[:5]} bound={bound} max={max(tests)}"
    return len(rows), bound, sum(tests), sum(tests) / (bound * len(rows))


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = {}
    for mode in ("linear", "log1p"):
        print(f"=== mode={mode} ===", flush=True)
        print("k,r,T,tests_per_seed,total_tests,ratio", flush=True)
        checks = 0
        records = []
        for k in (1, 2, 4, 8, 16):
            for r in (1, 4, 32, 128, 512):
                t_len, bound, total, ratio = audit(k, r, mode=mode)
                checks += t_len
                records.append({
                    "k": k, "r": r, "T": t_len,
                    "tests_per_seed": bound, "total_tests": total,
                    "bound_utilization_ratio": round(ratio, 6),
                    "bound_utilization_pct": round(ratio * 100.0, 2),
                })
                print(f"{k},{r},{t_len},{bound},{total},{ratio:.6f}", flush=True)
        print(f"First-change comparisons passed ({mode}): {checks}", flush=True)
        summary[mode] = {"total_first_change_comparisons": checks, "records": records}
    (OUT_DIR / "frequndo_online_tightness_results.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
