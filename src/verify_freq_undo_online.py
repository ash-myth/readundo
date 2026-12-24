"""Adversarial verification for OnlineFreqUndo (exhaustive + random + LRU/eviction fuzzer).

Verifies:
  1. Exhaustive 3-document tied base scores (k=2, T=5): 38,880 omissions
  2. Random sparse traces (6 bonus functions, k in {1,2,4,8,16}): 21,600 omissions
  3. Adversarial counterexample fuzzer (targeting LRU eviction of past[w], conditional +
     sentinel -1 in the same event, step/plateau bonuses, exact ties, <k / <2k / empty pools,
     and single-append O(T) spike traces)
  4. Prefix-by-prefix exactness: asserts `idx.first[0..t]` matches independent brute-force
     replay after EVERY append t (not just at the end!).
  5. Tight deterministic visit bound: asserts `visits <= T * (k*(k-1) + 1) <= T * k^2`
     AND `max_past_len <= k`!
  6. Block worst-case formula: asserts `visits == 2*r - 1` vs forward formula `r^2 + r - 1`.
"""

from itertools import permutations, product
from math import log1p
from random import Random

from freq_undo_online import OnlineFreqUndo, online_first_changes
from freq_undo_reverse import first_changes


def play(h, k, f, n, d=-1):
    c = [0] * n
    rows = []
    sets = []
    for t, pairs in enumerate(h):
        if t == d:
            sets.append(set())
            continue
        if d == -1:
            keys = [(i, (v + f(c[i]), -p), (v + f(max(0, c[i] - 1)), -p)) for p, (i, v) in enumerate(pairs)]
            rows.append(sorted(keys, key=lambda z: z[1], reverse=True)[: 2 * k])
        hits = {i for i, v in sorted(pairs, key=lambda z: z[1] + f(c[z[0]]), reverse=True)[:k]}
        sets.append(hits)
        for i in hits:
            c[i] += 1
    return sets, rows, c


def check_full(h, k, f, n, check_prefixes=False):
    sets, rows, _ = play(h, k, f, n)
    idx = OnlineFreqUndo(k)
    T = len(rows)
    for t, row in enumerate(rows):
        idx.append(row)
        if check_prefixes:
            rev_prefix = first_changes(rows[: t + 1], k)
            cur_prefix = [t + 1 if v is None else v for v in idx.first]
            assert cur_prefix == rev_prefix, f"PREFIX MISMATCH at t={t}: online={cur_prefix} rev={rev_prefix}"
    first = [T if v is None else v for v in idx.first]
    rev = first_changes(rows, k)
    assert first == rev, f"ONLINE vs REVERSE MISMATCH: online={first} rev={rev}"
    assert idx.visits <= T * (k * (k - 1) + 1), f"BOUND BROKEN: visits={idx.visits} > {T*(k*(k-1)+1)}"
    assert idx.visits <= T * k * k
    assert all(len(v) <= k for v in idx.past.values()), "past[w] exceeded k!"
    for d in range(T):
        clean, _, final = play(h, k, f, n, d)
        expected = next((i for i in range(d + 1, T) if sets[i] != clean[i]), T)
        assert first[d] == expected, f"BF MISMATCH d={d}: got={first[d]} exp={expected}"
        counts = [0] * n
        for t in range(first[d]):
            if t != d:
                for i in sets[t]:
                    counts[i] += 1
        for row in h[first[d] :]:
            order = sorted(row, key=lambda p: p[1] + f(counts[p[0]]), reverse=True)
            for i, _ in order[:k]:
                counts[i] += 1
        assert counts == final, f"FINAL COUNT MISMATCH d={d}"
    return T, idx.visits


def adversarial_fuzz():
    """Actively hunt counterexamples across nasty edge cases."""
    rng = Random(20261224)
    checked = 0
    max_ratio = 0.0

    # 1. Step, plateau, cubic, zero, huge-jump bonus functions
    nasty_bonuses = [
        lambda c: 0,
        lambda c: c // 5,
        lambda c: 10.0 if c >= 3 else 0.0,
        lambda c: 0.0 if c < 2 else (1.0 if c < 6 else 100.0),
        lambda c: float(c * c * c),
        lambda c: 1e-6 * c,
    ]
    for k in (1, 2, 3, 4, 8):
        n = k + 6
        for f in nasty_bonuses:
            for s in range(25):
                # Force frequent ties & LRU cycling of winners/losers
                h = []
                for t in range(30):
                    # Alternate dense near-tied pools and narrow pools
                    m = rng.choice([0, 1, k, k + 1, min(n, 2 * k), n])
                    pool = rng.sample(range(n), m)
                    vals = [rng.choice([-1.0, 0.0, 0.0, 0.0, 1e-6, 1.0]) for _ in pool]
                    h.append(list(zip(pool, vals)))
                t_n, vis = check_full(h, k, f, n, check_prefixes=(s < 3))
                checked += t_n
                max_ratio = max(max_ratio, vis / max(1, t_n * (k * (k - 1) + 1)))

    # 2. Dedicated LRU-eviction trap: keep d=0..r alive while cycling k+4 distinct losers past w=0!
    for k in (2, 4):
        n = 3 * k + 6
        h = []
        # Plant r reads containing {0, 1, ..., k-1}
        r = 12
        for _ in range(r):
            h.append([(i, 10.0) for i in range(k)] + [(n - 1, -100.0)])
        # Cycle losers k .. k+6 touching w=0 near boundary, then mix in conditional + unconditional -1
        for step in range(20):
            loser = k + (step % 7)
            pool = [(i, 10.0) for i in range(k)] + [(loser, 9.5 + (step % 3) * 0.5)]
            if step % 5 == 4:
                pool.append((n - 2, 100.0))  # unconditional sentinel challenger
            h.append(pool)
        t_n, vis = check_full(h, k, lambda c: 0.2 * log1p(c), n, check_prefixes=True)
        checked += t_n
        max_ratio = max(max_ratio, vis / max(1, t_n * (k * (k - 1) + 1)))

    # 3. Dedicated single-append O(T) spike test (all T-1 prior reads finalized in 1 append)
    spike_T = 500
    w_sp = 0.1
    f_hi = w_sp * log1p(spike_T - 1)
    f_lo = w_sp * log1p(spike_T - 2)
    s2 = 1.0 + 0.5 * (f_hi + f_lo)  # beats cooled 0 and 1, loses to uncooled 0 and 1!
    h_spike = [[(0, 1.0), (1, 1.0)]] * (spike_T - 1) + [[(0, 1.0), (1, 1.0), (2, s2)]]
    _, rows_spike, _ = play(h_spike, 2, lambda c: w_sp * log1p(c), 3)
    first_sp, st_sp = online_first_changes(rows_spike, 2, track_append_ns=True)
    assert first_sp[:-1] == [spike_T - 1] * (spike_T - 1), f"got {first_sp[:5]}..{first_sp[-5:]}"
    assert st_sp["visits"] == spike_T - 1  # amortized O(1) per read, yet 1 append did all 499!
    assert st_sp["visits"] <= st_sp["bound_tight"]

    print(
        f"ADVERSARIAL FUZZ PASSED: {checked} omissions (incl. prefix checks), 0 mismatches! "
        f"max(visits / [T*(k*(k-1)+1)]) = {max_ratio:.3f} | "
        f"spike T={spike_T}: total_visits={st_sp['visits']}, append_us p50={st_sp['append_us_p50']} max={st_sp['append_us_max']}",
        flush=True,
    )
    return checked


if __name__ == "__main__":
    tiny = [tuple((i, 0) for i in order) for order in permutations(range(3))]
    ex_total = sum(check_full(h, 2, lambda c: c, 3)[0] for h in product(tiny, repeat=5))
    print(f"Exhaustive 3-document tied base scores, k=2, T=5: {ex_total}", flush=True)

    rng = Random(2112)
    rnd_total = 0
    for k in (1, 2, 4, 8, 16):
        n = 3 * k + 2
        for f in [lambda c: 0, lambda c: c, lambda c: c // 2, lambda c: min(2, c), log1p, lambda c: c * c]:
            for _ in range(30):
                h = [[(i, rng.choice([0, 0.25, 1, -1])) for i in rng.sample(range(n), rng.randrange(n + 1))] for _ in range(24)]
                rnd_total += check_full(h, k, f, n)[0]
    print(f"Random sparse traces, six bonus functions, five k values: {rnd_total}", flush=True)

    fuzz_total = adversarial_fuzz()

    print("T forward_formula online_visits", flush=True)
    for r in (3, 10, 20, 40, 100, 200, 400, 800):
        h = [[(0, 0), (1, 0)]] * r + [[(2, 1), (0, 0), (1, 0)], [(1, 0), (2, 0)]] * r
        _, rows, _ = play(h, 2, lambda c: 0.1 * log1p(c), 3)
        first, st = online_first_changes(rows, 2)
        assert first == [len(h)] * r + [min(len(h), r + 2 * j + 2) if pos == 0 else len(h) for j in range(r) for pos in (0, 1)]
        assert st["visits"] == 2 * r - 1
        print(len(h), r * r + r - 1, st["visits"], flush=True)
    print(f"TOTAL VERIFIED (exhaustive + random + adversarial fuzz): {ex_total + rnd_total + fuzz_total}", flush=True)
