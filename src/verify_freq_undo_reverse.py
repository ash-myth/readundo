"""Exhaustive and random verification for dense and compact FreqUndo-Reverse.

Preserves the exhaustive 3-document tied test (38,880 omissions) and random sparse
test (36,000 omissions across 6 bonus functions and k in {1,2,4,8,16}) from
`FreqUndoReverse/verify.py`, verifying BOTH `first_changes` (dense) AND
`first_changes_compact` (arbitrary/sparse remapped IDs) against independent
brute-force forward replay on BOTH first-change index AND reconstructed final counts.
"""

from itertools import permutations, product
from math import log1p
from random import Random

from freq_undo_reverse import first_changes, first_changes_compact


def run(history, k, f, initial, omit=None):
    counts = initial.copy()
    sets = []
    rows = []
    for t, event in enumerate(history):
        if t == omit:
            sets.append(set())
            continue
        # Stable sort in candidate order is the tie rule.
        ranking = sorted(event, key=lambda pair: pair[1] + f(counts[pair[0]]), reverse=True)
        hits = {i for i, _ in ranking[:k]}
        if omit is None:
            keys = [(i, (s + f(counts[i]), -p), (s + f(max(0, counts[i] - 1)), -p)) for p, (i, s) in enumerate(event)]
            rows.append(sorted(keys, key=lambda node: node[1], reverse=True)[: 2 * k])
        sets.append(hits)
        for i in hits:
            counts[i] += 1
    return sets, rows, counts


def check(history, k, f, initial, check_sparse_ids=False):
    original, rows, _ = run(history, k, f, initial)
    first_d = first_changes(rows, k)
    first_c = first_changes_compact(rows, k)
    assert first_d == first_c, (k, first_d, first_c)
    if check_sparse_ids:
        sparse_rows = [[(f"doc_{i * 1009}", key, down) for i, key, down in row] for row in rows]
        first_s = first_changes_compact(sparse_rows, k)
        assert first_s == first_d, (k, first_s, first_d)
    for d, cut in enumerate(first_d):
        clean, _, final = run(history, k, f, initial, d)
        expected = next((t for t in range(d + 1, len(rows)) if original[t] != clean[t]), len(rows))
        assert cut == expected, (history, k, d, cut, expected)
        # Reconstruct the cut state using original winners, omitting d.
        adjusted = initial.copy()
        for t in range(cut):
            if t != d:
                for i in original[t]:
                    adjusted[i] += 1
        _, _, repaired = run(history[cut:], k, f, adjusted, -1)
        assert repaired == final
    return len(first_d)


def families(c):
    return (0, c, c // 2, min(c, 2), log1p(c), c * c)


if __name__ == "__main__":
    tiny = [tuple((i, 0) for i in order) for order in permutations(range(3))]
    total_ex = sum(check(h, 2, lambda c: c, [0] * 3, check_sparse_ids=False) for h in product(tiny, repeat=5))
    print(f"Exhaustive 3-document tied base scores, k=2, T=5: {total_ex}", flush=True)
    total_rnd = 0
    rng = Random(241226)
    for k in (1, 2, 4, 8, 16):
        n = 3 * k + 2
        for j in range(6):
            values = [families(c)[j] for c in range(64)]
            for idx in range(50):
                h = [
                    [(i, rng.choice([0, 0, 0.25, 1, -1])) for i in rng.sample(range(n), rng.randrange(n + 1))]
                    for _ in range(24)
                ]
                total_rnd += check(h, k, values.__getitem__, [rng.randrange(5) for _ in range(n)], check_sparse_ids=(idx == 0))
    print(f"Random sparse traces, six bonus functions, five k values: {total_rnd}", flush=True)
    print(f"TOTAL VERIFIED (dense + compact vs brute force): {total_ex + total_rnd}", flush=True)
