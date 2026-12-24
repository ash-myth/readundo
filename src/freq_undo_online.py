"""Online exact first-change index for cumulative, unit-increment frequency retrieval.

Provenance:
  Core `OnlineFreqUndo` preserves the independent prototype from `FreqUndoOnline/online.py`
  (24 December 2026) verbatim in logic.

Complexity (append-only history of T events, k >= 1, precomputed top-2k shortlist rows):
  - Deterministic membership visits across all T appends: <= T * (k*(k - 1) + 1) <= T * k^2.
  - Expected amortized total auxiliary indexing time: O(T * k^2) (with O(1) expected dict/
    OrderedDict operations; individual appends may still spike).
  - Live auxiliary storage: O(T * k + U * k) <= O(T * k^2) for U distinct winners.
  - Note: assumes nonnegative integer (or hashable non-`-1`) document IDs and fixed total tie order.
"""

from collections import OrderedDict, defaultdict


class OnlineFreqUndo:
    def __init__(self, k: int):
        self.k = k
        self.active = defaultdict(OrderedDict)
        self.past = defaultdict(OrderedDict)
        self.unresolved = {}
        self.first = []
        self.visits = 0
        self.cursor_breaks = 0

    def append(self, row):
        """Append sorted top-2k `(id, key, decremented_key)` triples (id != -1)."""
        t = len(self.first)
        self.first.append(None)
        for w, _, down in row[: self.k]:
            for j, key, reduced in row[self.k :]:
                if key <= down:
                    break
                label = -1 if reduced > down else j
                cursor = self.past[w].get(label, -1)
                dead = []
                for d in reversed(self.active[w]):
                    # At the previous occurrence, d=cursor had not been inserted yet.
                    if d < cursor:
                        self.cursor_breaks += 1
                        break
                    self.visits += 1
                    if label not in self.unresolved[d]:
                        dead.append(d)
                for d in dead:
                    self.first[d] = t
                    for i in self.unresolved.pop(d):
                        del self.active[i][d]
                self.past[w][label] = t
                self.past[w].move_to_end(label)
                if len(self.past[w]) > self.k:
                    self.past[w].popitem(last=False)
                if label == -1:
                    break
        self.unresolved[t] = {i for i, _, _ in row[: self.k]}
        for i in self.unresolved[t]:
            self.active[i][t] = None


def online_first_changes(rows, k: int, track_append_ns: bool = False):
    """Run `OnlineFreqUndo` over a sequence of precomputed shortlist rows."""
    import time

    idx = OnlineFreqUndo(k)
    append_ns = [] if track_append_ns else None
    for row in rows:
        if track_append_ns:
            t0 = time.perf_counter_ns()
            idx.append(row)
            append_ns.append(time.perf_counter_ns() - t0)
        else:
            idx.append(row)
    end = len(rows)
    first = [end if v is None else v for v in idx.first]
    stats = {
        "visits": idx.visits,
        "cursor_breaks": idx.cursor_breaks,
        "bound_tk2": end * k * k,
        "bound_tight": end * (k * (k - 1) + 1),
        "n_winners": len(idx.past),
        "max_past_len": max((len(v) for v in idx.past.values()), default=0),
        "max_active_len": max((len(v) for v in idx.active.values()), default=0),
    }
    if track_append_ns:
        append_ns_sorted = sorted(append_ns)
        n = len(append_ns_sorted)
        stats["append_us_p50"] = round(append_ns_sorted[n // 2] / 1000.0, 2) if n else 0.0
        stats["append_us_p95"] = round(append_ns_sorted[min(n - 1, int(0.95 * n))] / 1000.0, 2) if n else 0.0
        stats["append_us_max"] = round(append_ns_sorted[-1] / 1000.0, 2) if n else 0.0
    return first, stats
