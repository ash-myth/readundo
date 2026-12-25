"""Reproduce the exploratory policy-only routing baseline from ReadUndo-Dashboard.html.

Requires Python 3.10+ only (no network, GPU, or third-party packages).
Usage:
    python systems/readundo_router_audit.py ReadUndo-Dashboard.html
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median, quantiles


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("ReadUndo-Dashboard.html")
    raw = path.read_text(encoding="utf-8").split("const D = ", 1)[1]
    data = json.JSONDecoder().raw_decode(raw)[0]
    exp = data["exp6"]["part_a_hybrid_router"]
    groups = {
        split: set(exp[split]["seeds"] + exp[split]["locomo_convs"])
        for split in ("train_split", "heldout_split")
    }
    assert groups["train_split"].isdisjoint(groups["heldout_split"])

    rows = []
    for src in ("main", "scale"):
        for r in data[src + "_trials"]:
            if r["sync"] == "FULL":
                rows.append(
                    (src, r["seed"], r["policy"], r["m"], r["suffix"], r["selective_scan_pair_ms"], r["selective_jump_pair_ms"])
                )
    for r in data["exp2"]["rows"]:
        # Only history length is available in the dashboard for LoCoMo; matches published totals.
        rows.append(("locomo", r["sample_id"], r["policy"], r["m_deleted"], r["hist_len"], r["scan_ms"], r["jump_ms"]))

    tr, te = ([r for r in rows if r[1] in groups[s]] for s in ("train_split", "heldout_split"))
    assert (len(rows), len(tr), len(te)) == (1560, 980, 580)

    delta = defaultdict(float)
    for _, _, policy, _, _, scan, jump in tr:
        delta[policy] += jump - scan
    print("Training sum of indexed minus scan times (ms):", {k: round(v, 3) for k, v in delta.items()})
    by_policy = {k: v < 0 for k, v in delta.items()}
    print("Policy-only choice (True=indexed):", by_policy)

    rule = exp["learned_rule"]

    def hybrid(r) -> bool:
        _, _, p, m, span, _, _ = r
        if span < rule["min_suffix_span"]:
            return False
        if p == "freq_cap_h1":
            return m <= rule["freq_cap_h1_max_m"]
        if p == "freq_cap_h7":
            return m == 1 and rule["allow_freq_cap_h7_m1"]
        return p == "recency_exp" and m == 1 and rule["allow_recency_m1"]

    def simple(r) -> bool:
        return by_policy[r[2]]

    def stats(subset, pick):
        v = [r[6] if pick(r) else r[5] for r in subset]
        return sum(pick(r) for r in subset), round(sum(v), 2), round(median(v), 2), round(quantiles(v, n=100, method="inclusive")[94], 2)

    print("Held-out summary (indexed_count, total_ms, p50_ms, p95_ms):")
    for label, fn in [("Always scan", lambda r: False), ("Always index", lambda r: True), ("Hybrid", hybrid), ("Policy-only", simple)]:
        print(f"  {label:14s}: {stats(te, fn)}")

    disagree = [r for r in te if hybrid(r) != simple(r)]
    won = sum(1 for r in disagree if (r[6] if simple(r) else r[5]) < (r[6] if hybrid(r) else r[5]))
    print(f"Disagreements: {len(disagree)}; policy-only faster on {won}/{len(disagree)}")
    for src in ("main", "scale", "locomo"):
        sub = [r for r in te if r[0] == src]
        print(
            f"  {src:6s} n={len(sub):3d}: scan={stats(sub, lambda r: False)[1]:.2f} "
            f"idx={stats(sub, lambda r: True)[1]:.2f} hyb={stats(sub, hybrid)[1]:.2f} "
            f"pol={stats(sub, simple)[1]:.2f}"
        )


if __name__ == "__main__":
    main()
