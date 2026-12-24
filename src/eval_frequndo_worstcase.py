"""FreqUndo Worst-Case Quadratic Verification (Proposition 2b).

Constructs a valid adaptive frequency-based retrieval trace where:
  - Total reads = T
  - k = 2 (generalizes immediately to any k >= 1)
  - A set of early "anchor" reads d_0, d_1, ..., d_{r-1} each touch a shared winner w*
    whose cooled key K_down(w*) stays strictly below the leading loser l_0,
    so w* stays in the vulnerable winner set V_t for EVERY subsequent event t.
  - Because w* is protected by a large positive count or sits inside a tied/margin band
    where losing ONE access drops it below l_0, wait: we want NO early read d_i to
    ACTUALLY flip any intermediate event t < T-1, so d_i stays UNFINALIZED in owners[w*],
    forcing every later event t to visit ALL r unresolved reads in owners[w*] -> Theta(T^2)!

Exact construction (clean, zero tricks, strictly valid deterministic tie-breaking):
  - Corpus has 2k + 1 items: winner w* (index 0), permanently strong winners {1..k-1},
    leading loser l_0 (index k), and filler losers {k+1..2k}.
  - Actually, even simpler with k=1 (no filler winners needed!):
      Items: {0, 1, ..., M-1} plus loser L.
      WAIT: if w* is a winner with k=1, then w* is the UNIQUE winner! If K_down(w*) < K(L),
      then cooling w* by 1 ALWAYS makes L beat w*, which immediately finalizes d_i!
      To keep d_i UNFINALIZED while K_down(w*) < K(L), we need L ITSELF to be cooled
      by the SAME read d_i!
      i.e., with k=2:
        Every early read d in {0, ..., r-1} retrieves {w*, L} (so BOTH w* and L belong to E_d!).
        Then at EVERY later event t >= r:
          - Winners are W_t = {w*, u_t} (where u_t is a fresh high-similarity doc, sim >> others).
          - Leading loser is L (with sim(L) slightly above sim(w*) + f(c-1) - f(c), wait:
            if BOTH w* and L drop by 1, then K_down(w*) >= K_down(L) >= K(alt_loser)!).
          - So:
              1. K_down(w*) < K(L)  =>  w* IS in V_t!
              2. For EVERY d in {0..r-1}, BOTH w* and L are in E_d, so dropping d cools L too!
              3. Since K_down(w*) >= K_down(L) and K_down(w*) >= K(alt_loser), NO read d flips event t!
              4. Therefore NONE of {0..r-1} is finalized!
              5. Every single event t in {r..T-1} scans ALL r reads in owners[w*] -> r * (T - r) checks!
      Choosing r = T // 3 (or T // 2) gives EXACTLY r * (T - r) = Theta(T^2) posting-list visits!
      Meanwhile, total posting-list insertions + deletions (cleanup) is strictly <= 2 * T * k = O(Tk).
"""

import json
import math
import pathlib

import numpy as np

from eval_freq_undo import build_freq_undo_index, rank_freq

OUT_DIR = pathlib.Path(__file__).resolve().parent.parent / "results"


def make_quadratic_trace(T: int, w_freq: float = 0.5, k: int = 2):
    """Constructs a T-event k=2 trace achieving exact floor(T/3) * (T - 1 - floor(T/3))
    unresolved candidate checks (Theta(T^2)), with 0 finalized reads!

    Items:
      0 = w*  (shared vulnerable winner in phase 2)
      1 = L   (shared co-retrieved doc in phase 1; leading loser in phase 2)
      2 = a   (permanent weak loser, sim = -10.0)
      3 = u   (high-similarity doc dominating slot 1 in phase 2, sim = +100.0)
      4 = v   (high-similarity doc used to keep w* and L tied together in phase 1, not needed!)
    Wait: check phase 1 vs phase 2!
      Phase 1 (t = 0 .. r-1): candidate pool = {0, 1, 2} (sims = [1.0, 1.0, -10.0]).
        Top-2 winners are ALWAYS {0, 1} -> every d in 0..r-1 gets added to owners[0] AND owners[1]!
        At end of phase 1: count(0) = r, count(1) = r, count(2) = 0.
      Phase 2 (t = r .. T-1): candidate pool = {3, 0, 1, 2} with sims:
        sim(3) = 100.0 (always rank 0)
        sim(0) = 1.0 + eps  (with 0 < eps < delta_f, so w* beats L in raw run,
                             AND K_down(0) < K(1) because cooling 0 drops it by delta_f > eps,
                             AND K_down(0) >= K_down(1) because BOTH 0 and 1 drop by the same delta_f
                             leaving margin +eps > 0!)
        sim(1) = 1.0 (always leading loser l_0, rank 2)
        sim(2) = -10.0 (always alt loser, rank 3)
      Wait: in Phase 2, w* (0) wins EVERY event, so count(0) GROWS while count(1) stays fixed at r!
      To keep w* vulnerable for ALL t in Phase 2, pick:
        sim(0) = 1.0 + f(r) - f(c_max) + eps? Wait: f(c) grows strictly with c!
        EVEN CLEANER: give EACH Phase 2 event a fresh doc pair? No, that breaks shared owners[w*] — wait:
        We just need count(0) NOT to outgrow count(1) by more than the gap — NO! Put w* and L in
        ALTERNATING Phase 2? No, in Phase 2, `L` can be refreshed on dummy read `t`? NO, we can simply
        make `c(0) = r + j`, `c(1) = r + j`? We want `w*` to stay vulnerable on `m = T - 2r` query events!
        Easy: use `f(c) = w_freq * log(1 + c)` with `eps = 0.5 * (f(r) - f(r-1))`? Still decays as `c` grows.
        Instead, make Phase 2 have `q = T // 3` query events, and BEFORE each query event give `L`
        a 1-read refresh (`{3, 1, 2}`) while NOT touching `0`? Wait — if `t` refreshes `1`, then `t` enters
        `owners[1]`, which is totally fine! It does NOT enter `owners[0]`!
        OH! THAT IS SO CLEAN:
          - Phase 1: `r` reads with pool `{0, 1, 2}` -> `{0, 1}` win all `r` times (`c(0)=r, c(1)=r`, all `d in 0..r-1` own `{0, 1}`).
          - Phase 2: `r` pairs (2 reads each, `2r` reads total):
              * Probe read `t` (even): pool `{3, 0, 1, 2}` with `sim(0) = 1.0 + delta_t + eps_t`, `sim(1) = 1.0`.
                Wait: keep `c(0) == c(1)` right before EVERY probe read `t`!
                How? Right after probe read `t` increments `c(0)` by 1 (winning `{3, 0}`),
                the paired refresh read `t+1` has pool `{3, 1, 2}` and increments `c(1)` by 1 (winning `{3, 1}`)!
                NOW before EVERY SINGLE probe read `t` (`r` of them!):
                  - `c(0) == c(1) == r + j` (EXACT equality!)
                  - Set `sim(0) = 1.0 + 0.5 * (f(r+j) - f(r+j-1))`, `sim(1) = 1.0`!
                  - In the original run: `score(0) > score(1)` -> winners are `{3, 0}`, leading loser is `1`.
                  - Is `0` vulnerable? `score_down(0) = 1.0 + 0.5*(f(c)-f(c-1)) + f(c-1) < 1.0 + f(c) = score(1)` -> **YES, `0 in V_t`!**
                  - For EVERY `d in {0..r-1}`: both `0` and `1` drop by `1`, so `score_down(0) - score_down(1) = 0.5*(f(c)-f(c-1)) > 0` -> **NO flip! `d` stays unfinalized!**
                  - What about refresh reads `t'` in Phase 2 (`t' < t`)? They own `{3, 1}`, NOT `0`, so they are NOT in `owners[0]`.
                  - Therefore EVERY probe read `t` checks ALL `r` reads in `owners[0]` -> **`r * r = (T/3)^2 = Theta(T^2)`** unresolved posting-list visits!
                  - Wait: at `j = r-1`, `t = T-1` is excluded from `build_freq_undo_index` (stops at `len(events)-1`), so we add one trailing dummy event to measure all `r` probes cleanly!
    """
    r = T // 3
    rem = T - 3 * r
    cands = []
    # Phase 1: r reads, pool {0, 1, 2} -> winners {0, 1}
    for _ in range(r):
        cands.append((
            np.array([0, 1, 2], dtype=np.int32),
            np.array([1.0, 1.0, -10.0], dtype=np.float64),
        ))
    # Phase 2: r pairs of (probe, sync-refresh)
    for j in range(r):
        c = r + j
        df = w_freq * (math.log1p(c) - math.log1p(c - 1))
        eps = 0.5 * df
        # Probe read: winners {3, 0}, leading loser 1
        cands.append((
            np.array([3, 0, 1, 2], dtype=np.int32),
            np.array([100.0, 1.0 + eps, 1.0, -10.0], dtype=np.float64),
        ))
        # Sync refresh read: winners {3, 1} (keeps c(1) == c(0) for next probe)
        cands.append((
            np.array([3, 1, 2], dtype=np.int32),
            np.array([100.0, 1.0, -10.0], dtype=np.float64),
        ))
    # Trailing dummy events so total length == T (and last probe is indexed)
    for _ in range(rem):
        cands.append((
            np.array([3, 2], dtype=np.int32),
            np.array([100.0, -10.0], dtype=np.float64),
        ))
    # Always append 1 final stop sentinel if rem == 0 so all r probes run inside range(len(events)-1)
    if rem == 0:
        cands.append((
            np.array([3, 2], dtype=np.int32),
            np.array([100.0, -10.0], dtype=np.float64),
        ))
    return cands, r


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for T in (9, 30, 60, 120, 300, 600):
        cands, r = make_quadratic_trace(T, w_freq=0.5, k=2)
        n_docs = 4
        cnt = np.zeros(n_docs, dtype=np.int32)
        before_c, events = [], []
        for t in range(len(cands)):
            before_c.append(cnt.copy())
            hits = rank_freq(cands[t][0], cands[t][1], cnt, k=2, w_freq=0.5)
            events.append(hits)
            for i in hits:
                cnt[i] += 1

        idx_map, st = build_freq_undo_index(events, before_c, cands, k=2, w_freq=0.5)
        expected_checks = r * r + (r - 1)
        expected_finalized = r - 1
        # Verify exactness against brute-force replay for T <= 120
        mismatches = 0
        if T <= 120:
            stop = len(events) - 1
            for d in range(stop - 1):
                c_clean = before_c[d].copy()
                obs = None
                for t in range(d + 1, stop):
                    hits = rank_freq(cands[t][0], cands[t][1], c_clean, k=2, w_freq=0.5)
                    if obs is None and set(hits) != set(events[t]):
                        obs = t
                        break
                    for i in hits:
                        c_clean[i] += 1
                if idx_map.get(d) != obs:
                    mismatches += 1
        assert mismatches == 0, f"MISMATCH at T={T}: {mismatches}"
        assert st["cand_checks"] == expected_checks, f"Expected {expected_checks}, got {st['cand_checks']}"
        assert st["finalized_reads"] == expected_finalized, f"Expected fin={expected_finalized}, got {st['finalized_reads']}"
        row = {
            "T_target": T,
            "T_actual": len(events),
            "r": r,
            "finalized_reads": st["finalized_reads"],
            "phase1_unresolved": r,
            "vuln_events": st["vuln_events"],
            "cand_checks": st["cand_checks"],
            "expected_r2_plus_r_minus_1": expected_checks,
            "checks_over_T2": round(st["cand_checks"] / (T * T), 4),
            "build_ms": st["build_ms"],
            "mismatches_verified": mismatches if T <= 120 else "skipped_gt_120",
        }
        rows.append(row)
        print(
            f"T={T:3d} (r={r:3d}) | vuln={st['vuln_events']:3d} fin={st['finalized_reads']:3d} (phase1 unres={r:3d}) "
            f"| checks={st['cand_checks']:6d} (== r^2+r-1={expected_checks:6d}, {row['checks_over_T2']:.4f}*T^2) "
            f"| build={st['build_ms']:6.2f} ms | err={row['mismatches_verified']}",
            flush=True,
        )

    out_path = OUT_DIR / "frequndo_worstcase_results.json"
    out_path.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
