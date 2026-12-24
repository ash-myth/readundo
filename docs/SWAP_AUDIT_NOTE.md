# ReadUndo adjacent-swap audit

This standalone research package includes proofs, two exact tests for the local repository and synthetic verification. No BEIR, LoCoMo or LongMemEval scores are bundled. The supplied archive contained the earlier pilot. The latest local repository and Phase 7 matrix files were not accessible here.

## Reproduction

Python 3.10+ and NumPy. Run with assertions enabled from this directory.

    python3 balanced.py
    python3 verify.py

- balanced.py runs the two-query cosine example, 64 corners of static-score perturbations of magnitude 0.017 at T=100, and both traces up to T=100,000. It checks the full original and deleted winner sequences, cut results for all d on three index implementations, the local repair probe and Budget checkpoint count. See balanced.txt.
- verify.py tests noncontraction on 144,342 finite transitions, 176,418 two-event equivalences, 16,500 full suffix comparisons on small random histories, and 13,920 directed synthetic query pairs. Both tie-heavy and plateau cases are included. The 447 witnesses among 15,504 matched random cases use a deliberately synthetic distribution. The 5,606 directed hits in the pair check come from different synthetic scores. Neither estimates real-world prevalence. See verified.txt.
- PROOF.md gives the analytical arguments. The reference index modules are copied from earlier standalone implementations. No repository changes or external pushes were made.

## First experiment, existing query schedules

    python3 schedule.py static_scores.npy event_ids.npy --k 4 --weight 0.1 --sample 32 --seed 711

Use a [Q,N] NumPy matrix of original unmodified static scores and a one-dimensional integer array of query row IDs in chronological order. Keep the full eligible pool, including losers, and a consistent document universe. Use -inf for an absent candidate. The CLI assumes at least k finite candidates per event, zero initial counts, float64 computation and smaller column ID winning ties. If the repository uses different precision, tie positions or fixed per-event pools, pass its exact winner function to swap.scan instead. Its pick(event,counts) must return distinct IDs without changing counts. Do not substitute an original-run top-2k row for the full candidate pool when rescoring a changed state.

The CLI samples deletion positions uniformly without replacement among 0 through T-3. For every d it tests all adjacent pairs strictly after d, excluding identical query IDs from the reported denominator. It returns the number of tested (d,t) pairs, clean-matched pairs, witnesses, affected deletions and one example per affected deletion. One witness is independently replayed in both orders with and without deletion. The example.txt file is the output for the ten-read alternating synthetic trace. For integration use the identical Phase 7 omission IDs when possible. Report the number of omissions with no eligible pair. Stratify by schedule and corpus, and avoid treating correlated swaps as independent trials.

## Second experiment, controlled repeated-query schedules

    python3 pairs.py static_scores.npy --k 4 --weight 0.1 --length 32

Run separately per common memory pool. Do not mix unrelated users or sessions. The matrix must use the same scoring and eligibility conventions as above. The scan tests all ordered distinct query IDs and reports different-top-k cases, eligibility, strict directed hits, mutual unordered pairs and best-margin examples. It checks the strongest available examples by exact replay. In a hit B is the anchor and A is the rival. The critical weight is the tie threshold, so count a strict hit only above it. A reported margin m>0 permits independent static-score perturbations strictly smaller than m/2 in the relevant entries. Confirm any near-boundary cases with the production ordering. Do not silently change scores, weights, pools or ties to obtain a hit.

For a reporting pass, freeze the Phase 7 values of k and weight and include zero-hit cells. Separate the random-query group from the selected close-margin group. Record both the total number of pairs and the number of distinct affected query IDs. For naturally sourced schedules, report the adjacent-swap findings separately from synthetic schedules built using real scores. Both tests run on CPU using existing scores.
