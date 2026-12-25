# Phase 9 review and a bounded-bonus experiment

## What the supplied evidence supports

I reviewed the uploaded README, PROOFS and RESULTS snapshots. I did not have the local commit 764a8e7, its JSON, matrices or exact probe IDs. The Phase 9 numbers below are checks of the printed tables. The new scripts in this folder run independently on synthetic data.

The strongest empirical evidence is the existence of matched histories in every isolated LoCoMo conversation at k=4. In five of ten, the reported selected comparisons changed at least one probe set. The corresponding fraction of all uniformly sampled deletions is unknown. Provide the eligible and clean-matched counts per conversation. In the earlier pooled search 782/483,634 clean-matched triples were witnesses (0.162%). The 42/76 figure counts schedules with at least one witness. Those denominators address different questions.

The nine selected comparisons pit two exact deleted histories against each other. They establish ambiguity given identical clean endpoints. Measuring local repair requires comparing local and exact outputs within the same history. Comparing an exact index to replay is a third experiment. Give the three experiments distinct labels throughout.

From the printed denominators, rounded paired Hit@k values and flip counts, the inferred transitions are as follows. Confirm against IDs in the JSON.

| Selected comparison | Original hits | Swapped hits | Gains | Losses |
|---|---:|---:|---:|---:|
| LoCoMo interleaved | 1/1502 | 3/1502 | 2 | 0 |
| NFCorpus shuffled | 16/291 | 15/291 | 4 | 5 |
| LongMemEval grouped | 1/452 | 1/452 | 1 | 1 |
| Other six | | | 0 | 0 |

That gives 13 hit-changing witness-query pairs, seven gains and six losses. The local model sample covered none. Include LongMemEval in the follow-up. Context change means at least one member changed. A changed set, a gold hit change, a changed answer string and a correctness change are four different endpoints. Repeated query IDs across schedules are correlated. The 1,502/1,502 comparison had just two gold changes, and the 1,278/1,278 comparison had zero hits on either side. Report the observed absolute Hit@k range 0 to .055 in the README next to the large changes. Add static dense results on the identical probes before estimating the quality loss attributable to the bonus.

## Proof notes

The corrected Theorem 12 identity holds for integer increments and monotone bonuses including a hard cap. Of the 2m unpaired increments, r decrease the gap and the others increase it. Monotone total ranking prevents a matched opposing pair from both decreasing the gap. Hence the gain is 2(m-r). This applies to raw counts on a shared suffix. Score differences and answer differences need not grow. A decayed state can contract even with identical winners, so study it separately. Remove the duplicate scope paragraph after Theorem 10. Theorem 11's B probe is repeated.

The uploaded PROOFS has Proposition 13's statement followed directly by Section 7. Suggested proof follows.

The directed inequality makes A return X after one B. More X wins preserve that choice, including on B itself. The clean histories and the deleted right history therefore select X throughout. In the deleted left history A selects Y and B then selects Z. At that point every Y member has count at least one and every outsider at most one. Static A ranks Y first, so its remaining repeats select Y. Outside X the total is (T-2)|Y minus X|+|Z minus X|. This is exactly the error after restoring all X counts locally. The gap between deleted histories is twice that amount by equal total mass and the right state filling X to T-1 each. Mutuality gives Z=Y and both query types keep selecting the same initial set for any continuation. The exact left state therefore returns Y on B, while the local repair boosts only X intersection Y and returns X.

## Phase 10 handoff

1. Independently audit PROPOSITIONS.md. Run the scripts below with assertions enabled. Retain the original Phase 9 exports. Generate the full table of hit transitions before any top-n filter.
2. Start from the same static matrices, deterministic tie order and isolated candidate pools. Fix seeds and separate conversations for calibration and evaluation, for example leave one conversation out at a time. Keep schedule IDs, probe IDs and duplicate normalized strings separate. Freeze the probe split before selecting witnesses. Use full pools or justify the shortlist under the new scoring rule.
3. Compare dense, uncapped, and capped policies. One illustrative grid has w in {.02,.10}, C in {.01,.02,.04,.08,.12}. Compute h and realized saturation fractions. At w=.10, any C<=.06931 effectively rewards only the first win. Include h>1. One proposed selection rule is the largest cap per weight whose mean lower bound on validation retains 95% of dense validation Hit@k, falling back to zero. This is a proposed threshold, not a reported result. Publish the complete curve, including zero and failed settings. Never select caps on final test outcomes.
4. Recompute both clean and deleted trajectories under each policy. Recheck old swaps and separately search for new swaps. Report any old pairs that lose clean equality. Use a sample of ordinary deletions with no swap search as the primary prevalence estimate. For the matched-history experiment report eligible, clean-matched, witness, distinct-deletion and distinct-schedule counts. Select by a prespecified rule using only history. Treat deliberately amplified examples separately.
5. For each frozen probe record original and swapped exact contexts, local versus exact on each side, static dense Hit@k, both hit directions, replaced document count, top-1 and rank-only changes. Save the raw and clipped state gaps. Report per-conversation rates and paired differences, including conversations with zero changes. If bootstrapping, resample conversations and show all ten values. The number of independent conversations is small.
6. Compare cap_index.py with brute-force and existing Forward and RawRows on the same top-2k input. Separate shortlist creation, first-change lookup, retained memory, and full suffix replay. Verify sum_i min(c_i,h), fraction of candidate omissions, posting visits and exact first-change agreement. Do not silently truncate raw counts.
7. Only then use GPU time. Include all 13 old gold transitions in a labeled diagnostic cohort. Keep a separate cohort for the capped policies and a random unfiltered cohort. For each test compare the same query across frozen contexts, counterbalance display order for blinded judging, and report answer correctness on answerable questions, evidence support and abstentions. Use task-appropriate labels for IR datasets that lack reference answers. Run an identical-context control. Keep policy, witness, query and model IDs. Publish null results if meaningful differences disappear at useful quality.

## Run locally

Use Python 3.10+ and NumPy. From this directory run the following commands.

```sh
python check_index.py
python check_positions.py
python check_quality.py
python capped_swap.py
```

The files checks.txt, positions.txt and swap.txt capture the reference outputs. There are 41,472 exhaustive and 13,997 random omission comparisons, 12 size constructions, 1,172 decoded schedules and 17,496 bounded perturbations. These verify different properties. Keep these counts separate from the paper's existing totals. The full-pool demo runs twelve replays of roughly 100,000 reads. No downloaded model is used.

For real frozen probes call quality.evaluate(rows,golds,k,C,left,right) with a score row and iterable of gold IDs per query, and two additive document bonus vectors. Return indices are relative to the input rows. Save a mapping to the original query IDs. Reorder columns to match your production tie order before calling. The function does not update counts between probes. For the index use CapIndex(n,k,bonus) with a table f(0),...,f(h), append dictionaries {doc_id:base_score}, and query index.first.get(d). The index stores no full suffix.

## Related work and positioning

A targeted check gives the following boundaries. This is not an exhaustive priority search.

- [Is Agent Memory a Database?](https://arxiv.org/abs/2605.26252) explicitly models salience writes and erasure of derived state. Cite it as motivation.
- [From Faulty Memories to Corrected Actions](https://arxiv.org/abs/2608.10502) selectively replays affected work via dependency graphs. Explain that a displaced competitor can matter even when it was absent from the omitted winner set. Compare exactness under fixed inputs.
- [Forgetting Without Restarting](https://arxiv.org/abs/2609.04875) studies replay for agent execution state. Define the smaller deterministic retrieval model precisely.
- [AfterDeleteBench](https://arxiv.org/abs/2610.31366) uses matched exposure conditions to measure recovery of secrets. The present public-corpus outputs demonstrate retrieval differences and cannot establish disclosure.
- [Retroactive Data Structures](https://erikdemaine.org/papers/Retroactive_SODA2004/) supplies the broader operation-deletion framework. Distinguish a first-change index for single omissions from a fully retroactive dynamic structure.

A defensible paper question is how much history a frequency-reinforced retriever must retain to undo one read exactly, and when a changed history is observable despite high retrieval quality. Avoid claiming priority for salience updates, selective replay or deletion effects in general.
