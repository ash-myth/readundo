# ReadUndo Phase 8 | Independent review

Scope covers the uploaded README, RESULTS and PROOFS snapshots. The local commit, result JSON, schedule arrays and score matrices were unavailable. The checks in this package use the printed table and independent constructions. None of the new numbers below represents an additional run on a real corpus.

## Recommended headline

On schedules constructed from unchanged benchmark scores, 42 of 76 tested schedules contained at least one adjacent swap that preserved final counts but changed the result of an earlier deletion. For LoCoMo at k=4 and weight 0.10, 29 of 48 sampled omissions in the schedule without query replacement admitted at least one such swap. In a separate selected close-margin interleaved LoCoMo schedule, the distance between the two exact post-deletion count vectors grew from 2 to 992. This implies that at least 248 of the 495 subsequent shared reads returned different top-2 sets across the two replays.

Treat this as a report of the supplied experiment. Before publication, produce the denominators for all 76 schedules, replace the row with 1+ entries by exact counts, and confirm that the published LoCoMo example is the one actually replayed. An existence search over many swaps per omission is different from sampling one swap uniformly. If counting each (schedule,d,t) once, call 782 the number of witnesses. State how many distinct schedules, (schedule,d) and (schedule,t) pairs those witnesses cover and how many eligible triples were searched. Only selected examples were replayed, according to the report.

## 1. Patch to Theorem 12

The conclusion is correct including evenness. One case in the proof needs repair. Let delta=c-d, A=W(c) minus W(d), C=W(d) minus W(c), and m=|A|=|C|. The exact increment of the L1 gap is

    2(m-r),  r=|{i in A : delta_i<0}|+|{j in C : delta_j>0}|.

At i in A the absolute gap increases by one when delta_i>=0 and decreases by one otherwise. At j in C it increases by one when delta_j<=0 and decreases by one otherwise. For every such pair i,j the opposing rankings imply delta_i>0 or delta_j<0. In particular a negative i and a positive j cannot coexist. Hence r<=m and the gain is a nonnegative even integer no greater than 2m.

The original sentence assigning zero gain whenever exactly one strict inequality holds misses equality on the other coordinate. For k=1 with scores (0,0.03,-0.5), f(c)=0.1 ln(1+c), c=(1,0,1) and d=(0,0,2), the first run selects 0 and the second selects 1. The L1 gap grows from 2 to 4 despite delta_1=0. check_bound.py verifies the identity on 734,832 finite cases. The 99,120 flagged equality cases include repeated state and ordering combinations.

## 2. Correct normalization of the LoCoMo witness

With zero-based t=15, swapped positions 15 and 16, the shared suffix has L=512-15-2=495 events. The reported immediate gap G0=2 between the two deleted states implies exactly one positive and one negative unit, because both have the same count sum. More generally m cannot exceed the larger of the positive and negative support sizes of delta. Indeed if one i in A has delta_i<=0, then all j in C have delta_j<0. Otherwise all i in A have delta_i>0. Consequently the first suffix event can add at most two units. Each later common event can add at most 2k=4. The family-wide ceiling conditional on G0=2 is therefore

    G_final <= 2+2+494*4 = 1,980.

The ceiling is attainable in the model. check_bound.py reproduces a strict-cutoff example at the same T,k,weight,d,t with seven basis documents and five fixed cosine queries. Both clean trajectories are identical. After omitting d the gaps at positions 16,17,18 and 511 are 2,4,8 and 1,980. The proof does not determine the maximum possible under the particular LoCoMo score matrix or the chosen query multiset. Remove the 99.8% claim. Even the valid 992/1,980 ratio is less informative than the following consequence.

Let J count differing top-k sets over the common suffix. Then 2kJ >= G_final-G0. In this row J>=ceil(990/4)=248. The two deleted trajectories accumulated at least 495 unmatched winner slots on each side. A gap of 992 is 496 times the initial distance. It is neither 992 changed reads nor the error of a local repair method. Recover J directly using replay_witness.py.

A second consequence follows by the triangle inequality. A repair rule given only the common clean final counts, the same omitted event and identical prefix information must return the same estimate for both histories. At least one L1 error is at least 496. This applies only if the repair rule cannot distinguish the histories using other retained information. An oracle that knows the exact repaired values on the touched coordinates need not receive identical inputs.

## 3. Proposition 13 proof and reporting

Let X and Y be the static winners of B and A respectively, p=|Y minus X|>0. The strict directed condition ensures A returns X after one B. Further X wins preserve this. Both clean histories therefore return X throughout, and the right history still returns X after deleting its first B. On the left the first retained A returns Y, then B returns Z. Every member of Y has count at least one and each outsider at most one. The next A therefore returns Y and repeated A reads preserve it. The amount outside X is (T-2)p+|Z minus X|. The L1 gap is twice this by equal total counts and the right trajectory assigning T-1 to every member of X. Oracle local repair on the left leaves precisely this outside mass as error. The right repair is exact.

Under the reverse strict condition as well, Z=Y and any continuation using A and B preserves the selected set in either world. The exact left state has T-1 on Y. Its oracle-local counterpart has T-1 on X intersect Y and zero everywhere else. Re-querying B on this repaired state preserves the entire static X because only members of X have been boosted. Re-querying B on the exact state returns Y by mutuality. Thus every qualifying strict mutual pair guarantees the B disagreement under the specified construction, including those not individually replayed. B is a repeated probe from the history. To claim held-out generalization measure a distinct query not used in selecting the pair or constructing the history.

At T=1,000 a mutual gap is exactly 1,998p. Ten entries in the last RESULTS column violate divisibility if interpreted as mutual gaps. The column label suggests the gap is for the best directed example while the flag is for the best mutual example. Split the columns and record the pair IDs and p for each. Do not reassign margins or gaps without checking the JSON. For k=2 a mutual gap must be 1,998 or 3,996. The SciFact 1,996 cannot belong to the mutual example.

The mutual pair count also does not imply that all queries participate. The NFCorpus 323/323 entry is labeled targets and anchors for the directed search. Count unique endpoints of mutual edges separately.

## 4. Table totals and prevalence

Recomputed from the 16 displayed rows. Denominators include all distinct row-ID pairs including any with identical static winner sets.

| Weight | Directed hits / ordered tests | Mutual hits / unordered tests |
|---|---:|---:|
| 0.10 | 11,540 / 5,589,656 | 1,719 / 2,794,828 |
| 0.30 | 597,631 / 5,589,656 | 127,150 / 2,794,828 |
| Combined | 609,171 / 11,179,312 | 128,869 / 5,589,656 |

These are pair-by-configuration totals. For fixed scores and k the qualifying strict sets at 0.10 are nested in those at 0.30. The number of unique qualifying (dataset,k,pair) keys across both weights therefore equals the higher-weight count, assuming the identical matrix and tie policy. Deduplicating across k requires IDs. Report the cell rates and distributions by corpus. Higher reward weight can degrade clean retrieval, so report clean retrieval quality alongside these rates.

## 5. Other editorial corrections

- README should distinguish original endpoint equality from identical per-position winner sets. Corollary 2 guarantees preservation per event identity in the clean run. The two clean sets at swapped positions can differ. Theorem 11 is stronger.
- Separate generated orderings from naturally observed chronological usage. Define without replacement over IDs and check repeated strings independently. Report per-conversation or per-user candidate isolation on both conversational corpora. If pooled, label it explicitly and repeat the audit within a shared permitted memory scope. Use true chronological order only where the dataset supplies it.
- In the standalone swap scanner the strongest example is selected by immediate gap. Do not call this the maximum final gap without replaying all witnesses. State the exact unit of selection in the integrated code.
- The final remark in Priority 15 of RESULTS and the scope paragraph after Theorem 10 in PROOFS each appear twice. The first sentence of the Theorem 11 proof about index 1 should specify that index 1 is the first divergence after omitting index 0. It is not the only changed read.

## Reproduction

Run Python 3.10+ with assertions enabled. Only replay_witness.py and test_audit.py require NumPy.

    python3 check_bound.py
    python3 test_audit.py
    python3 table_check.py path/to/RESULTS.md
    python3 replay_witness.py static_scores.npy event_ids.npy --k 2 --weight 0.30 --d 14 --t 15

Use the exact original schedule IDs and full unmodified Q by N score matrix. The CLI uses zero-initialized counts, float64 log1p, smaller document ID for ties and at least k eligible documents per event. Adapt the ranking call if the source implementation uses a different tie policy or precision. The output includes the exact number of differing suffix reads, both local oracle errors, both changed-set counts relative to clean replay, and a histogram of replacements and cancellations. bound.txt and audit_examples.txt are synthetic reference runs. table.txt contains the arithmetic check on the supplied results.
