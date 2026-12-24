# Same final counts, different deletion outcomes

An independent, synthetic order-effect study for FreqUndo. The principal result is an exact construction under a fixed cosine retriever with the same logarithmic count bonus as the experiments. It does not estimate the prevalence of such orders in user traffic. See PROOF.md for the construction and a storage lower bound.

## Main experiment

Keep three documents, three fixed query vectors, a common prefix, the total number of reads of each query, their original per-query winner sets, and the final counts identical. Vary only the order of the remaining queries. At 99,996 events omit the same first A read, index 42,856, in both traces.

| Measured or verified quantity | Interleaved | Grouped |
|---|---:|---:|
| Original counts (w,x,y) | (57141,85711,57140) | (57141,85711,57140) |
| Conditional events | 14,285 | 1 |
| Budget checkpoints, k=2 and B=4 | 3,571 | 0 |
| Changed retained winner sets after omission | 14,284 | 0 |
| Exact final counts | (42856,99995,57139) | (57140,85711,57139) |
| Counts after exact repair of w and y only | (42856,85711,57139) | (57140,85711,57139) |
| Held-out top two, exact / local | yx / yw | yw / yw |
| Budget lookup, µs | 2.827 | 1.253 |
| RawRows lookup, µs | 2290.955 | 1.035 |
| Budget build, ms | 145.082 | 116.850 |
| RawRows build, ms | 56.714 | 52.404 |

The held-out probe is a fourth fixed vector used once after repair. The benchmark times lookup of the cut on 128 sampled omissions, not replay, repair or generation. The 128 queries use matched query types and occurrence ranks. The counterfactual counts above come from separate full replays on the stated omission. Timing here is illustrative. See timings.txt for the full burst-size sweep and the disabled-checkpoint control.

## Reproduce

Python 3.10+ with assertions enabled. Only sensitivity.py also requires NumPy. No models, network or GPU.

    python3 order.py
    python3 cascade.py
    python3 distinguish.py
    python3 dose.py
    python3 sensitivity.py

- order.py constructs unit vectors and uses the three standard basis documents in four dimensions. It compares Budget, NoCheckpoint and RawRows on the same 6,776 omission cases against a from-zero oracle. It separately checks all Budget cuts against the formula on the large paired traces. See verified.txt.
- cascade.py checks full counterfactual trajectories and counts for 10,931 small-trace omissions across all divisors of the listed r values. It separately checks the first A deletion on eight paired long and short runs. See cascade.txt.
- distinguish.py enumerates every bit string for lengths 1 through 8 and verifies both first changes and final x counts. See distinguish.txt.
- dose.py tests matched sizes g. The original rows are prepared before measurement, and builds include initialization. The run uses one warmup, randomized method order and medians of five rounds at T=28,673 and three at T=99,996. Lookup is the median of per-round mean times. Python GC is disabled inside each timed round. The included index code is from the earlier standalone prototypes, not a checkout of the current Windows repository.
- sensitivity.py exercises shuffled suffixes, target score perturbations and a recalculated query schedule. See sensitivity.txt. The float32/float64 check evaluates inequalities at intended counts, not full floating-point replays.

## Robustness and interpretation

The cyclic order is deliberately engineered. At r=1,024 the median checkpoint count across 32 shuffles of the same suffix was zero, versus 256 for the matched cyclic construction. Shuffling may also change the original winners, so only the burst-size sweep is the controlled same-state comparison. The pure cycle is sensitive to fixed score perturbations. At r=14,285 its permitted two-sided score perturbation is about 5.83e-7 in either direction for the intended strict inequalities. No ties were needed in the critical comparisons.

The adjusted-order experiment fixes an altered probe score once and changes the query schedule using the known score ratio. It recovered 1,024 conditional events for each of the nine tested offsets at r=1,024, including ±0.002. Its query histogram and duration can change. It is a separate stress test. Do not claim that arbitrary noisy scores preserve the original matched construction.

## Recommended real-data follow-up

Use existing cached candidate and score rows for distinct queries before the dynamic frequency bonus is applied. Recompute dynamic rankings after each reordering. Compare observed order where available, seeded shuffles, grouped order and controlled interleavings at the same query multiset. Name generated schedules explicitly. Hold out query groups for evaluation if choosing interleavings from observed score gaps. Do not tune the original relevance scores to obtain a failure. Preserve any cells where a planned winner changes, and separately report the matched-winner subset.

For each cell report conditional versus forced events, per-winner cumulative charge between resets, checkpoint count, actual links visited by RawRows, matched query cost, exact changed-set count after a sampled omission and the next held-out retrieval. Report a fixed-history index-query workload separately from committed deletes. A count of zero checkpoints cannot by itself identify the speed contribution of every other implementation choice. Among the real-corpus results quoted in the Phase 6b report, the useful statement is that checkpoint creation was unnecessary for the observed performance in the 39 zero-checkpoint cells.
