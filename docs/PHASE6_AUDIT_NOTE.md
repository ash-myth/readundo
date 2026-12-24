# Phase 6 audit and checkpoint ablation

This package tests two experimental controls against the standalone Budget implementation. It contains no new real-corpus measurements and makes no changes to the main repository. All times below are local synthetic measurements. The Phase 6 report supplied the 5,500 real-corpus spot checks. The local commit, current proofs and seven-way JSON were unavailable here.

## Reporting correction

The same 512,604 full-replay cases are run on each endpoint. The stress harness has six k values, four seeds and three budgets, with one index per budget per seed. It tests all omissions at each prefix through length 7k+5. Summing 4 times the triangular number of 7k+5 for k in {3,5,7,10,13,17} gives 71,648 per setting. That reproduces 214,944 across B=k, 2k and k². The extra 5,500 real spot checks belong to the benchmark suite. Keep these units separate.

- Standalone checks per endpoint equal 512,604+71,648=584,252. If each real spot check compared both endpoints with replay, this rises to 589,752 per endpoint.
- 1,245,652 equals 2*512,604+3*71,648+5,500. This is a sum of endpoint comparisons, multi-budget stress comparisons and benchmark cases. Calling 733,048 a per-endpoint count includes the other two stress settings.
- The prior scripts reuse traces. Counts describe checks, not independent draws from a population.

The claim that Forward wins memory across all rows needs the qualifier "among online indexes" if offline Reverse wins on all six T=1,000 rows. Check each table scope against the local JSON before publishing.

## Two controls

NoCheckpoint uses exactly the same code as Budget with B=k² except that its threshold is above capacity*k. No possible local scan can open a checkpoint. This deliberately exceeds the theorem's budget range for the ablation. On any trace with zero created checkpoints the path through extraction, trimming, link creation and lookup is the same. It can differ in allocation details and timings. Any claimed gain over this control on those rows requires investigating measurement variance.

RawRows is a simpler baseline. For winner w keep the next event t where the cooled key D_t(w) is below the original leading loser's key. A shared pending link can serve many earlier reads. Each event stores one list of shortlisted losers only if an earlier occurrence of at least one vulnerable winner exists. The omission snapshots capture links after processing their own event.

Before first divergence, exactly the omitted winners A have lower counts. A winner outside A cannot be displaced. For a winner in A, a change requires a vulnerable event as defined above. At lookup, scan the links for each w in A, evaluating the strongest counterfactual loser by scanning the original ordered losers, cooling those in A. The first outsider retains its key, which dominates all later original and cooled keys. Cache the maximum in the shared event for this lookup only. Take the earliest event where that maximum beats a cooled winner in A. This tests the exact condition, including fixed tie breakers. A current best time permits pruning later links.

Given sorted top-2k triples with constant-time keys, RawRows needs O(k) worst-case append and O(Tk) history plus O(N+H) dense directory space. Each query costs O(k+V+S), where V counts visited linked records and S counts loser comparisons. Across a single query each event's loser list is evaluated at most once. The worst case is O(Tk), and the repeated-rival trace makes scans grow with T at fixed k. The baseline is a control for whether checkpoint protection earns its cost. No new bound is claimed for Budget.

## Reproduce

Run using Python 3.10+ with assertions enabled. All files are local and use the standard library.

    python3 verify.py
    python3 stress_split.py
    python3 compare.py
    python3 retained.py

The two controls each passed all 512,604 full-replay comparisons and 71,648 direct reranking checks, plus the simultaneous-flip spike cases. The stress split also reruns all three original Budget settings. See checks.txt and split.txt.

The sparse synthetic trace draws 2k unique documents uniformly per event from 5,000. It sets the original keys via fixed relevance offsets against the original counts, with one potentially vulnerable winner. This is a diagnostic workload, not a sample from BEIR. The repeated trace starts with T/2 seed reads containing w and x. Each later read has a strong filler and w as winners, with x as a conditional rival. Omitting a seed cools both w and x, so all later probes pass. Omitting a probe cools w without x, so the next probe flips. This gives an analytical oracle for every omission.

The benchmark reuses identical rows and 128 distinct omission IDs per trace. Each round randomizes implementation order. It reports medians over 21 timed rounds after one warmup, with cyclic GC disabled during timing. A lookup number is the median of within-round mean query times. It is not p95. Both wall and process CPU times are recorded. Times fluctuate, as illustrated by the two identical paths on the zero-checkpoint workload. The retained data measurement and incremental peak answer different questions.

| Synthetic workload | Budget checkpoints | Budget lookup µs | Checkpoints disabled µs | RawRows µs |
|---|---:|---:|---:|---:|
| Sparse, T=1,000, k=4 | 0 | 1.27 | 1.19 | 0.97 |
| Sparse, T=1,000, k=16 | 0 | 4.72 | 4.91 | 6.45 |
| Repeated, T=128, k=2 | 16 | 2.41 | 18.05 | 9.55 |
| Repeated, T=4,096, k=2 | 512 | 2.45 | 418.82 | 257.36 |

For the last row the budgeted build took 9.5053 ms versus 6.5067 ms with checkpoints disabled. Dividing the extra build cost by the lookup saving gives about 7.20 queries, so the point estimate crosses at eight queries. Against RawRows the estimate is 26.10 queries, crossing at 27. These are illustrative calculations for the sampled query mix and immutable index, not stable deployment thresholds. A stream of committed deletions may require rebuilds.

## Memory accounting

measurements.txt reports peak tracemalloc allocations during build with the rows already resident. retained.txt reports approximate Python object footprint by visiting the index's data graph once per object identity, including shared row objects still referenced. It excludes allocator fragmentation, executable code and class metadata. At k=16 on the sparse trace, incremental peak favored RawRows (859 vs 2,107 KiB), but the reachable footprint favored Budget (2,363 vs 4,064 KiB). RawRows keeps the original loser score triples. If releasing the shortlist cache after build, those referenced triples stay alive. Report both metrics with their boundary. Avoid counting a shared cache twice.

## Integration with the actual repository

Run compare.measure on the exact precomputed Python rows used in Phase 6. Supply a distinct workload name, the rows, N and k. Keep the two controls alongside Forward and both Budget endpoints. For every real row report the count of distinct checkpoint records ever created, lookup fraction, conditional label tests, terminal records, links traversed, and lookup latency separated from build. For the checkpoint count read the last field of the link record and deduplicate shared links by identity. Raw labels alone omit forced terminals and the unavoidable winner scan.

Keep the real shortlist pool and tie keys identical across methods. Check zero-checkpoint rows for equality of the Budget and disabled control paths. Run paired seeds, use the same query IDs and preserve timing distributions. Include increasing T with realistic repeated queries. Report online versus offline memory separately and compare total build plus Q lookups for a fixed history. Keep committed deletion repair and suffix replay in a separate experiment.
