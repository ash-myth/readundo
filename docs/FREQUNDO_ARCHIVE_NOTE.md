# Incremental compaction for FreqUndo-Lazy

This independent prototype uses the same interface as LazyFreqUndo. Instantiate ArchiveFreqUndo(n,k,capacity) for the two-level default, append sorted top-2k rows, then call first(d). The original slot implementation is included. See lazy_reference.md for its reduction, snapshot lemma, row format and assumptions. No repository files were modified.

## Proposed result

Let M be the sum of winner counts over T reads, so M<=Tk. Let U count distinct documents that have ever won. In the same dense-ID word model as Theorem 6, after directory initialization the default supports deterministic worst-case O(k²) append and O(k²) lookup. Live space is

    O(N+H+M+min(Mk,U k^(3/2))) words.

For the dense witness U=2k, the bound becomes O(N+H+Tk+k^(5/2)). For T at least k^(3/2) and H=O(T), this is O(Tk) on that witness. When many winners are unique, O(Tk²) history storage remains possible. This is a parameterized improvement. The method indexes only the first unordered winner-set change for a single hypothetical omission in the fixed trace. It excludes retrieval, suffix replay and committed deletions.

## Construction

Each winner w has a local clock advancing only when it wins. Use zero-based local occurrence indices i. A normal snapshot of w consists of k references to cells. Its answer for an omitted set A containing w is the earliest later label outside A, if any. Each event d stores its winner IDs and one mutable snapshot reference per winner. A separate scalar known[d] stores the minimum time among contributions already resolved.

Choose periods b ending at k. The default is ceil(sqrt(k)) and k, removing duplicates. For k=1 use only 1. For each period keep the latest snapshot immediately after a complete block of b local occurrences. Keep a ring of k pointers to historical entries for w. An entry holds its current reference and the ring points to that same entry. The ring never retains a private copy of an old snapshot.

Just before processing occurrence i, for each b<=i fold entry p=i-b, from original read d, against the snapshot taken just after local occurrence

    e=floor(i/b)*b-1.

This is the end of the block containing p. In particular p<=e<i. All b reads in a block are folded one at a time over the following block. The clock is local, so arbitrarily many intervening global events without w have no effect.

To fold, query the current snapshot for that one w using the original A_d. If it returns a time, update known[d] by taking the minimum and retire the entry's snapshot. If it returns no time, redirect the entry to the block-end snapshot. Skip a retired entry or a pointer already equal to the target. Next process the new labels with the unchanged lazy slot algorithm. Record the new snapshot and replace any boundary whose block just ended. first(d) takes the minimum over known[d] and all live contributions.

## Correctness

For each omitted read and each of its winners, consider the first later emitted label outside the fixed omitted winner set. Before a fold, a live pointer answers this question exactly at the current prefix and all future extensions, by the lazy suffix lemma and induction. If a time is present, later appends cannot improve that winner's earliest time. Keeping only a running minimum of such times is sufficient, even if another winner has an earlier hit. Retiring this pointer is safe.

If no time is present, every label for w strictly after p through the processed prefix lies inside A_d. The interval discarded by restarting at e is contained in that prefix. Starting just after e therefore gives exactly the same answer for every continuation. This argument still holds if periods do not divide one another and a later fold points to an earlier boundary than a previous fold. The target is always at or after p. A hit after e that is already visible at fold time is handled by the first case. Dropping a pointer never destroys a shared cell still referenced elsewhere. New reads take their snapshots after their own emissions. Induction proves exactness at each completed prefix.

## Bounds

Take integer radix a>=2 and use periods a,a²,... capped at k, stopping on arrival at k. Write L for their count, at least one. The default a=max(2,ceil(sqrt(k))) gives L<=2. Per-winner setup costs O(k), including a fixed ring. Each fold marks and unmarks at most k winner IDs and tests at most k cells. At most L folds occur per winner per append. Append uses O(Lk²) worst-case word operations. Lookup uses O(k²) regardless of L. Directory setup costs O(N+H+L) including period construction. A fixed radix of 2 yields O(k² log(k+1)) append and O(k²) lookup.

After m occurrences of one winner, an entry p has completed the folds with b<=m-1-p. Before the smallest period, at most a entries retain their own snapshots. Between consecutive periods b and b', the entries occupy a consecutive range of at most b' local positions. Their surviving pointers land on at most ceil(b'/b)+1<=a+1 block ends. Entries past the final period have at most floor(m/k) distinct completed boundaries. Include L held boundaries and a current slot list. Each snapshot uses O(k) words including its cells, with no links to earlier versions. The ring costs O(k). The total across winners is O(M+UkaL), plus the directories. Also no more than M original snapshots exist, giving the minimum in the stated bound. The default has aL=O(sqrt(k)). Only a constant number of extra snapshot lists per winner operation are transient for the default. The bounds count live records and word operations, excluding interpreter garbage collection and allocator scheduling.

## Reproduction and observations

Run from the extracted directory with Python 3.10+ and assertions enabled.

    python3 verify.py
    python3 stress.py
    python3 bench.py

- verify.py ran 512,604 comparisons against full-pool replay, including every prefix on the short tied, random and long histories, and final queries on both tightness families. The simultaneous-flip checks use a separate analytical oracle. Some histories intentionally reuse the original lazy suite.
- stress.py ran 214,944 additional prefix comparisons against direct one-step reranking before the first change. This independently exercises late conditional labels, periods that do not divide k, and radices 2, k and the default. It uses the pre-divergence count invariant. These are separate from full replays.
- bench.py generates fixed synthetic rows under linear count bonus. The first read seeds all rivals. Each group of winners wins repeatedly before being replaced by fresh IDs. Original winner scores equal 1, rival scores equal 0.5, and a zero-count document's decreased key is clamped. For an omitted group read the answer is the next event if it shares that group, otherwise None. Both implementations are checked against that oracle. Each build includes initialization. Inputs are allocated before tracing. Peak and retained memory are CPython tracemalloc KiB, excluding inputs. Timings are medians of seven runs after one warm-up, with cyclic GC disabled during timing and tracing off. Timings are illustrative and depend on the host. See bench.txt for all measurements.

| k=16, T=400 | Lazy peak KiB | Archive peak KiB | Lazy build ms | Archive build ms |
|---|---:|---:|---:|---:|
| One group of 399 reads | 19,153.05 | 1,985.30 | 59.768 | 85.100 |
| Fresh group every 8 reads | 18,478.74 | 12,162.89 | 48.385 | 64.549 |
| Fresh group every 2 reads | 16,414.28 | 17,900.15 | 43.155 | 46.821 |

For the first row, querying all 400 omissions took 22.901 ms for Lazy and 3.370 ms for Archive. Many local answers are already resolved on that trace. These measurements do not establish faster real-corpus performance. The high-churn case exposes the ring and entry overhead. The next useful integration benchmark should report U, M, the histogram of winner reuse, retained memory, build and query latency separately, and the fraction of retired pointers on identical real rows.
