# FreqUndo-Lazy | Exact online first-change queries

Independent research prototype for ReadUndo. Python 3.10+, standard library. No repository changes required.

## Proposed theorem

For a fixed append-only trace with dense IDs in [0,N), precomputed top-2k rows and capacity H, the index supports both append and first(d) in deterministic worst-case O(k²) word operations per call. Initialization costs O(N+H). After T appends, storage is O(N+H+Tk²) words. A caller that retains the returned snapshot directly can dispense with the H-entry directory.

The lookup returns the earliest later event whose **unordered** top-k set would differ if just read d were omitted, or None if no such event has occurred yet. The answer is exact after every completed append. A rank permutation alone does not change the set. Only the first divergence is indexed. Restoring the full counterfactual state can still require replay from that point.

## Input and interface

Use LazyFreqUndo(n,k,capacity), then d=index.append(row) and index.first(d). The trace is sequential. Each event has a fixed candidate pool with unique IDs, fixed scores and a deterministic total tie order. Winners gain one count. Scores include a nondecreasing additive function of that document's count. An omission leaves all future inputs and timestamps fixed.

Supply the best min(2k,pool size) triples (id,K,D) in decreasing K order, computed before incrementing winners. K is the original ranking key. D evaluates the same key with that document's count lowered by one, clamped at zero. Include the same tie breaker in both keys. Use nonnegative dense IDs and k>=1. The code reserves -1 for a sentinel. The caller supplies a valid d and available capacity. Calls use shared scratch space and must be serialized.

## Why it works

### 1. Reduce an omission to labels

Let A be the winners of omitted event d. Until the first changed winner set, each member of A is exactly one count lower and every other count is unchanged. This holds by induction even if members of A win again. No score rises. Only a current winner w in A can lose its place to an original loser x.

The top 2k suffice. Any candidate below them has at least k of the first 2k untouched, and hence still ahead of it. In particular if some original winner is lowered, at least one of the k shortlisted losers is untouched when the shortlist is full.

For each winner w scan the shortlisted losers in descending K order. Stop at K(x)<=D(w). Otherwise, if D(x)>D(w), emit the sentinel alone. An unconditional defeat makes other labels at this timestamp irrelevant. In the remaining case emit x, since it beats the weakened w exactly when x is outside A. No label equals w. Thus the answer is the earliest event after d with some w in A emitting any label outside A. Scan only until the first such event, where the count invariant still holds before selection.

### 2. Capture the next k distinct labels without revisiting omissions

For each w keep k slots in order of most recent use, initially empty. Each slot owns an empty mutable cell. On a label hit use its slot. On a miss use the least recently used slot, preferring unused slots. Write (label,time) into its cell once, install a new empty cell and move the slot to the front. After processing the event, save references to the current k cells for each winner. Old snapshots share cells but never have their slot lists reordered or replaced in place.

**Suffix lemma.** Fix any snapshot for w. Until k distinct labels have occurred after that snapshot, the j distinct labels seen so far occupy the j most recently used slots, each with its original snapshot cell already filled. Initially j=0. Repetitions use only these j slots and cannot overwrite any captured cell. A new label already resident must be in an untouched slot. A miss selects an untouched slot because j<k. Either way, a new snapshot cell receives exactly that label's earliest time. This proves the invariant by induction. After k distinct labels, every captured cell is permanently filled. Equal-time labels may be processed in any order.

Since w belongs to A and no label equals w, at most k-1 distinct labels can belong to A. Thus the first k distinct labels suffice. If fewer occur, the snapshot retains all of them. Taking the minimum time among captured labels outside A, across all w in A, proves the theorem. Snapshots are taken after that winner's batch, so d cannot trigger itself.

### 3. Keep each operation bounded

A naive LRU list scan per label could cost O(k³) per append. Instead, each winner emits a distinct batch of at most k labels. Mark the batch by dense ID, partition the old slots into hits and untouched slots, process all hits first, then give each miss the oldest remaining untouched slot. Preserve the relative order of unused slots. The new order is equivalent to a sequential LRU pass with all hits first and a suitable order inside the two groups. Ties in time permit that order. The mark bits clear as each label is consumed.

This costs O(k) per winner including the loser scan, rebuilding a list and taking a snapshot. Each query marks A, reads at most k² cells and unmarks A. Neither operation scans past events, traverses a chain of updates, rebuilds a global hash table or clears an N-element array. Temporary lists grow only within one call, with O(k) aggregate work per winner. The bound assumes constant-time key comparisons, direct addressing and word storage. Python allocation, garbage collection and scheduling can affect wall time.

The space trade-off is real. With linear bonus, first seed k rival documents and then k winners in separate pools. At each later event give each winner original score 1 and each rival score 0.5 by precomputing relevance offsets from the original counts. All rivals and winners have positive counts. Every winner emits every rival, since 0.5>0 and -0.5<0. This implementation replaces k² cells per event and retains them via the snapshots. Hence its history can require Θ(Tk²) words even with only 2k documents. Many sparse events instead reuse entire slot lists.

## Scope and next benchmark

An eager array of independently materialized answers can require Θ(T) slot writes at one append. Shared cells avoid that requirement. Enumerating all affected d still incurs output cost. There is no universal lower-bound claim, no guarantee of better average latency and no claim of novelty relative to external literature. Original retrieval, ranking, ID remapping, committed deletions, multiple simultaneous omissions and replay are outside the theorem.

For an integration study, supply identical cached rows to forward, eager online and lazy indexes. Include real traces, bursts with many simultaneous flips and the dense space example. Separate append p50/p95/p99/max, first(d) latency, peak retained memory and total time at several query rates. Preallocate the directory outside timed calls and report initialization separately. Verify against replay before comparing speed. Keep online and offline task boundaries explicit.

## Reproduce

Run in this directory with assertions enabled.

    python3 verify.py
    python3 check_visits.py

- verify.py compares every omission at every prefix in 7,776 short tied histories and 900 seeded sparse histories with six bonus functions. A full-pool replay per omission supplies the first divergence. The expected answer for earlier prefixes is None. It also checks final lookups on two tightness families. The 393,770 comparisons reuse histories and are not independent statistical trials.
- The standalone slot test separately checks 290,909 suffixes of small arbitrary label-batch streams, including simultaneous hits and misses. The spike checks use an analytical oracle and inspect shared cell identities. One filled cell refers to one prior pending cell, not the total instructions for that append.
- check_visits.py separately reconstructs both eager tightness witnesses and checks 7,130 omissions against replay. These reuse the same tightness traces as the lazy checks. The eager bound applies to the cursor algorithm's membership tests only.
- results.txt and visits.txt contain captured outputs. This package uses synthetic traces only and does not load the repository implementation or its local results.
