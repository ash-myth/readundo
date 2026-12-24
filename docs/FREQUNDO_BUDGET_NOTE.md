# FreqUndo with a bounded scan between checkpoints

Independent proposal for an append-only stream of frequency-based retrievals. This package gives a time and space trade-off. The simultaneous unconditional linear-space and quadratic-time question remains open.

## Interface and assumptions

Use Python 3.10+ with assertions enabled. The implementation accepts the same inputs as the included LazyFreqUndo reference. Choose BudgetFreqUndo(n,k,capacity,budget) for an integer budget B in [k,k²]. Omitting the budget selects k². QuadraticTimeFreqUndo(n,k,capacity) selects k. Each append(row) returns its event index. Calling first(d) returns the earliest later event whose unordered winner set changes if just d were omitted, or None if none has occurred through the current prefix.

The trace has fixed pools, relevance scores and tie breakers, a monotone cumulative bonus, unit winner increments, distinct dense IDs in [0,N), and sequential calls. Each precomputed ranked top-2k row contains (id,original_key,decremented_key) triples. Clamp the decremented count to zero. See lazy_reference.md for the slot lemma and exact input contract. The prototype does not cover changed future inputs, committed deletions, multiple omissions, ordered context changes or suffix replay.

## Proposed theorem

Let T<=H be the number of events, k>=1 and M<=Tk the number of winner occurrences. Let P be the sum of the scan charges defined below. For any integer k<=B<=k² the index uses

- O(N+H) initialization for dense arrays and the fixed-capacity history directory.
- Deterministic O(k²) worst-case append and O(kB) worst-case first(d).
- O(N+H+Tk+kP/B) live words, including the directory. P<=kM<=Tk².

At B=k² the history term is O(Tk) for every trace with O(k³) worst-case lookup. At B=k operations cost O(k²) each and history uses O(Tk+P), linear when P=O(Tk). A separate linear-space case occurs when each winner appears at most twice. Each such winner has at most one charge of at most k-1, so it never opens a checkpoint and the actual history is O(Tk) in this case even if P is large. More precisely, the space term can use k times the sum over w of floor(P_w/B), where P_w is the per-winner charge total.

## Why prefix sharing works

For an omission d put A=W_d. Up to the first change the counts of exactly A are lowered by one. For a current winner w in A, scan the at most k original shortlisted losers x in decreasing key order. Stop when K(x)<=D(w). A loser with D(x)>D(w) forces a change. Otherwise each scanned loser triggers precisely when x is outside A. Thus all conditional batches for all winners in one event are prefixes of the same loser ID tuple. Retain a single such tuple per event and a constant-size prefix descriptor per emitting winner. A batch of k distinct conditional labels also forces a change because w belongs to A and none of those k labels equals w. Collapse either forced case to one terminal record. The first appearance of w can skip processing because no prior omission contains it.

## Data structure and invariants

Each winner owns a mutable tail link. An event stores its winners and references to their tails after processing its own emissions. Zero-label events reuse the tail. The next nonempty batch writes one record through the tail and creates a new empty tail. Queries from multiple earlier reads can see that single write. A terminal record ends the chain. Existing checkpoints receive the sentinel through the lazy slot mechanism before their active cache is dropped. Any snapshot with k earlier distinct labels is already decided. Every other snapshot captures the sentinel, which forces an answer. Future reads start a fresh chain.

For a conditional batch L of size s<k and the previous conditional batch R for that same winner since the last forced change, trim the longest prefix and suffix of L contained in R. Store the resulting half-open interval [a,b), which includes every label of L outside R. If there is no R, take the full interval. This takes O(k) work using a single reusable dense marking array. Charge the record max(1,b-a) units. Traversal checks the first batch in full, even when its stored interval is empty. For later batches, reaching this point proves every label of the preceding batch lies in A. Only the stored interval can contain a new outside label. This induction holds even across intervening events that emit no labels for w. Trimming does not change the full batch fed to existing lazy slots.

Once the local accumulated charge reaches B, save a LazyFreqUndo slot snapshot immediately after that batch, stop the raw chain there and reset the charge. On the first such boundary after a reset the slot cache starts empty. On later boundaries it has already observed the full current batch. The existing checkpoint slots are updated on every subsequent nonempty batch, even without a new checkpoint. Unreferenced versions can be reclaimed. The snapshot answers the entire strict future via the first k distinct labels lemma. An omission starting after the boundary uses the new tail instead. The previous batch may still be used for trimming after a checkpoint because the first inspected batch always gets a full scan.

A lookup marks A, walks from each captured tail up to the first hit, terminal record, empty link or checkpoint, and takes the minimum time. The component for w returns the earliest outside label by the preceding invariants. Ignoring records no earlier than a known answer is safe. This proves exactness for every prefix.

## Cost and limits

Per winner, label extraction, interval trimming, slot updates and checkpoint capture each use at most O(k) word operations. No append enumerates prior reads. All raw traversals for one winner stay within a single segment. Before the crossing batch the charge is less than B. The crossing batch, the first full scan, a possible terminal record and a single checkpoint cost O(k) extra. Therefore each winner contributes O(B+k) worst-case work. Directory access, word comparisons and marking one ID are assumed constant-time. These are algorithmic bounds, excluding interpreter scheduling and garbage collection.

The raw structure uses O(Tk) words for shared tuples, winners, links and records. Each checkpoint takes O(k) words. Each active slot cache also costs O(k) and exists only after a checkpoint. No cell points back to an earlier version. Each checkpoint consumes at least B disjoint charge units, so there are at most sum_w floor(P_w/B) checkpoints. Counting actual checkpoints is stronger when terminal records discard unused credit. In particular, when all winners appear at most twice the checkpoint count is zero for both endpoints. Low average M/U by itself does not guarantee this property.

### Matching query cost for this traversal

For odd k>=3, start with a seed event returning A of size k. For each w in A separately, make w win with k-1 strong fillers. Supply alternating disjoint halves of A excluding w as conditional losers, each of size h=(k-1)/2. Use linear bonus with relevance offsets precomputed from original counts. Fillers have original score 3, w has 1 and rivals have 0.5. All focal and rival counts are positive. Thus D(w)=0 and D(x)=-0.5. Fillers cannot be displaced. Repeat ceil(B/h) times for each w.

All labels belong to the seed, so first(0) is still None. Adjacent batches for w are disjoint and no trimming is possible. The implementation checks exactly k*h*ceil(B/h) raw memberships before the checkpoints, giving a matching Omega(kB) cost. The test then introduces a fresh forcing rival to verify that the earlier checkpoint receives the change. This construction only lower-bounds this particular traversal. It does not rule out another representation.

For a space stress trace, repeatedly present the same k winners and alternate between two disjoint groups of about k/2 conditional rivals seeded earlier. Each winner crosses B=k every two events for even k. Repeated saves retain fresh k-slot versions, giving Theta(Tk²) history on this implementation at that endpoint.

## Reproduction

Run in the extracted directory.

    python3 verify.py
    python3 stress.py
    python3 bench.py

- verify.py runs both endpoints on the same 512,604 full-pool replay comparisons. Spike outputs appear twice in order B=k² then B=k. These are reused histories, not independent samples.
- stress.py checks a further 214,944 prefix queries by direct reranking under the pre-divergence invariant across B=k², 2k and k. It also measures the raw membership count of the matching construction. The counts exclude slot inspections.
- bench.py compares the included Lazy and Archive code with both budget settings using identical synthetic rows. Rival IDs are seeded once. Winner groups last for the specified run length. Width 0 in the output denotes alternating disjoint half-width prefixes from two different loser orders. The first read of a new winner group has zero counts. Omitting a group read changes the next event in that group if one exists. A deterministic oracle checks all answers. Warm-up is followed by five timed repeats per implementation in randomized order. Reported times are separate medians with cyclic GC disabled while timing. Peak CPython tracemalloc KiB includes initialization and excludes prebuilt inputs. Treat timings as local measurements.

| T=400, k=16, peak KiB | Lazy | Archive | B=k | B=k² |
|---|---:|---:|---:|---:|
| Two appearances per group, 16 rivals | 16,414.28 | 17,900.15 | 1,493.58 | 1,493.58 |
| Two appearances per group, 15 rivals | 16,041.15 | 17,527.02 | 1,490.45 | 1,490.45 |
| Repeated group, 16 rivals | 19,153.05 | 1,985.30 | 1,495.87 | 1,495.87 |
| Repeated group, 15 rivals | 18,406.83 | 1,930.91 | 2,653.55 | 1,573.55 |
| Repeated group, alternating 8 rivals | 13,182.93 | 1,940.17 | 10,785.97 | 2,068.32 |

The full-width dense witness is especially favorable because all k rivals imply an unconditional hit. The alternating case reverses the memory ranking against Archive. These tests do not establish performance on real corpora. The forward implementation, real rows and the latest local repository commit were unavailable in this independent workspace.

## Integration test worth running

Compare both endpoints with forward, Lazy and Archive on the existing fixed rows. Record the distribution of per-winner emission counts, P, actual checkpoint count, terminal count by reason, and raw labels examined per query. Report peak memory, initialization, append, flip-event and query latency separately. Include the alternating adversary. Verify all answers before timing. Preserve existing phase totals.
