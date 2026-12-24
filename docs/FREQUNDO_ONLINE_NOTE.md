# Online first-change indexing with per-rival cursors

Exploratory research note, 24 December 2026. This is a standalone prototype for comparison with the forward and reverse implementations. No claim of publication priority or measured production speedup.

## Interface

Run python verify.py with assertions enabled. Only the Python standard library is needed. Construct OnlineFreqUndo(k) and append one original ranked row at a time. The row contains the top min(2k, pool size) distinct (id, K, D) triples. Use nonnegative integer IDs, a fixed total tie position included in K and D, and k>=1. K is the original key. D is the same key with count lowered by one, or K when count is zero. After each append, first[d] gives the earliest later event whose unordered selected set changes if d alone had been omitted. None means no change so far. This remains revisable on subsequent appends.

The assumptions match the offline frequency problem. Each selected item receives one count. Score is static relevance plus a nondecreasing function of count, with fixed queries, candidate sets and tie rules under omission. This prototype indexes single omissions on an append-only history. Committing a deletion, changing future queries or allowing different candidate generation needs separate handling.

## Derivation

For a hypothetical omission d with original winner set A, until the first changed set, only members of A lose one count. At most k scores decrease and none rise. Therefore the original top 2k suffice to detect the first change, since at least k retain their full scores if there are at least 2k candidates. With fewer candidates use the whole pool.

For a winner w and shortlisted loser l, a changed set is possible only for d with w in A. Use the same labels as Reverse. If K(l)<=D(w), stop scanning sorted losers. If D(l)>D(w), emit a sentinel outside the ID domain and stop. Otherwise emit l. The sentinel is a challenger that wins even if cooled. A normal label beats w exactly when absent from A. Processing an emitted pair (w,label) therefore finalizes exactly the active omissions involving w that lack this label. The first trigger is exact by induction up to the first changed set. Reordering inside an unchanged set does not change counts.

Maintain an ordered list of active omissions for each w, with newest first when scanning. For every emitted label keep the most recent event p where it was processed for w. On repetition, examine only active d>=p. Every older surviving d has already been tested against that label and necessarily contains it. This fact is permanent despite changing scores because the conditional label always represents the same membership test. When p itself was processed, its new deletion candidate had not yet been inserted. The comparison must include d=p. An early draft using d>p failed randomized testing and was corrected.

Only the k most recently used distinct labels per w need cursors. If a label is evicted after its occurrence p, at least k other distinct labels were processed since then. An omission containing w can survive at most k-1 distinct labels for that winner, since its set includes w and no label is w. Hence no older omission that previously survived this label can still be active when it reappears. Forgetting the cursor never causes a repeated successful test of the same triple (d,w,label). If an earlier sentinel occurred, all applicable omissions were already removed.

## Complexity claim for review

For any deletion d, each w in its set can pass at most |A|-1 distinct membership tests. One failing test finalizes d across all lists. Hence the total number of inspected memberships per d is at most |A|(|A|-1)+1 for nonempty A, at most k². An empty A triggers no visits. At each event there are at most k² winner-loser pairs and at most one extra scan boundary check per emitted label. List insertion and finalization cost O(Tk) total. The resulting auxiliary indexing time over T appends is O(Tk²) expected amortized with expected constant-time hash operations and ordered lists supporting constant-time deletion by handle and traversal per live node. One append can still have a large spike. No worst-case constant per-append claim is made. The visit bound is deterministic. Input ranking, shortlists, state reconstruction, and subsequent replay are outside the index bound.

For U distinct winners, live storage is O(Tk+Uk), including output and at most k cursors per winner. With many distinct winners U may reach Tk. The two implementation assumptions to audit are iteration over live nodes rather than tombstones and constant-time removal from all active lists. The Python prototype uses OrderedDict and sets.

## Evidence and next comparison

verify.py checks the first changed set and repaired final counts against full replay. It covers 38,880 omissions over every ordering sequence of five 3-document events with equal base relevance and k=2, plus 21,600 omissions across 900 seeded histories with six bonuses, five k values and variable pools. These overlap earlier synthetic test designs. Keep the 60,480 paired observations separate from the project's Phase 2 totals.

The block family consists of r forced AB reads then r pairs of a C,A,B competition and a forced BC read. At competitions C has base 1, A and B tie on counts and A wins the tie. The bonus is 0.1 log(1+c). The forward posting baseline's theoretical candidate count is r²+r-1. The cursor algorithm inspects r original AB memberships once, then only the previous AC membership at each remaining competition. This yields 2r-1. The harness verifies the online count and closed-form first-change vector, and prints the original forward formula. It does not run the repository implementation. One metric counts per-label membership tests, the other counts baseline candidate checks. Neither is wall time.

Compare on the repository's ranked rows against the actual forward builder and offline Reverse. Report identical first indices at every prefix, separate wall and peak memory costs including row construction, and the append latency distribution. Use paired randomized timings. No repository files were edited.
