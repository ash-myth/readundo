# A reverse scan for exact single-read deletion in frequency-ranked retrieval

Research addendum, 24 December 2026. Independent prototype. No claim of publication priority.

## Question

The unresolved posting lists in forward FreqUndo can require quadratically many visits. Is that inherent to finding the first changed retrieval for every possible single omission in a completed history? The following construction gives a negative answer for fixed k and compact document IDs.

## Setting and claim

There are T events, k >= 1, and document IDs in [0,N). Each event has fixed candidates without duplicates and a fixed total tie order. The key of an item is a fixed query-dependent relevance plus a nondecreasing function of its access count, followed by the tie field. Each returned item gains one count, independent of position. Retained queries, times, candidate sets and relevance scores do not change after omission.

For each event t, supply the original ranked top min(2k, number of candidates) with each item's original key K and its key D after a one-count decrement, holding ties fixed. At count zero use D=K. Such an item cannot have been selected earlier. There is no need for concavity or strict monotonicity. Equality and comparisons must match the original ranker, including rounding.

**Claim.** Given these rows, the algorithm returns, for every original event d, the earliest retained t>d whose unordered winners change on omission of d. It returns T if none changes. With dense integer IDs and constant-time key comparisons the worst-case build cost is O(N+Tk²) and auxiliary space including output is O(Nk+T). A reverse pass needs the trace or a way to regenerate it. If identifiers are already dense over just the observed shortlist items then N<=2Tk, so time is O(Tk²). These are offline index bounds. They exclude original retrieval, remapping arbitrary IDs, suffix replay and any index maintenance after a live deletion.

## Proof

Let A be the winners at the deleted read d. Until the first later winner-set change, each document in A has exactly one fewer count, and all others have identical counts. This follows by induction because each intervening update adds the same indicators. At most k keys drop, none rise. At least k of the original first 2k keep their keys when there are that many candidates. Hence no document below that prefix can enter the top k. For smaller pools inspect them in full.

For a later event t, consider an original winner w in A and a shortlisted nonwinner l. A winner outside A cannot be displaced by any nonwinner. For w in A its new key is D(w). There are three possibilities.

1. If K(l)<=D(w), this pair cannot change the set.
2. If D(l)>D(w), l beats w even when both counts drop. Record a special label outside the document universe at time t for w.
3. Otherwise D(l)<=D(w)<K(l). Record l itself as a label at time t for w. It beats w exactly when l is outside A.

The fixed tie field makes comparisons between distinct documents strict. Once case 2 appears for w, later pairs for that w at the same t are unnecessary. For any d the earliest time with a label outside A for any w in A is precisely the first change. Indeed, before that time the invariant applies and no challenger can win. At that time an original nonwinner beats an original winner, so the returned set must change. This reasoning makes no assumption about how rankings behave after divergence.

**Why k labels suffice.** For each w keep the earliest occurrence per distinct label in the strict future, ordered by time. No label equals w, since w is a winner and its challengers are nonwinners. A contains w and at most k-1 other documents. Thus at least one of the first k distinct labels lies outside A whenever that many exist. A later label cannot improve the earliest answer. The special label always lies outside A.

**Reverse induction.** Initially all lists are empty. At t, consult each winner's list before inserting t, taking the minimum valid future time. Then prepend the labels from t and retain the first k distinct labels, taking the earlier time on duplication. Trimming is stable under prepending. Any omitted label already had k distinct predecessors, and those distinct labels remain ahead of it after the prepend, possibly at earlier times. This proves the invariant for t-1. When the unconditional label is inserted, discarding other labels from that event cannot change the minimum valid time for any omission.

**Cost.** Each of at most k winners inspects at most k future entries and k nonwinners and merges at most 2k entries. The direct-address arrays use an event stamp for winner membership and a unique event/winner stamp for new labels. Old lists are already distinct. Each merge costs O(k) worst case. Only k labels per document survive. Initializing arrays and allocating the result adds O(N+T).

**Repair.** At the cut, subtract one on A from the original pre-cut counts. Replay from that event onward. At cut T simply apply the adjustment to the final counts. This reproduces the omitted-read final state under the stated assumptions. Equal winner sets need not imply identical ranked order or previously generated text. Multi-read omissions, changed future queries, and streaming maintenance are outside the claim.

## Verification and comparison

Run in this directory with Python 3.12 using the standard library, with assertions enabled.

    python verify.py
    python compare.py

The exhaustive test enumerates all 6^5 sequences of tie orders for three documents, all present, zero base relevance, k=2, linear bonus and zero initial counts. Each of the five positions is omitted. The second test covers 1,500 seeded histories of length 24 with variable candidate pools including empty pools, six bonus functions and k in {1,2,4,8,16}. For each omission both the cut and the reconstructed final counts are checked against full forward replay. There were 74,880 paired omissions, not independent histories.

The timing harness implements a separate forward posting-list baseline from the algorithm description. It is not the project's original implementation. Both algorithms use the same ranked rows, outside the timer. Five runs per method, medians in milliseconds, one machine, synthetic traces only. No real-corpus, user-latency or GPU claim follows from this comparison.

The block family starts with r events returning A,B only. Repeat r times a competition among C,A,B (C has base 1, A wins ties over B), then a forced B,C selection. The bonus is 0.1 log(1+count). A and B enter each competition tied. Omitting any initial AB decrement affects both equally, so all r initial candidates survive each round. The previous AC event, when present, is finalized on the next competition. This gives r²+r-1 distinct forward candidate checks. The constructed case uses three documents. The timings file also includes random pools of 64 candidates over 512 documents for comparison.

Before any manuscript claim, compare with the original implementation on the same saved ranked rows, confirm the first change and final state, and report trace storage, construction time and replay separately. Keep these exploratory checks separate from earlier counts.
