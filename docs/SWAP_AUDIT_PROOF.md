# A single swap can change every retained winner set after deletion

Independent proposed results for the cumulative-frequency model. All claims concern unordered winner sets. They require fixed per-event candidate pools and base scores, fixed deterministic tie orders, nondecreasing coordinate-local count bonuses, and unit increments for selected documents. A counterfactual deletion removes one read and leaves the remaining inputs fixed. The L1 result concerns full count vectors. It makes no monotonicity claim about local-repair error, answers, or time-decayed memory.

## 1. One adjacent swap, constant margin

Take three documents x,y,z as the first three coordinate unit vectors in four dimensions. Let v=0.05 ln 2. Set the first three coordinates of unit queries A and B to (0,v,0.4) and (v,0,0.4). Complete each vector with a positive fourth coordinate to give unit norm. These dot products are exact cosine scores. All reads use all documents, k=2, zero initial counts, and bonus f(c)=0.1 ln(1+c).

Write X={x,z} and Y={y,z}. The first read chooses X if it is B and Y if it is A. After X wins once, both x and z have an advantage of 2v in the count bonus. Even A now selects X with cutoff margin v. Each successive win increases that advantage. The symmetric statement holds after Y wins once. Hence the first query determines every winner set for every finite continuation of A and B. The minimum cutoff gap on these runs is at least v, independently of T. Changing each static score independently by at most epsilon<v/2 leaves all these inequalities strict. This covers epsilon=0.017. The perturbed vectors can still be completed to unit norm.

For any T>=3 and any fixed length-(T-3) suffix S over A,B, consider

    Left  = B A B S
    Right = B B A S

Only positions 1 and 2 differ, using zero-based indexing. The multiset, first event, entire original winner-set sequence, and entire original count trajectory agree. Both end at (T,0,T). Omit index 0. The left history now starts with A and returns Y throughout. The right starts with B and returns X throughout. The post-deletion states are (0,T-1,T-1) and (T-1,0,T-1). Their L1 distance is 2(T-1). Every retained read changes its winner set relative to the original in the left history, while none changes in the right.

An oracle that sets all coordinates touched at the omitted read to their exact counterfactual values leaves the left history at (0,0,T-1), wrong by T-1 on the untouched document y. A subsequent B selects X there and Y under exact repair. On the right, local repair is exact. The construction is robust to the stated static-score perturbations even for this probe. There are no long conditional sequences in the original trace. Only the A at index 1 on the left can trigger a change, and its challenger y has zero count, so the trigger is unconditional. The Budget index creates no checkpoints. This separates the length of the cascade from the cost of locating its start.

This example replaces a shrinking-gap construction for demonstrating order sensitivity. The earlier three-query family remains useful for controlled checkpoint activation, multiple deletion positions and the linear-bit storage bound. The two-query example uses a distinguished first deletion. Its maximal cascade is an existence result, and its prevalence under a uniform deletion is only 1/T on the left. It is not evidence about average traffic.

## 2. A noncontraction theorem for count updates

Write F_q(c)=c+1_{W_q(c)}. For every pair of nonnegative integer count vectors c,d and the same fixed event q,

    ||F_q(c)-F_q(d)||_1 >= ||c-d||_1.

Proof. Match the equally many winners unique to the two sets arbitrarily in pairs i,j, with i winning only under c and j winning only under d. If c_i<=d_i and c_j>=d_j, moving from c to d cannot lower i's key or raise j's key. Their strict relative order including ties could not reverse. Hence c_i>d_i or c_j<d_j. In the update, the difference on i increases by one and the difference on j decreases by one. At least one absolute difference therefore increases by one. The other falls by at most one. Other coordinates have unchanged differences. Summing over disjoint pairs proves the result, including flat bonuses and ties.

Every common suffix preserves any strictly positive L1 gap. Equality at the end of a common suffix is equivalent to equality at its beginning. This does not imply that every later winner set must differ. The proof does not extend directly to overwrite-reset, state-dependent candidate generation, or feedback that changes later queries.

## 3. Exact local test on an existing trace

Let X and Y be the independent winner sets of adjacent events a,b at the same entering count vector c. Let Y' be the winners of b after a, and X' the winners of a after b. The two orders end at the same state exactly when Y'=Y and X'=X.

Proof. Only members of X had a score increase before b, so Y' minus Y is contained in X minus Y. Similarly X' minus X is contained in Y minus X. Endpoint equality would require the signed changes 1_Y'-1_Y and 1_X'-1_X to be equal. Their positive supports are disjoint, so both must have empty positive support. The respective cardinalities are fixed. The converse is immediate.

For a deletion d<t, calculate the L1 difference between the two orders of events t,t+1 immediately after the pair in the original prefix and in the prefix omitting d. A clean gap of zero and a deleted gap greater than zero are necessary and sufficient for identical original final states and different deleted final states. The common suffix theorem proves both directions. Winner sets agree in the original by event identity, which is weaker than agreement at every position in Section 1.

The scanner makes at most four retrieval selections per tested boundary and shares the chronological prefix across all boundaries for a given deletion. With D sampled omissions, at most O((D+1)T) selections are needed, with no separate suffix replay for each swap. Reporting all witnesses takes output space. The demonstration CLI replays one selected example from scratch and verifies the lower bound on its final gap.

## 4. Pair criterion with unchanged relevance scores

For full common candidate pools and zero initial counts, let X be B's static top-k set and Y be A's, with X different from Y. Let h=weight*ln 2 for the log1p bonus. The following strict margin suffices for A to choose X after one B.

    min_{i in X} s_A(i) + h > max_{j outside X} s_A(j)

An equality may qualify under the exact tie order and is deliberately excluded from the strict count. If candidate pools differ, every member of X must be eligible for A and both pools need at least k documents. The reverse criterion swaps A and B. When both hold, whichever set wins first remains the winner for either query, proving the two-query result with arbitrary overlap. If p=|Y minus X|, the L1 gap becomes 2p(T-1) and the local-repair error p(T-1).

Even a one-way hit suffices for a linear difference. Use the same two histories with S consisting only of A. Clean runs always select X and so does the right run after omission. On the left after omission, A selects Y, then B selects some Z. Every member of Y now has count at least one, and each outsider has count at most one. Under the common nondecreasing count bonus A must select Y again, and continues to do so. The exact error outside X after oracle repair is (T-2)|Y minus X|+|Z minus X|. The L1 gap between the two deleted states is twice that quantity, since no coordinate can exceed T-1 and each read selects k items. The held-out B probe need not flip in the one-way case.

A query-pair search selects especially susceptible pairs and generates a controlled order. It does not measure the prevalence of naturally occurring schedules. The adjacent-swap audit addresses a separate question and must report its own denominator.
