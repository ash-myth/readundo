# Bounded frequency bonuses and exact read deletion

These are proposed results for independent review. All experiments in this folder are synthetic. The subsequences, queries, candidate pools and total tie order are fixed externally. Every top-k winner gains one raw count per event. The bonus f is nondecreasing and f(c)=f(h) for c>=h. Initial counts are zero. In the examples f(c)=min(w log(1+c),C), where log is natural. Define h as the first integer reaching C for w,C>0. Calculate it using the actual scoring code near floating-point boundaries. Keep raw counts even when scores saturate.

## 1. A bounded bonus can preserve high utility and maximal cascade length

Let C=.04, w=.10 or .02, v=f(1)/2. Use unit basis documents x,y,z and 100 fresh documents g_i. Query vectors have one extra component to complete their squared norm to one. The two history queries have scores A=(0,v,.4), B=(v,0,.4) on x,y,z and zero elsewhere. For k=2 compare BAB S and BBA S, with the same arbitrary continuation S over A and B. As in Theorem 11 the initial winner pair remains the winner pair forever, since f(s)>=2v for s>=1. Fresh documents never enter. Both clean histories have identical winner sets at every position. Removing position zero gives y,z throughout on the left and x,z throughout on the right. The count gap is 2(T-1) and every remaining left read changes relative to its clean counterpart. For both weights and T>=8, the two selected documents in each deleted history have saturated.

Probe the two frozen states independently. For each probe i use the sole relevant document g_i. All unlisted scores are zero.

| Probe count | x | y | z | g_i |
|---:|---:|---:|---:|---:|
| 96 | .105 | .10 | 0 | .40 |
| 2 | .10 | 0 | .40 | .12 |
| 2 | 0 | .10 | .40 | .12 |

All 100 dense rankings hit. On the first 96 probes both histories retain the correct top result and switch the second document. On each of the last four probes, exactly one history promotes a .10 competitor past .12. Thus both histories hit 98 times, all 100 top-2 sets differ by one member and four binary hit outcomes differ. In the left history alone, overwriting the touched coordinates x,z with their exact values leaves counts (0,0,T-1). That local repair differs from exact replay on 98 sets and two hits. Its Hit@2 is higher. Exact deletion is fidelity to a counterfactual, independent of whether that counterfactual happens to retrieve better evidence.

The 96/4 mixture was deliberately chosen. It demonstrates possibility, gives no estimate of frequency, and says nothing about answer correctness. The fraction can be varied by repeating each type with fresh IDs. The control at w=.10 removes the cap while keeping the scores fixed. At T=100,000 both boosted documents then outrank every fresh gold document. See swap.txt.

## 2. A quality certificate on a fixed probe set

Suppose the additive bonus on each candidate lies in [0,C]. Define L(q) by boosting only non-gold candidates by C and computing binary Hit@k. Define U(q) by boosting only gold candidates by C. Use the same deterministic tie rule.

For every state, L(q)<=Hit(q)<=U(q). Increasing any gold score or decreasing any non-gold score cannot turn a hit into a miss. The extrema are exact over independent perturbations in the box. A history may be unable to reach either extreme. Averages give a deterministic quality interval and mean(U-L) bounds the fraction of probes whose hit status can differ between any two states. A dense kth versus (k+1)st score gap strictly above C also certifies the winner set, since relative advantage changes by at most C from dense. Order within the set may still change.

In the example the floor is 96/100 and the ceiling is 100/100. The four possible flips all occur. The real-data test should publish both these bounds and measured quality. For every fresh probe use its own frozen state copy. A truncated list is valid only if it is the actual candidate pool or excluded candidates are certified irrelevant to every comparison. See quality.py. The evaluator assumes finite eligible scores, minus infinity for excluded documents, and ascending integer IDs on ties.

## 3. Saturation bounds how many omissions can matter

Write W_t for the original winners and c_t for pre-event counts. Define D_t={i in W_t with c_t(i)<h}. Let M=sum_t |D_t|=sum_i min(c_final(i),h)<=min(Tk,Nh).

If D_d is empty, omitting d leaves all subsequent rankings identical. In fact at the first subsequent event, counts differ only by one on W_d, with both versions already at or above h. Equal scores imply equal winners. Induct on every subsequent event. The raw final counts still require subtracting one on W_d.

Consequently the number of d with any later winner-set change is at most the number of nonempty D_d, hence at most M. A uniformly random omission from this fixed history has probability at most min(1,M/T) of affecting later winner sets. The bound need not be informative when the catalog is large. Nonuniform deletion requires weighting the candidate positions by the actual sampling law. At w=.10, C=.04 one has h=1. Only events introducing a previously unselected winner can matter. At w=.02 the same cap gives h=7.

The order Nh is attainable when N is large relative to k. Use k-1 always-winning anchors, one shared rival, and N-k targets. Give each target h forced wins, then a contest against the rival whose score lies strictly between the target scores at h-1 and h. With the rival still at count zero in the clean run, deleting any of those h forced wins changes the contest. This gives h(N-k) sensitive positions. The finite test uses linear scores capped at h and explicitly fixed pools.

## 4. An online first-change index with bounded postings

For each document w store only the posting times d at which w belonged to D_d. Share a single representation of D_d across its postings. At event t scan an original winner w's postings only if 1<=c_t(w)<=h and decrementing w puts it below the best original loser. For each unresolved d encountered, rerank with only members of D_d decremented. Record the first t that changes the winner set. Append the new postings after scanning. A missing key means no change so far.

Proof. Before the first change the counts differ by exactly the omitted unit increments. For winners omitted after they were already saturated the corresponding score change is zero forever along this prefix. Any displaced original winner w must have lost score, so w belongs to D_d, and its pre-count at t is between 1 and h inclusive. Its reduced score must fall below at least one original loser even before that loser takes any decrement. Thus its posting list is scanned. The exact rerank prevents false positives. At most k coordinates can decrease and only an original winner's loss can change the set, so the original top 2k suffice. A candidate below them cannot pass enough unchanged better candidates. This argument includes ties under the fixed total order.

At successive wins of w with pre-count j=1,...,h there are exactly j prior postings. Later wins cannot trigger a scan. Total posting visits are bounded by N h(h+1)/2, even counting duplicate checks and already resolved entries. At a single event at most kh visits occur. With precomputed top-2k rows, each visit costs O(k) expected time with hash membership. Total expected work is O(Tk+Nkh²), or O(k+k²h) expected per append as an upper bound. Storage is O(N+M) words including dense directories, counts, shared sets and first-change entries. Hash lookup takes expected O(1). The reference uses a full sort to construct each row, outside those index costs. A static sorted list can replace the result map for deterministic logarithmic lookup.

These bounds cover the first changed set only. They exclude query logs, the original winner sets needed for count subtraction, subsequent replay and index repair after a live deletion. They apply to single omissions on append-only histories. They do not cover decay, eviction, changing the cap after logging, or adaptive prompts. A large raw count gap can also become invisible when both score vectors saturate identically. For a strictly increasing bonus before a permanent plateau, equal clipped counts imply equal rankings for every common future suffix by induction.

## 5. Matching history storage for fixed saturation threshold

Consider deterministic exact first-change queries after preprocessing with no external history access. For m>=2, L>=m, h>=1, use N=2m+2 documents, T=m+hL events and k=2. Use h strictly increasing steps up to C=.04 followed by a plateau. The test uses f(j)=.04 log(1+min(j,h))/log(1+h). Let the documents be x_i,y_i for i=1,...,m, a common anchor z and a dummy u. All queries have score .4 on z. Other unlisted scores are zero. Every query is a unit cosine query by adding one unused coordinate. The documents are basis vectors.

1. Start with m seeds, one per i, scoring x_i at .10 and y_i at .08.
2. In each of h rounds j=1,...,h, assign m labeled queries to distinct positions in a block of L events. Query i scores x_i at .10 and y_i at .10+(f(j-1)+f(j))/2. Fill spare positions with a query scoring .20 on u.

A clean query for i always picks z and x_i. Before its round j, x_i has count j, y_i has zero. Off-pair documents score at most .04 except the anchor. The clean endpoint and query multiset are independent of all assignments. Omit the seed for i. Until the first round query for i, all other events are unaffected because they select another pair or the dummy. At that query x_i has count zero in the omitted history, so y_i wins. The answer first(seed_i) is exactly its position. Next ask a separate single-omission query deleting that position from the original history. The same midpoint argument reveals its round-two position. Repeat independently for every i and round.

The answer function decodes all (L!/(L-m)!)^h histories. This requires at least h log2(L!/(L-m)!) bits for fixed-width retained state, or the same asymptotic bound for variable-width state. For fixed h this is Omega(N log T) bits since at least half the m factors are at least L/2. With Theta(log T)-bit words this matches the O(N) worst-case storage above on this family. In particular h=1 needs only two bonus levels and constant score margins. For growing h the bound is Omega(Nh log L) bits, without claiming a matching word bound in every regime.

The lower bound charges all history-dependent information. It allows shared static query definitions and identical final counts. It does not allow the ordered query or winner trace for free. It varies N, unlike Theorem 10 for an uncapped bonus and fixed N. It proves no lower bound for approximate answers or downstream text. check_positions.py decodes slots by full replay, independently of cap_index.py.
