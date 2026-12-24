# A fixed-query order effect and a bound on retained information

## Model and construction

Use three documents w,x,y, represented by the first three standard basis vectors of R^4. All three are candidates on every read. For every row of the table construct a unit query by appending the positive square root of one minus the sum of squared entries. Its three cosine scores are exactly the listed entries. At each read add f(c)=0.1 ln(1+c) to the score of each document with current count c, select k=2 winners, and increment both counts by one. Start with zero counts. Use a fixed tie order.

| Query | w | x | y | Intended winners |
|---|---:|---:|---:|---|
| A | 0.1 ln(3/2) | 0 | 0.50 | y,w |
| B | 0 | 0.50 | 0.45 | x,y |
| C | 0.40 | 0.50 | 0 | w,x |
| D, held out | 0.1 ln(13/6) | 0 | 0.50 | determined after repair |

Let r>=1. The common prefix is (CCB)^r C. Partition r into positive integers g_1,...,g_m. Append a block A^g C^g B^(2g) for each part g in order. Every history has length T=7r+1 and the same query histogram. Powers denote consecutive reads.

**Claim 1.** Every original read returns its intended winner set. All these histories end with counts (4r+1,6r+1,4r). Precisely the first A of each block emits one conditional label x for w. No other read is vulnerable. With B=4 the budget index builds floor(m/4) checkpoints.

**Proof.** In the prefix each C selects w,x and each B selects x,y. Before prefix triplet j starting at j=0 the counts are (2j,2j,j). Even after decrementing either intended winner by one with clamping at zero, the largest possible ratio of a prefix outsider's count-plus-one to that winner's count-plus-one is at most 5. For C this follows from w,x having at least the count of y. For B the largest ratio is (2j+3)/max(1,j). As 0.1 ln 5<0.4, those winners remain ahead. The extra C also satisfies this bound.

At the suffix start the counts are (2r+1,3r+1,r). Throughout the suffix, even under one omission, every document starts with count at least r-1 and no count exceeds T. The bonus spread is at most 0.1 ln((7r+2)/r)<=0.1 ln 9. Therefore B and C retain their intended winners, and y always wins on A, even under one omission. This bound also covers testing an original winner with one decrement.

At a block start put q=r plus the sum of earlier parts. The two relevant counts are 2q+1 and 3q+1. Exponentiating the scores divided by 0.1 gives the strict order

    D(x)=3q+1 < D(w)=3q+1.5 < K(x)=3q+2 < K(w)=3q+3.

Here D is a one-count decrease, distinct from the held-out query named D. Thus w wins but yields to x if only w is decreased. Later A reads in the same block increment w without incrementing x, so even a decreased w wins. The rest of that block brings w and x to 2(q+g)+1 and 3(q+g)+1. This proves the induction. Each block contributes g selections of y on A and 2g on B. The prefix already selected w, so every first A is eligible for indexing. The conditional batches on w are singletons, each charged one unit even after trimming. There are no forced resets. This proves the checkpoint count.

## Omission cascade

**Claim 2.** Deleting any one A from block j changes exactly the A reads in subsequent blocks. Write u for the sum of parts after j. The exact final counts are (4r-u,6r+1+u,4r-1). Repairing only the two touched documents w,y to their exact final values leaves x too low by u. Deleting any B or C changes no retained winner set.

**Proof.** Removing A decreases w and y. All remaining A reads in the same block retain w because they occur after the first A and one decrement is safe there. At the first A in the next block, w has one fewer count while x is unchanged. Claim 1's strict inequalities make x win. After the first switch, x has at least one additional count and w is further behind. Within that A run, x gains every time and w never does. At any later block start, the original one-decrement inequality still holds and the accumulated differences only strengthen it. B and C remain fixed by the spread bound. Each switch subtracts one further w increment and adds one x increment. An omitted B lowers x and y, which cannot cause w to lose. An omitted C lowers w and x together, so the conditional inequality preserves w, and later A reads are safe. This completes the proof.

For equal parts g dividing r, the mean displaced count over a uniform A omission is (r-g)/2. The fraction of all single omissions with any changed winner set is (r-g)/(7r+1). The very first A is at zero-based index 3r+1 in every trace. At g=1 its omission changes r-1 subsequent reads. At g=r it changes none. The two histories match even in the prefix up to and including the omitted read.

For g=1 and this omission the exact counts are (3r+1,7r,4r-1). Oracle local repair leaves (3r+1,6r+1,4r-1). Query D gives w an exponentiated key of (13/6)(3r+2), strictly between 6r+2 and 7r+1 for r>=7. The high score of y guarantees its selection. Thus the answer is y,x after exact repair and y,w after oracle local repair. At g=r local and exact agree on y,w. This is a retrieval-set difference with synthetic vectors, not an LLM answer experiment.

## Why RawRows can be slow even with fixed queries

For equal g every seed C omission contains both w and x and passes all m=r/g conditional tests. There are 2r+1 such prefix reads. The total RawRows link checks for all omissions are at least (2r+1)m. An upper bound is O(T(m+1)) because there are only m vulnerable events. Thus uniform mean lookup work is Theta(1+m) for this implementation. It ranges from constant to linear in T on the matched family. The forward algorithm that explicitly visits every unfinalized owner at each vulnerable event also makes at least (2r+1)m candidate visits. Budget with fixed k=2 and B=4 has a constant worst-case cut lookup. These bounds exclude replay and enumerating all changed events.

## A representation-independent lower bound with explicit scope

**Claim 3.** A deterministic exact system with no access to the original trace after preprocessing needs Omega(T) bits of retained history-dependent information in the worst case, even for these three documents and three fixed query vectors. This applies to answering either first-change queries or the exact final count of x after a specified omission.

**Proof.** Set r=2m. Independently choose each of m suffix modules of length eight. Encode bit zero with ACBBACBB (parts 1,1) and bit one with AACCBBBB (part 2). Every choice gives the same final state, histogram, common prefix, document universe, query vectors and T=14m+1. For module j indexed from zero, let d_j=3r+1+8j. Every history has query A at d_j. By Claim 2 the first change after omitting it is d_j+4 for bit zero and d_j+8 for bit one, with no change for bit one in the last module. Equivalently its final x count is 6r+1+r-2j-1-bit_j. Either answer decodes the bit. Two distinct strings cannot share the same retained representation. Distinguishing 2^m possibilities requires at least m bits in the worst case. Padding with at most thirteen C reads after the modules extends the asymptotic bound to arbitrary sufficiently large lengths while preserving distinguishability.

This lower bound counts all retained history-dependent information including any accessible logs. It is not an auxiliary-index lower bound with free access to the trace. It is in bits, not words. It does not settle whether O(Tk) words suffice together with worst-case O(k²) append and lookup.

## Sensitivity of the probe

For a fixed cyclic schedule, perturb A's score on w by delta. The strict overlap of the conditional inequalities at all first A events is

    0.1 ln(1-0.5/(6r-1.5)) < delta < 0.1 ln(1+0.5/(6r-1.5)).

This follows by testing the largest q=2r-1. The upper and lower limits ensure the decreased score of w lies strictly between the two x keys. The original winning inequality then holds as well. The interval narrows as r grows, which limits the robustness of the fixed cyclic example. For the supplementary adjusted schedule, fix rho=1.5 exp(delta/0.1) between 1.4 and 1.6. Before a probe with w count a, aim for x count floor(rho*a). A noninteger rho*a gives the same conditional comparison. The script uses only fixed queries and changes the number of intervening B reads to track that target. Those sensitivity trials are separate from the matched-histogram theorem.
