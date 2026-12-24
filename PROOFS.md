# Formal Proofs for ReadUndo and FreqUndo

**Date:** 2026-12-24  
**Scope:** Exact single-read, multi-read, sequential, and cumulative-frequency unlearning in adaptive top-`k` retrieval over a fixed corpus, fixed candidate sets, fixed query sequence, and deterministic tie-breaking.

---

## 1. Model and Notation

Let $\mathcal{D} = \{1, \dots, N\}$ be a fixed corpus and let $\mathcal{H} = (e_0, e_1, \dots, e_{T-1})$ be a history of $T$ read events with strictly increasing timestamps $\tau_0 < \tau_1 < \dots < \tau_{T-1}$. Each event $e_t$ supplies a fixed query $q_t$, a fixed candidate list $C_t \subseteq \mathcal{D}$ with static relevance scores $s_t(i) \in \mathbb{R}$, and a fixed tie-break position $\mathrm{pos}_t(i) \in \{0, \dots, |C_t|-1\}$.

At event $t$, given a state vector $\sigma_t \in \mathbb{R}^N$, each candidate $i \in C_t$ receives the comparison key:
$$K_t(i; \sigma_t) = \bigl(s_t(i) + \phi(\sigma_t[i], \tau_t),\; -\mathrm{pos}_t(i)\bigr)$$
ordered lexicographically descending (ties broken by lower $\mathrm{pos}_t(i)$). The retriever returns the top-$k$ set $W_t(\sigma_t) \subseteq C_t$ (taking all of $C_t$ if $|C_t| \le k$), and updates $\sigma_{t+1}$ solely on $W_t$:
- **Overwrite-reset family (`ReadUndo`, e.g., LangChain `TimeWeightedVectorStoreRetriever`, Generative Agents with static importance):** $\sigma_t[i] = \text{last\_access}(i)$, $\phi(\ell, \tau) = w_{\mathrm{rec}} \cdot b^{(\tau - \ell)}$ with $w_{\mathrm{rec}} \ge 0$, $b \in (0, 1]$ (monotone non-decreasing in $\ell$), and update $\sigma_{t+1}[i] = \tau_t$ for $i \in W_t$ (unchanged otherwise). Static per-document importance $\beta \cdot \mathrm{imp}(i)$ folds identically into $s_t(i)$.
- **Cumulative-frequency family (`FreqUndo`):** $\sigma_t[i] = \mathrm{count}(i) \in \mathbb{Z}_{\ge 0}$, $\phi(c, \tau) = f(c)$ with $f$ monotone non-decreasing (e.g., $w_{\mathrm{freq}}\log(1+c)$), and update $\sigma_{t+1}[i] = \sigma_t[i] + 1$ for $i \in W_t$ (unchanged otherwise).

For a deleted read index $d \in \{0, \dots, T-2\}$, let $\sigma^{(d)}$ denote the counterfactual state sequence obtained by omitting event $d$ (leaving $\sigma^{(d)}_{d+1} = \sigma_d$) and replaying all $t > d$. Define the **first-change event**:
$$t^*(d) = \min\bigl\{\, t \in \{d+1, \dots, T-1\} : W_t(\sigma^{(d)}_t) \neq W_t(\sigma_t) \,\bigr\}$$
with $t^*(d) = \infty$ if no such $t$ exists. (Equality is over unordered sets, since neither update rule depends on order inside $W_t$.)

---

## 2. Lemma 1 (Top-$2k$ Sufficiency)

**Lemma 1.** *Fix event $t > d$ and assume $W_{t'}(\sigma^{(d)}_{t'}) = W_{t'}(\sigma_{t'})$ for all $d < t' < t$. Assume that in either family at most $k$ items satisfy $\sigma^{(d)}_t[i] < \sigma_t[i]$, and all other items satisfy $\sigma^{(d)}_t[i] = \sigma_t[i]$. Let $S_t$ be the top $\min(2k, |C_t|)$ items of $C_t$ under $K_t(\cdot; \sigma_t)$. Then:*
1. *If $|C_t| \le k$, then $W_t(\sigma^{(d)}_t) = W_t(\sigma_t)$.*
2. *If $|C_t| > k$, no item $u \in C_t \setminus S_t$ can appear in $W_t(\sigma^{(d)}_t)$.*

**Proof.**  
Part (1) is trivial because both runs return all of $C_t$. For part (2), let $L_t = S_t \setminus W_t(\sigma_t)$ be the next $\min(k, |C_t| - k)$ highest-ranked items in the original run. If $|C_t| \le 2k$, then $C_t \setminus S_t = \emptyset$ and the claim is vacuous. Otherwise $|S_t| = 2k$. Because at most $k$ items in $C_t$ have lowered state (and hence lowered or equal key, by monotonicity of $\phi$) and none have increased key, **at least $k$ distinct items in $S_t$** retain their exact original keys $K_t(x; \sigma^{(d)}_t) = K_t(x; \sigma_t)$. Every item $x \in S_t$ satisfies $K_t(x; \sigma_t) > K_t(u; \sigma_t) \ge K_t(u; \sigma^{(d)}_t)$ for every $u \in C_t \setminus S_t$ (strict inequality holds by deterministic tie-breaking on $\mathrm{pos}_t$). Thus at least $k$ items in $S_t$ strictly outrank $u$ in the counterfactual run, so $u \notin W_t(\sigma^{(d)}_t)$. $\square$

---

## 3. Theorem 1 (`ReadUndo`: Exact First-Change Indexing for Overwrite-Reset Rules)

**Theorem 1.** *For the overwrite-reset family with strictly increasing timestamps, let $t$ be any event with $|C_t| > k$ and shortlist $S_t$ ($W_t$ winners, $L_t = S_t \setminus W_t$ losers, leading loser $\ell_0 \in L_t$). For each $i \in S_t$, let $o(i) = \sigma_t[i]$ be its most recent access event index ($-1$ if initial). Let $\ell_{\mathrm{alt}}$ be the highest-ranked loser in $L_t$ with $o(\ell_{\mathrm{alt}}) \neq o(\ell_0)$ (key $(-\infty, 0)$ if none exists). For any candidate owner $d \ge 0$ present in $S_t$, define:*
- $\tilde{K}_t(i, d) = K_t\bigl(i;\, \sigma_d[i]\bigr)$ *for $i$ with $o(i) = d$,*
- $w_{\min}(d) = \min\{\, \tilde{K}_t(i, d) : i \in W_t,\; o(i) = d \,\}$ *(if non-empty),*
- $r(d) = \begin{cases} K_t(\ell_{\mathrm{alt}}; \sigma_t) & \text{if } o(\ell_0) = d,\\ K_t(\ell_0; \sigma_t) & \text{otherwise,} \end{cases}$
- $g_{\max}(d) = \max\{\, \tilde{K}_t(i, d) : i \in L_t,\; o(i) = d \,\}$ *(with $-\infty$ if empty).*

*Recording the earliest event $t$ at which $w_{\min}(d) < \max\bigl(r(d),\, g_{\max}(d)\bigr)$ yields the exact first-change event $t^*(d)$ for every single-read removal $d \in \{0, \dots, T-2\}$ (or $t^*(d) = \infty$ if no event triggers). Given the ranked top-$2k$ shortlist $S_t$ at each read, constructing this index takes $O(k)$ expected extra work per read, or $O(Tk)$ total, and lookup is $O(1)$.*

**Proof (by strong induction on $t$).**  
Fix $d$ and suppose no event $t' \in (d, t)$ changed winner sets: $W_{t'}(\sigma^{(d)}_{t'}) = W_{t'}(\sigma_{t'})$ for all $d < t' < t$.

*Invariant (State difference):* Both runs executed the exact same overwrite $\sigma[i] \leftarrow \tau_{t'}$ on the exact same sets $W_{t'}$ for every $t' \in (d, t)$. Therefore, for every $i \in \mathcal{D}$:
$$\sigma^{(d)}_t[i] = \begin{cases} \sigma_d[i] < \tau_d = \sigma_t[i] & \text{if } o(i) = d,\\ \sigma_t[i] & \text{if } o(i) \neq d. \end{cases}$$
(Note: if $o(i) < d$ or $o(i) > d$, the latest access either preceded $d$ or overwrote $d$'s write in both runs.) Since $|W_d| = k$, at most $k$ items satisfy $o(i) = d$, so Lemma 1 applies.

*Exact set-change criterion at $t$:* Because $W_t(\sigma^{(d)}_t) \subseteq S_t$ and $|W_t(\sigma^{(d)}_t)| = |W_t| = k$, the set changes iff some winner $w \in W_t$ is beaten by some loser $\ell \in L_t$ under $\sigma^{(d)}_t$. Since non-owner items retain their exact keys and owner items can only decrease:
- No winner with $o(w) \neq d$ can fall below any loser (its key is unchanged and every loser's key is non-increasing).
- Thus a flip occurs iff $W_t \cap \{o = d\} \neq \emptyset$ **and** the weakest counterfactual winner $w_{\min}(d)$ is strictly beaten by the strongest counterfactual loser $\ell^*_{\mathrm{cf}} = \max_{\ell \in L_t} K_t(\ell; \sigma^{(d)}_t)$.
- Partition $L_t$ into $L_t^{(d)} = \{\ell \in L_t : o(\ell) = d\}$ and $L_t^{(\neq d)} = L_t \setminus L_t^{(d)}$. By definition, $\max_{\ell \in L_t^{(d)}} K_t(\ell; \sigma^{(d)}_t) = g_{\max}(d)$. Since $L_t$ is sorted descending under $K_t(\cdot; \sigma_t)$, the maximum over $L_t^{(\neq d)}$ is $K_t(\ell_0; \sigma_t)$ if $o(\ell_0) \neq d$, and $K_t(\ell_{\mathrm{alt}}; \sigma_t)$ if $o(\ell_0) = d$ — which equals $r(d)$. Hence $\ell^*_{\mathrm{cf}} = \max(r(d), g_{\max}(d))$.

Therefore $W_t(\sigma^{(d)}_t) \neq W_t(\sigma_t)$ iff $w_{\min}(d) < \max(r(d), g_{\max}(d))$. Recording only the earliest triggering $t$ per $d$ yields $t^*(d)$ exactly.

*Complexity:* Scanning $S_t$ (size $\le 2k$) once finds $o(\ell_0)$ and $\ell_{\mathrm{alt}}$, computes $\tilde{K}_t(i, d)$, and populates hash maps `weakest[d]` and `strongest[d]` in $O(k)$ expected time (assuming $O(1)$ lookup of $\sigma_d[i]$ from the delta log of read $d$, which has size $k$). Summing over $T$ reads gives $O(Tk)$ expected extra work. $\square$

*Remark (Suffix replay and exactness):* Once $t^*(d)$ is known, copying $\sigma_{t^*(d)}$, resetting $\sigma[i] \leftarrow \sigma_d[i]$ for any $i \in W_d$ still having $o(i) = d$, and replaying $t \ge t^*(d)$ (stopping early as soon as $\sigma^{(d)}_t = \sigma_t$) produces $\sigma^{(d)}_T$ identically by determinism. Note $O(Tk)$ bounds **index construction**, not worst-case suffix replay.

---

## 4. Theorem 2 (`FreqUndo`: Boundary and Exact Algorithm for Cumulative Counters)

**Proposition 2a (Failure of overwrite-reset indexing for cumulative counters).**  
*Under $\phi(c) = w_{\mathrm{freq}}\log(1+c)$ with $w_{\mathrm{freq}} > 0$, removing read $d$ leaves $\sigma^{(d)}_t[i] = \sigma_t[i] - 1$ for every $i \in W_d$ **even after** $i$ is re-accessed at some $t' \in (d, t)$. Consequently, a reset-on-reaccess rule that stops monitoring $i$ after $t'$ is unsound.*

**Proof.** On any prefix with identical winner sets, both runs increment $\sigma[i]$ by $+1$ whenever $i \in W_{t'}$. Thus the difference $\sigma_t[i] - \sigma^{(d)}_t[i] = \mathbb{I}[i \in W_d]$ is invariant across all subsequent accesses until $t^*(d)$. (Confirmed empirically: `src/eval_architectures_and_embeddings.py` observes `184 / 6,048` silently missed flips across 6 BEIR/embedding configurations.) $\square$

**Theorem 2 (`FreqUndo` Exact First-Change Indexing).**  
*For any monotone non-decreasing $\phi(c)$ with single-read updates $\sigma_{t+1}[i] = \sigma_t[i] + \mathbb{I}[i \in W_t]$, maintain inverted posting lists $\mathrm{owners}[i] = \{d < t : i \in W_d,\; d \text{ not yet finalized}\}$. At event $t$ with $|C_t| > k$, shortlist $S_t = W_t \cup L_t$, and leading loser $\ell_0 \in L_t$, define the cooled key $K_t^{\downarrow}(i) = K_t(i;\, \sigma_t[i] - 1)$ and the **vulnerable winner set**:*
$$V_t = \bigl\{\, w \in W_t : K_t^{\downarrow}(w) < K_t(\ell_0; \sigma_t) \,\bigr\}.$$
*Then:*
1. *A single past read $d < t$ with $t^*(d) > t-1$ satisfies $t^*(d) = t$ **only if** $d \in \bigcup_{w \in V_t} \mathrm{owners}[w]$.*
2. *For each candidate $d \in \bigcup_{w \in V_t} \mathrm{owners}[w]$, $t^*(d) = t$ iff:*
   $$\min_{w \in V_t \cap W_d} K_t^{\downarrow}(w) \;<\; \max_{\ell \in L_t} \begin{cases} K_t^{\downarrow}(\ell) & \text{if } \ell \in W_d,\\ K_t(\ell; \sigma_t) & \text{if } \ell \notin W_d. \end{cases}$$
3. *Finalizing and removing $d$ from all $\mathrm{owners}[i]$ ($i \in W_d$) upon its first trigger guarantees $t^*(d)$ is exact for every $d$, with $O(k)$ work on every event where $V_t = \emptyset$ and amortized $O(Tk)$ total posting-list **insertion and deletion (cleanup)** across the entire history. (Note: total **candidate-check** work during indexing can be quadratic in the worst case; see Proposition 2b below.)*

**Proof.**  
By Proposition 2a, prior to $t^*(d)$ exactly $|W_d| = k$ items have state lowered by $1$ and no item rises, so Lemma 1 holds ($W_t(\sigma^{(d)}_t) \subseteq S_t$). For any winner $w \in W_t$:
- If $w \notin W_d$, its key is unchanged and no loser's key increases, so $w$ cannot be displaced.
- If $w \in W_d \setminus V_t$, then $K_t^{\downarrow}(w) \ge K_t(\ell_0; \sigma_t) \ge \max_{\ell \in L_t} K_t(\ell; \sigma^{(d)}_t)$ because lowering any loser in $L_t \cap W_d$ can only decrease (never raise) the maximum loser key. Thus $w$ cannot be displaced.
Hence a flip at $t$ requires $V_t \cap W_d \neq \emptyset$, establishing (1). Equivalence (2) follows directly from Lemma 1 and the invariant $\sigma^{(d)}_t[i] = \sigma_t[i] - \mathbb{I}[i \in W_d]$. For (3), since each read $d$ enters $|W_d| = k$ posting lists once and is deleted from those $k$ lists at most once upon finalization, total insertion and deletion work is $O(Tk)$. $\square$

**Proposition 2b (Worst-Case $\Theta(T^2)$ Candidate Checks for `FreqUndo`).**  
*Total posting-list cleanup in Theorem 2 is $O(Tk)$, whereas total **unresolved candidate checks** across all events satisfies an upper bound of $O(T^2 k)$ and a tight lower bound of $\Omega(T^2)$ even for $k = 2$ and a corpus of $N = 4$ items.*

**Proof.**  
*Upper bound:* At each event $t \in \{0, \dots, T-1\}$, $|\bigcup_{w \in V_t} \mathrm{owners}[w]| \le t$, and evaluating a candidate read $d$ over $V_t \cup L_t$ (size at most $2k$) takes $O(k)$ time. Summing over $t$ gives $O(T^2 k)$ worst-case indexing time (or $O(T^2)$ candidate visits).

*Lower bound (explicit $k=2$, $N=4$ construction, verified in `src/eval_frequndo_worstcase.py`):* Let $\mathcal{D} = \{w^*, L, a, u\}$, $f(c) = w_{\mathrm{freq}}\log(1+c)$ with $w_{\mathrm{freq}} > 0$, and $r = \lfloor T/3 \rfloor \ge 1$.
1. **Phase 1 ($r$ reads, $t = 0, \dots, r-1$):** Present $C_t = \{w^*, L, a\}$ with similarities $(1, 1, -10)$. Every read returns $W_t = \{w^*, L\}$. Hence $\mathrm{count}(w^*) = \mathrm{count}(L) = r$, and every $d \in \{0, \dots, r-1\}$ is recorded in both $\mathrm{owners}[w^*]$ and $\mathrm{owners}[L]$.
2. **Phase 2 ($r$ pairs of reads, indexed $j = 0, \dots, r-1$):**
   - *Probe read $t_j$:* Let $c = r + j$, $\Delta_j = f(c) - f(c-1) > 0$, and $\varepsilon_j = \Delta_j / 2$. Present $C_{t_j} = \{u, w^*, L, a\}$ with similarities $(100,\, 1 + \varepsilon_j,\, 1,\, -10)$. Because $\mathrm{count}(w^*) = \mathrm{count}(L) = c$, we have $s(w^*) + f(c) > s(L) + f(c)$, so $W_{t_j} = \{u, w^*\}$ and leading loser $\ell_0 = L$. However, $s(w^*) + f(c-1) = 1 + f(c) - \Delta_j/2 < 1 + f(c) = s(L) + f(c)$, so $w^* \in V_{t_j}$. Therefore `FreqUndo` visits **all** unfinalized reads in $\mathrm{owners}[w^*]$. For every Phase-1 read $d \in \{0, \dots, r-1\}$, both $w^*$ and $L$ belong to $W_d$, so removing $d$ cools both by $1$; their margin remains $(1 + \varepsilon_j + f(c-1)) - (1 + f(c-1)) = \varepsilon_j > 0$, and both exceed $s(a) = -10$. Thus **no Phase-1 read flips or finalizes**. Meanwhile, any prior probe read $t_{j'}$ ($j' < j$) owns $\{u, w^*\}$ without $L$, so $t_{j'}$ is visited once and immediately finalized at $t_j$.
   - *Sync-refresh read $t_j + 1$:* Present $C = \{u, L, a\}$ with similarities $(100, 1, -10)$. Winners are $\{u, L\}$, restoring $\mathrm{count}(L) = \mathrm{count}(w^*) = c + 1$ for probe $j+1$ without inserting into $\mathrm{owners}[w^*]$.
3. **Sentinel:** One trailing dummy read ensures the final probe $t_{r-1}$ is indexed.

Summing over $j = 0, \dots, r-1$, probe $0$ performs $r$ checks and each probe $j \ge 1$ performs $r + 1$ checks ($r$ unfinalized Phase-1 reads plus prior probe $t_{j-1}$), giving **exactly** $r^2 + r - 1 = \lfloor T/3 \rfloor^2 + \lfloor T/3 \rfloor - 1 = \Theta(T^2)$ candidate visits with $r - 1$ finalized reads and $r$ permanently unresolved Phase-1 reads. (Verified identically in `src/eval_frequndo_worstcase.py`: $T=9 \to 11$, $T=30 \to 109$, $T=120 \to 1{,}639$, $T=300 \to 10{,}099$, $T=600 \to 40{,}199$.) $\square$

*Takeaway:* `FreqUndo` is exact and fast empirically (`0.22-0.59` checks/event on BEIR), and its posting-list cleanup is strictly $O(Tk)$, **but** unlike overwrite-reset `ReadUndo` (strictly $O(Tk)$ total indexing given top-$2k$ shortlists), `FreqUndo` admits a $\Theta(T^2)$ worst case when co-retrieved pairs repeatedly stay near a decision boundary.

---

## 5. Theorem 3 (Multi-Read / Conversation Deletion Boundary)

**Theorem 3.** *Let $D \subseteq \{0, \dots, T-2\}$ with $|D| = m$ be a set of omitted reads under the overwrite-reset family. Before the first changed retained event $t^*(D) = \min\{t \notin D,\; t > \min D : W_t(\sigma^{(D)}_t) \neq W_t(\sigma_t)\}$:*
1. *For every $i \in \mathcal{D}$, $\sigma^{(D)}_t[i] = \sigma_t[i]$ if $o(i) \notin D$, and $\sigma^{(D)}_t[i] = \tau_{o^*(i)}$ otherwise, where $o^*(i)$ is the most recent access strictly before $t$ not in $D$ (or initial timestamp).*
2. *At most $\min(mk, N)$ items can be cooled simultaneously; therefore the candidate shortlist needed to guarantee no external item enters top-$k$ is the top $\min\bigl((m+1)k,\, |C_t|\bigr)$ entries of $C_t$ (not $2k$ when $m > 1$).*
3. *Scanning retained events $t \notin D$ only when $\mathrm{dirty}_t \cap W_t \neq \emptyset$ (where $\mathrm{dirty}_t = \{i : o(i) \in D\}$) and checking top-$\min((m+1)k, |C_t|)$ identifies $t^*(D)$ identically to full replay.*

**Proof.** Immediate generalization of Lemma 1 and Theorem 1: while $W_{t'}(\sigma^{(D)}_{t'}) = W_{t'}(\sigma_{t'})$ for all retained $t' \in (\min D, t)$, every $i$ whose latest access is not in $D$ holds the exact same timestamp in both runs, and at most $|D| \cdot k = mk$ distinct items have $o(i) \in D$. Thus at least $k$ items in the top $(m+1)k$ keep their exact original keys, preventing any item below rank $(m+1)k$ from entering $W_t(\sigma^{(D)}_t)$. $\square$

---

## 6. Corollary 1 (Sequential Deletions)

**Corollary 1.** *After applying deletion $d_1$ using Theorem 1 and replaying the suffix from $t^*(d_1)$ until convergence (producing the exact trace $\mathcal{H}^{(1)}$ identical to omitting $d_1$ from scratch), rebuilding the first-change index on $\mathcal{H}^{(1)}$ restores all preconditions of Theorem 1 for the next deletion $d_2$, yielding exact unlearning across any arbitrary sequence $(d_1, \dots, d_R)$.*

*(Note: when $t^*(d_1) = \infty$, event sets do not change, though timestamps of items with $o(i) = d_1$ shift downward, which can change future `first_idx[d']` values for $d' = o_{\mathrm{prev}}(i)$. Re-indexing over the affected suffix guarantees exactness. Incremental maintenance in `src/eval_sequential_fast.py` tracks inverted shortlist posting lists `in_short[i]` (events whose top-$2k$ contains $i$) and refreshes only events in the modified suffix or containing a touched document, matching full brute-force rebuilds identically with `0` drift across `20/20` seeds and `400` sequential deletions (`src/eval_sequential_fast.py`).)*

---

## 7. Empirical Verification Summary

| Result | Script | Checks | Mismatches |
|---|---|---:|---:|
| Theorem 1 (`ReadUndo` overwrite-reset, real BEIR) | `src/eval_real_embeddings.py` | 12,096 | 0 |
| Theorem 1 (`T=1,000-5,000`, sparse checkpoints + delta log) | `src/bench_scale_and_cost.py` | 480 | 0 |
| Theorem 1 (3 embeddings x 2 overwrite-reset architectures) | `src/eval_architectures_and_embeddings.py` | 12,096 | 0 |
| Proposition 2a (overwrite-reset fails on `frequency_log1p`) | `src/eval_architectures_and_embeddings.py` | 6,048 | 184 silently missed |
| Theorem 2 (`FreqUndo`, randomized tied stress test) | `src/eval_freq_undo.py` | 11,040 | 0 |
| Theorem 2 (`FreqUndo`, BEIR x 3 embeddings) | `src/eval_freq_undo.py` | 7,620 | 0 |
| Theorem 3 (Multi-read v1 + v2, `m in {1,2,4,8,16}`) | `src/eval_multi_read.py`, `src/eval_multi_read_v2.py` | 4,400 | 0 |
| Corollary 1 (Sequential `R=20` live deletions, full + incremental) | `src/eval_sequential_deletions.py`, `src/eval_sequential_fast.py` | 800 | 0 (`0/20` index drift) |
| Proposition 2b (`FreqUndo` $\Theta(T^2)$ worst case, $T \in \{9,30,120,300,600\}$) | `src/eval_frequndo_worstcase.py` | 5 traces (`11..40,199` checks) | exact $r^2+r-1$ (`0` mismatches) |
| Theorem 1 + Vectorized `p95` (`FAISS` candidates, $T=1\text{k}-5\text{k}$) | `src/bench_real_vectordb.py` | 480 | 0 |
| Theorem 1 & Theorem 2 (`LoCoMo` + `LongMemEval`, real timestamps) | `src/eval_conv_benchmarks.py` | 6,056 | 0 |

**Exact check totals (verified by script):** exact algorithms = **`55,068`** checks (`12,096 + 480 + 12,096 + 11,040 + 7,620 + 4,400 + 800 + 480 + 6,056`), `0` mismatches; including the broken overwrite-reset baseline (`6,048`, `184` silently missed flips) = **`61,116`** total checks.
