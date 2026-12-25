# Formal Proofs for ReadUndo and FreqUndo

**Date:** 2026-12-24  
**Scope:** Exact single-read, multi-read, sequential, and cumulative-frequency unlearning in adaptive top-`k` retrieval over a fixed corpus, fixed candidate sets, fixed query sequence, and deterministic tie-breaking.

---

## 1. Model and Notation

Let $\mathcal{D} = \{1, \dots, N\}$ be a fixed corpus and let $\mathcal{H} = (e_0, e_1, \dots, e_{T-1})$ be a history of $T$ read events with strictly increasing timestamps $\tau_0 < \tau_1 < \dots < \tau_{T-1}$. Each event $e_t$ supplies a fixed query $q_t$, a fixed candidate list $C_t \subseteq \mathcal{D}$ with static relevance scores $s_t(i) \in \mathbb{R}$, and a fixed tie-break position $\mathrm{pos}_t(i) \in \{0, \dots, |C_t|-1\}$.

At event $t$, given a state vector $\sigma_t \in \mathbb{R}^N$, each candidate $i \in C_t$ receives the comparison key:
$$K_t(i; \sigma_t) = \bigl(s_t(i) + \phi(\sigma_t[i], \tau_t),\; -\mathrm{pos}_t(i)\bigr)$$
ordered lexicographically descending (ties broken by lower $\mathrm{pos}_t(i)$). The retriever returns the top-$k$ set $W_t(\sigma_t) \subseteq C_t$ (taking all of $C_t$ if $|C_t| \le k$), and updates $\sigma_{t+1}$ solely on $W_t$:
- **Overwrite-reset family (`ReadUndo`, e.g., LangChain `TimeWeightedVectorStoreRetriever`, Generative Agents with static importance):** $\sigma_t[i]$ stores the **event index** of item $i$'s most recent access (`-1` for initial timestamps $\tau_{\mathrm{init}}(i) < \tau_0$, which strictly predate the first event), $\phi(\ell, \tau) = w_{\mathrm{rec}} \cdot b^{(\tau - \tau_{\ell})}$ with $w_{\mathrm{rec}} \ge 0$, $b \in (0, 1]$ (monotone non-decreasing in $\tau_{\ell}$), and update $\sigma_{t+1}[i] = t$ for $i \in W_t$ (unchanged otherwise). Static per-document importance $\beta \cdot \mathrm{imp}(i)$ folds identically into $s_t(i)$. (An event index need not equal a real timestamp.)
- **Cumulative-frequency family (`FreqUndo`):** $\sigma_t[i] = \mathrm{count}(i) \in \mathbb{Z}_{\ge 0}$, $\phi(c, \tau) = f(c)$ with $f$ monotone non-decreasing (e.g., $w_{\mathrm{freq}}\log(1+c)$), and update $\sigma_{t+1}[i] = \sigma_t[i] + 1$ for $i \in W_t$ (unchanged otherwise). For Theorems 4–7 we use 0-based dense document IDs in $[0, N)$ (with ID remapping stated explicitly where applicable) and define decremented key $D_t(i) = K_t(i;\, \max(0, \sigma_t[i] - 1))$ everywhere so $f(-1)$ never arises (a zero-count item cannot belong to any earlier omission).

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
(Note: if $o(i) < d$ or $o(i) > d$, the latest access either preceded $d$ or overwrote $d$'s write in both runs.) Since $|W_d| \le k$ (allowing short pools with $|C_d| < k$), at most $k$ items satisfy $o(i) = d$, so Lemma 1 applies.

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
*For any monotone non-decreasing $\phi(c)$ with single-read updates $\sigma_{t+1}[i] = \sigma_t[i] + \mathbb{I}[i \in W_t]$, maintain inverted posting lists $\mathrm{owners}[i] = \{d < t : i \in W_d,\; d \text{ not yet finalized}\}$. At event $t$ with $|C_t| > k$, shortlist $S_t = W_t \cup L_t$, and leading loser $\ell_0 \in L_t$, define the cooled key $K_t^{\downarrow}(i) = K_t(i;\, \max(0, \sigma_t[i] - 1))$ and the **vulnerable winner set**:*
$$V_t = \bigl\{\, w \in W_t : K_t^{\downarrow}(w) < K_t(\ell_0; \sigma_t) \,\bigr\}.$$
*Then:*
1. *A single past read $d < t$ with $t^*(d) > t-1$ satisfies $t^*(d) = t$ **only if** $d \in \bigcup_{w \in V_t} \mathrm{owners}[w]$.*
2. *For each candidate $d \in \bigcup_{w \in V_t} \mathrm{owners}[w]$, $t^*(d) = t$ iff:*
   $$\min_{w \in V_t \cap W_d} K_t^{\downarrow}(w) \;<\; \max_{\ell \in L_t} \begin{cases} K_t^{\downarrow}(\ell) & \text{if } \ell \in W_d,\\ K_t(\ell; \sigma_t) & \text{if } \ell \notin W_d. \end{cases}$$
3. *Finalizing and removing $d$ from all $\mathrm{owners}[i]$ ($i \in W_d$) upon its first trigger guarantees $t^*(d)$ is exact for every $d$, with $O(k)$ work on every event where $V_t = \emptyset$ and amortized $O(Tk)$ total posting-list **insertion and deletion (cleanup)** across the entire history. (Note: total **candidate-check** work during indexing can be quadratic in the worst case; see Proposition 2b below.)*

**Proof.**  
By Proposition 2a, prior to $t^*(d)$ exactly $|W_d| \le k$ items have state lowered by $1$ and no item rises, so Lemma 1 holds ($W_t(\sigma^{(d)}_t) \subseteq S_t$). For any winner $w \in W_t$:
- If $w \notin W_d$, its key is unchanged and no loser's key increases, so $w$ cannot be displaced.
- If $w \in W_d \setminus V_t$, then $K_t^{\downarrow}(w) \ge K_t(\ell_0; \sigma_t) \ge \max_{\ell \in L_t} K_t(\ell; \sigma^{(d)}_t)$ because lowering any loser in $L_t \cap W_d$ can only decrease (never raise) the maximum loser key. Thus $w$ cannot be displaced.
Hence a flip at $t$ requires $V_t \cap W_d \neq \emptyset$, establishing (1). Equivalence (2) follows directly from Lemma 1 and the invariant $\sigma^{(d)}_t[i] = \sigma_t[i] - \mathbb{I}[i \in W_d]$. For (3), since each read $d$ enters $|W_d| = k$ posting lists once and is deleted from those $k$ lists at most once upon finalization, total insertion and deletion work is $O(Tk)$. $\square$

**Proposition 2b (Worst-Case $\Theta(T^2)$ Candidate Checks for `FreqUndo`).**  
*Total posting-list cleanup in Theorem 2 is $O(Tk)$, whereas total **unresolved candidate checks** across all events satisfies an upper bound of $O(T^2 k)$ and a tight lower bound of $\Omega(T^2)$ even for $k = 2$ and a corpus of $N = 4$ items.*

**Proof.**  
*Upper bound:* At each event $t \in \{0, \dots, T-1\}$, $|\bigcup_{w \in V_t} \mathrm{owners}[w]| \le t$, and evaluating a candidate read $d$ over $V_t \cup L_t$ (size at most $2k$) takes $O(k)$ time. Summing over $t$ gives $O(T^2 k)$ worst-case indexing time (or $O(T^2)$ candidate visits).

*Lower bound (explicit $k=2$, $N=4$ construction, verified in `src/eval_frequndo_worstcase.py`):* Let $\mathcal{D} = \{w^*, L, a, u\}$, $f(c) = w_{\mathrm{freq}}\log(1+c)$ with $w_{\mathrm{freq}} > 0$, and $r = \lfloor T/3 \rfloor \ge 1$.
1. **Phase 1 ($r$ reads, $t = 0, \dots, r-1$):** Present $C_t = \{w^*, L, a\}$ with similarities $(1, 1, -10)$. Every read returns $W_t = \{w^*, L\}$. Hence $\mathrm{count}(w^*) = \mathrm{count}(L) = r$, and every $d \in \{0, \dots, r-1\}$ is recorded in both $\mathrm{owners}[w^*]$ and $\mathrm{owners}[L]$.
2. **Phase 2 ($r$ pairs of reads, indexed $j = 0, \dots, r-1$, consuming all $3r$ slots with Phase 1):** Set $s(u) = 2 + f(2r)$ (uniform in $r$ and $w_{\mathrm{freq}}$: since $\mathrm{count}(u) \le 2r - 1$, even cooled $u$ stays strictly above $L$ and $w^*$).
   - *Probe read $t_j = r + 2j$:* Let $c = r + j$, $\Delta_j = f(c) - f(c-1) > 0$, and $\varepsilon_j = \Delta_j / 2$. Present $C_{t_j} = \{u, w^*, L, a\}$ with similarities $(s(u),\, 1 + \varepsilon_j,\, 1,\, -10)$. Because $\mathrm{count}(w^*) = \mathrm{count}(L) = c$, we have $s(w^*) + f(c) > s(L) + f(c)$, so $W_{t_j} = \{u, w^*\}$ and leading loser $\ell_0 = L$. However, $s(w^*) + f(c-1) = 1 + f(c) - \Delta_j/2 < 1 + f(c) = s(L) + f(c)$, so $w^* \in V_{t_j}$. Therefore `FreqUndo` visits **all** unfinalized reads in $\mathrm{owners}[w^*]$. For every Phase-1 read $d \in \{0, \dots, r-1\}$, both $w^*$ and $L$ belong to $W_d$, so removing $d$ cools both by $1$; their margin remains $(1 + \varepsilon_j + f(c-1)) - (1 + f(c-1)) = \varepsilon_j > 0$, and both exceed $s(a) = -10$. Thus **no Phase-1 read flips or finalizes**. Meanwhile, any prior probe read $t_{j'}$ ($j' < j$) owns $\{u, w^*\}$ without $L$, so $t_{j'}$ is visited once and immediately finalized at $t_j$.
   - *Sync-refresh read $t_j + 1$:* Present $C = \{u, L, a\}$ with similarities $(s(u), 1, -10)$. Winners are $\{u, L\}$, restoring $\mathrm{count}(L) = \mathrm{count}(w^*) = c + 1$ for probe $j+1$ without inserting into $\mathrm{owners}[w^*]$.
3. **Padding (only when $T > 3r$):** Append $T - 3r$ inert reads with pool size at most $k$ (no losers, so zero additional candidate checks). Note that the last probe $t_{r-1} = 3r - 2$ already has its refresh at $3r - 1 < 3r$.

Summing over $j = 0, \dots, r-1$, probe $0$ performs $r$ checks and each probe $j \ge 1$ performs $r + 1$ checks ($r$ unfinalized Phase-1 reads plus prior probe $t_{j-1}$), giving **exactly** $r^2 + r - 1 = \lfloor T/3 \rfloor^2 + \lfloor T/3 \rfloor - 1 = \Theta(T^2)$ candidate visits with $r - 1$ finalized reads and $r$ permanently unresolved Phase-1 reads. *(Finite traces in `src/eval_frequndo_worstcase.py` used fixed $s(u) = 100$ and an extra trailing dummy when $T \equiv 0 \pmod 3$, which suffices for $w_{\mathrm{freq}}=0.5, T \le 2{,}400$ and matches the same $r^2+r-1$ count: $T=9 \to 11$, $T=30 \to 109$, $T=120 \to 1{,}639$, $T=300 \to 10{,}099$, $T=600 \to 40{,}199$.)* $\square$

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

## 6b. Theorem 4 (`FreqUndo-Reverse`: Offline Exact Indexing in $O(N + Tk^2)$)

*Provenance:* Adapted from the independent offline reverse-scan prototype preserved verbatim in `docs/FREQUNDO_REVERSE_NOTE.md` (24 December 2026). Dense-ID logic is preserved in `src/freq_undo_reverse.py:first_changes`; compact-ID remapping is implemented separately in `src/freq_undo_reverse.py:first_changes_compact`.

**Theorem 4 (`FreqUndo-Reverse`, offline).** *Given a completed trace of $T$ events, $k \ge 1$, dense document identifiers in $[0, N)$, and precomputed ranked top-$\min(2k, |C_t|)$ shortlist rows containing `(id, K, D)` (original key $K$ and decremented key $D$ holding fixed deterministic tie positions; $D = K$ at count $0$) for any non-decreasing bonus function $f(c)$, a single reverse pass computes the exact first changed winner-set event $t^*(d)$ (returning $T$ when no later event changes) for every $d \in \{0, \dots, T-1\}$ in worst-case time $O(N + Tk^2)$ and auxiliary space $O(Nk + T)$ (including the output array).*

**Proof.**  
Fix any deleted read $d$ with original winner set $A = W_d$ ($|A| \le k$). By Proposition 2a and Lemma 1, prior to the first changed event $t^*(d)$, every item in $A$ has count decreased by $1$, all other items retain their exact counts, and no document outside the original top-$\min(2k, |C_t|)$ can enter $W_t$.

At any strict future event $t > d$, a winner $w \notin A$ cannot be displaced by any non-winner (its key is unchanged and no non-winner's key increases). For a winner $w \in A$ and a shortlisted non-winner $\ell \in L_t$, there are three exhaustive cases (with strict comparisons between distinct documents under the deterministic tie order):
1. $K_t(\ell) \le D_t(w)$: $\ell$ cannot beat $w$ under any single omission; because $L_t$ is sorted descending by $K_t$, scanning stops.
2. $D_t(\ell) > D_t(w)$: $\ell$ beats $w$ **even if $\ell \in A$** (both cooled by $1$). Record a sentinel label $\bot \notin [0, N)$ at time $t$ for $w$ and stop scanning losers at $t$ for $w$.
3. $D_t(\ell) \le D_t(w) < K_t(\ell)$: $\ell$ beats $w$ iff $\ell \notin A$. Record label $\ell$ at time $t$ for $w$.

Thus $t^*(d)$ is the minimum strict future time $t > d$ at which some $w \in A$ carries a label not belonging to $A$ (note $\bot \notin A$ always).

*Sufficiency of $k$ distinct labels:* For each document $w$, maintain a list `future[w]` of at most $k$ **distinct** rival labels from the strict future, keeping only the earliest occurrence of each label and ordered ascending by event time. No label equals $w$ (winners and losers are disjoint). Because $w \in A$ and $|A| \le k$, at most $k - 1$ labels can belong to $A$; hence among any $k$ distinct labels in `future[w]`, at least one lies outside $A$ (and any later label cannot improve the earliest answer). Trimming to the first $k$ distinct labels upon prepending event $t$ is stable under reverse induction: any discarded label already had $k$ distinct predecessors at times $\le$ its own, and those distinct predecessors remain ahead of it (possibly at earlier times) after prepending $t$.

*Time and space (dense IDs):* Initializing `future`, `touched`, `seen`, and `first` takes $O(N + T)$. At each event $t$, marking $W_t$ takes $O(k)$. Each of the $\le k$ winners inspects $\le k$ entries in `future[w]`, scans $\le k$ losers, and merges at most $2k$ entries with $O(1)$ direct-address stamp checks (`stamp = t*k + j`) into a list of length $\le k$: $O(k^2)$ per event, or $O(N + Tk^2)$ total. Each document stores at most $k$ pairs, giving $O(Nk + T)$ auxiliary space (including output). $\square$

**Remark (Compact-ID wrapper: corrected time and space bounds).**  
When document identifiers are arbitrary or sparse ($N \gg Tk$), `first_changes_compact` remaps only the $N_{\mathrm{obs}} \le \min(N, 2Tk)$ distinct IDs appearing in the shortlist trace onto $[0, N_{\mathrm{obs}})$ using a hash map:
- **ID remapping:** $O(Tk)$ expected time and $O(N_{\mathrm{obs}}) = O(Tk)$ space (plus $O(Tk)$ to materialize the remapped shortlist rows).
- **Reverse scan on compact IDs:** $O(N_{\mathrm{obs}} + Tk^2) = O(Tk^2)$ worst-case time (so $O(Tk^2)$ expected total including remapping).
- **Auxiliary space (corrected):** Substituting $N_{\mathrm{obs}} \le 2Tk$ into $O(N_{\mathrm{obs}} k + T)$ yields **$O(Tk^2)$ auxiliary space** (NOT $O(Tk)$). Moreover, this bound is tight for the algorithm as written when $\Theta(T)$ events introduce $\Theta(Tk)$ distinct winners that each retain $k$ distinct rivals simultaneously. Note also that materializing `compact_trace` adds $O(Tk)$ list-copy overhead, which can exceed dense `O(N)` array allocation when $N$ is small or $k$ is large (observed directly in `results/frequndo_reverse_results.json`).

**Remark (Algorithmic boundaries).** `FreqUndo-Reverse` is **offline**: it requires a completed trace (or reverse pass over stored shortlist rows). Bounds exclude original retrieval, shortlist extraction (`O(T \cdot |C_t| \log |C_t|)` if not already cached), suffix replay after the cut, and online maintenance after live deletions. Unlike forward `FreqUndo` (Proposition 2b), it eliminates the $\Theta(T^2)$ worst case for fixed $k$; unlike `ReadUndo` (Theorem 1), it handles arbitrary non-decreasing cumulative frequency rules without overwrite-reset semantics.

### 8-Variant Complexity Comparison (Given Precomputed Top-$2k$ Shortlists)

| Algorithm | Family | Mode | Build / Append Time | Query `first(d)` | Auxiliary Space | Practical Role |
|---|---|---|---|---|---|---|
| `ReadUndo` (Theorem 1) | Overwrite-reset | Online | $O(Tk)$ expected total | $O(1)$ | $O(T)$ index (+ delta log) | Default for recency/overwrite-reset |
| `FreqUndo` forward (Thm 2, Prop 2b) | Cumulative $f(c)$ | Online | $O(Tk)$ cleanup; $\Theta(T^2)$–$O(T^2k)$ checks | $O(1)$ | $O(Tk)$ posting lists | Fastest & smallest on typical real workloads (`k=4..16`) |
| `FreqUndo-Reverse` dense (Thm 4) | Cumulative $f(c)$ | Offline | $O(N + Tk^2)$ worst case | $O(1)$ | $O(Nk + T)$ | Fastest on worst-case traces & `k=1..2` |
| `FreqUndo-Reverse` compact (Thm 4) | Cumulative $f(c)$ | Offline | $O(Tk^2)$ expected (incl. remap) | $O(1)$ | $O(Tk^2)$ | Cuts memory `2.7x–3.9x` when $N \gg Tk$ |
| `FreqUndo-Online` (Thm 5, Prop 5b) | Cumulative $f(c)$ | Online eager | $O(Tk^2)$ expected amort. (tight $\Theta(Tk^2)$ tests; $\Omega(T)$ spike) | $O(1)$ | $O(Tk + Uk) \le O(Tk^2)$ | Online eager without quadratic total |
| `FreqUndo-Lazy` (Thm 6) | Cumulative $f(c)$ | Online lazy | **$O(k^2)$ deterministic worst case / append** | **$O(k^2)$ deterministic** | $O(N + H + Tk^2)$ (tight $\Theta(Tk^2)$) | Strict per-append & per-query bound; high dense memory |
| `FreqUndo-Archive` (Thm 7) | Cumulative $f(c)$ | Online lazy + compaction | **$O(k^2)$ deterministic** (default $L \le 2$) | **$O(k^2)$ deterministic** | $O(N + H + M + \min(Mk, Uk^{3/2}))$ | Cuts repeated-winner memory up to `9.65x`; loses under high churn |
| `FreqUndo-Budget` $B=k$ (Thm 8) | Cumulative $f(c)$ | Online lazy + budget | **$O(k^2)$ deterministic** | **$O(k^2)$ deterministic** | $O(N + H + Tk + P)$ | Cuts high-churn memory ~`12x` vs Archive; $\Theta(Tk^2)$ on alternating rivals |
| `FreqUndo-Budget` $B=k^2$ (Thm 8, Prop 8b) | Cumulative $f(c)$ | Online lazy + budget | **$O(k^2)$ deterministic** | $O(k^3)$ (tight $\Omega(k^3)$) | **Unconditional $O(N + H + Tk)$** | Linear history on every trace; trades worst-case lookup ($k^3$) |

---

## 6c. Theorem 5 (`FreqUndo-Online`: Online Amortized $O(Tk^2)$ via Per-Rival LRU-$k$ Cursors)

*Provenance:* Adapted from the independent online prototype preserved verbatim in `docs/FREQUNDO_ONLINE_NOTE.md` (24 December 2026) and implemented in `src/freq_undo_online.py`.

**Theorem 5 (`FreqUndo-Online`, online append-only).** *Under the same cumulative-frequency model as Theorem 4 (fixed candidates without duplicates, deterministic total tie order, any non-decreasing bonus $f(c)$, unit increment on winners, precomputed ranked top-$\min(2k, |C_t|)$ rows `(id, K, D)` with non-negative IDs), maintaining an insertion-ordered live list `active[w]` of unfinalized omissions per winner $w$ and an LRU cache `past[w]` of at most $k$ recently processed rival labels (storing the last event index $p$ at which `(w, label)` was processed) computes exact `first[d]` after every append $t \in \{0, \dots, T-1\}$ with:*
1. *At most $|A_d|(|A_d|-1) + 1 \le k(k-1) + 1 \le k^2$ membership tests charged to each deletion $d$ (deterministic total $\le T(k(k-1)+1) \le Tk^2$).*
2. *$O(Tk^2)$ expected amortized total auxiliary indexing time over $T$ appends (assuming $O(1)$ expected hash-map and doubly-linked-list operations; individual appends may still perform $\Theta(T)$ work).*
3. *$O(Tk + Uk) \le O(Tk^2)$ live auxiliary space for $U \le \min(N, Tk)$ distinct winners.*

**Proof.**  
*Exactness:* By the same 3-case partition as Theorem 4, an emitted pair `(w, label)` at event $t$ (with sentinel $\bot \notin \mathbb{D}$ when $D_t(\ell) > D_t(w)$, else conditional label $\ell \in L_t$) finalizes precisely those active omissions $d < t$ with $w \in A_d$ and $\mathrm{label} \notin A_d$. Because `append` inserts $t$ at the end of `active[w]` *after* scanning event $t$, traversing `active[w]` in reverse yields live omissions in strictly descending order of $d$.

If `label` is present in `past[w]` with cursor $p$, then `(w, label)` was already processed at event $p$ against every omission $d < p$ then active (since $p$ itself had not yet been inserted). Any omission $d < p$ still alive must therefore satisfy $\mathrm{label} \in A_d$ permanently (membership in $A_d$ never changes). Hence stopping once $d < p$ (note: **inclusive** of $d = p$) skips zero failing tests.

*LRU-$k$ eviction invariant:* Suppose `label` was processed at event $p$ and later evicted from `past[w]` before reappearing at $t$. Eviction requires at least $k$ **other distinct** labels $\ell_1, \dots, \ell_k$ (all distinct from `label` and from $w$, since winners and losers are disjoint) to be processed for $w$ between $p$ and $t$. Any omission $d < p$ surviving both `(w, label)` and all $k$ intervening labels would have to contain $\{w, \mathrm{label}, \ell_1, \dots, \ell_k\}$ — at least $k + 2$ distinct documents (or survive sentinel $\bot$), contradicting $|A_d| \le k$. Thus no surviving $d < p$ remains active when `label` reappears, so forgetting its cursor never repeats a passing membership test `(d, w, label)`.

*Deterministic visit bound:* Each omission $d$ can pass at most $|A_d| - 1$ distinct conditional labels for each of its $|A_d|$ winners, plus at most $1$ failing test that finalizes and removes $d$ from all lists in $O(|A_d|) = O(k)$ time: at most $|A_d|(|A_d|-1) + 1 \le k(k-1) + 1 \le k^2$ visits per omission, hence $\le T(k(k-1)+1) \le Tk^2$ total.

*Time and space:* Each append emits at most $k^2$ `(w, label)` pairs and performs at most one cursor-break check per emitted pair ($O(Tk^2)$ total). Charging each passing membership test and the single finalizing test to $d$ yields $O(Tk^2)$ expected amortized time over $T$ appends. Active lists and `unresolved` hold at most $Tk$ entries total; `past` holds at most $k$ entries per winner ($O(Uk)$ with $U \le \min(N, Tk)$). $\square$

*Limitation (amortized vs worst-case per append):* A single append can finalize $\Theta(T)$ accumulated reads (`results/frequndo_online_results.json`: at $T=2{,}000$, `p50=1.3 us`, `max=995.6 us`, a `765.8x` spike, while total visits stay `1,999`). The guarantee covers cumulative work on an append-only history, not per-append latency or live committed deletions.

**Proposition 5b (Tight $\Omega(Tk^2)$ Lower Bound for `OnlineFreqUndo`'s Worst-Case Membership Tests).**  
*For every $k \ge 1$ and $r \ge 1$, there exists a valid append-only trace of length $T = r + k + 1$ with linear bonus $f(c) = c$ on which `OnlineFreqUndo` executes exactly $k(k-1) + 1$ membership tests on each of the first $r$ reads, achieving total utilization approaching $100\%$ of the upper bound $T(k(k-1)+1)$ as $r \to \infty$ (hence $\Omega(Tk^2)$ worst-case membership tests for this algorithm).*

**Proof.** Construct three phases over $S = \{0, \dots, k-1\}$, fresh dummy items $u_j = k + 1 + j$ ($0 \le j < k$), and zero-count finalizer $z = k$:
1. **Seed phase ($r$ events, $t = 0, \dots, r-1$):** Present $[(i, 1.0) : i \in S]$. Every seed returns $A_d = S$ and raises every count in $S$ to $r$.
2. **Rotation phase ($k$ events, $j = 0, \dots, k-1$):** Present dummy winner $(u_j, 1000.0)$, the $k-1$ winners $w \in S \setminus \{j\}$ with base score $1.0 - c_w$ (so $K(w) = 1.0$, $D(w) = 0.0$), and single loser $l_j = j$ with base score $0.5 - c_j$ (so $K(l_j) = 0.5$, $D(l_j) = -0.5$). For every $w \in S \setminus \{j\}$, $D(l_j) \le D(w) < K(l_j)$, so `(w, l_j)` emits conditional label $l_j \in S$. All $r$ seed reads pass all $k-1$ tests without finalizing; across $j = 0, \dots, k-1$, every label $l_j$ is distinct, so each seed accumulates exactly $k(k-1)$ passing tests.
3. **Finalizer ($1$ event, $t = r + k$):** Present $[(w, 1.0 - c_w) : w \in S]$ plus zero-count loser $(z, 0.5)$. Because $K(z) = D(z) = 0.5 > 0.0 = D(w)$, the very first winner emits sentinel $\bot$, finalizing all $r$ seeds in $+1$ test each (total $k(k-1) + 1$ per seed).

Summing across the $r$ seeds alone gives at least $r(k(k-1)+1)$ tests over $T = r + k + 1$ events, so the ratio to $T(k(k-1)+1)$ is at least $\frac{r}{r + k + 1} \to 1$ as $r \to \infty$. A second construction (`mode="log1p"` in `src/eval_freq_undo_online_tightness.py`) proves the exact same bound holds for the concave bonus $f(c) = 0.1\log(1+c)$ used in the retrieval experiments, using $k-1$ high-score filler documents $B$ and $\Delta_{r+1} > \Delta_r / 2 \iff \bigl(1 + \frac{1}{r+1}\bigr)^2 > 1 + \frac{1}{r} \iff r^2 + r - 1 > 0$ for all $r \ge 1$. Both constructions pass `3,565` brute-force first-change checks each (`0` mismatches; at $r=512$: `linear` hits $k=1 \to 99.61\%$, $k=2 \to 99.55\%$, $k=4 \to 99.27\%$, $k=8 \to 98.87\%$, $k=16 \to 98.12\%$; `log1p` hits $k=1 \to 99.81\%$, $k=2 \to 99.48\%$, $k=4 \to 99.05\%$, $k=8 \to 98.28\%$, $k=16 \to 96.79\%$). $\square$

*Scope:* Proposition 5b establishes tightness for `OnlineFreqUndo`'s worst-case membership-test count, **not** a universal lower bound over all possible online exact first-change algorithms.

---

## 6d. Theorem 6 (`FreqUndo-Lazy`: Deterministic $O(k^2)$ Worst-Case Append and Query)

*Provenance:* Integrated verbatim from the independent prototype preserved in `docs/FREQUNDO_LAZY_NOTE.md` (`FreqUndoLazy.zip`, 24 December 2026) and implemented in `src/freq_undo_lazy.py`.

**Theorem 6 (`FreqUndo-Lazy`, online lazy).** *For an append-only cumulative-frequency trace with dense IDs in $[0, N)$, precomputed ranked top-$\min(2k, |C_t|)$ rows `(id, K, D)` (with `id >= 0`, sentinel `-1`), and preallocated history capacity $H$ ($O(N + H)$ init), `LazyFreqUndo` supports both `append(row)` and `first(d)` in **deterministic worst-case $O(k^2)$** word operations per call, returning the exact earliest later event $t > d$ whose unordered top-$k$ set differs (or `None` if none has occurred yet). After $T$ appends, storage is $O(N + H + Tk^2)$ words (tight $\Theta(Tk^2)$ worst case).*

**Proof.**  
*Label reduction:* Identical 3-case partition as Theorems 4 and 5: for each winner $w \in W_t$ and loser $x \in L_t$ (descending $K$), stop at $K(x) \le D(w)$; emit sentinel `-1` alone if $D(x) > D(w)$; otherwise emit conditional label $x$. All emitted labels for $w$ at event $t$ are distinct and none equals $w$.

*Shared-cell LRU slots & suffix lemma:* For each document $w$, maintain $k$ slots ordered most-recently-used first, each holding `(label, cell)` where `cell` is an initially empty mutable 1-element cell `[None]`. On event $t$'s distinct batch of $\le k$ labels for $w$, `_advance` marks the batch in `self.mark`, partitions the old $k$ slots into `used` (hits, keeping relative order) and `free` (untouched, keeping relative order), writes `(x, t)` into each hit's cell and replaces it with a fresh empty cell `[None]`, then for each remaining marked miss pops the **oldest** slot from the back of `free`, writes `(x, t)` into its cell, and installs a fresh empty cell `[None]`, placing `slots = used + free`. After processing $w$'s batch at event $d$, the snapshot saved in `history[d]` stores references to the current $k$ cells (never reordered or replaced in place).

Fix any snapshot $S_0$ for $w$. By induction on subsequent events, until $k$ distinct labels occur strictly after $S_0$, if $j < k$ distinct labels have occurred so far, they occupy the $j$ front (most recently used) slots, each with its original $S_0$ cell permanently filled with its earliest post-$S_0$ timestamp, while the $k - j$ back slots remain untouched $S_0$ cells. When a batch at $t$ introduces $h_{\text{new}}$ resident new labels and $m$ non-resident new labels:
- Resident new labels sit in the back untouched region (since they have not appeared since $S_0$), so processing hits first fills their original $S_0$ cells with `(x, t)` and swaps in fresh cells.
- Already-seen repeats hit inside the front $j$ region and only fill fresh (non-$S_0$) cells.
- Non-resident misses pop from the **back** of `free`, where all remaining untouched $S_0$ cells reside. Thus the first $\min(m, k - j - h_{\text{new}})$ misses fill the remaining untouched $S_0$ cells with `(x, t)`; any overflow misses only touch already-replaced fresh cells.

After $k$ distinct labels have occurred post-$S_0$, all $k$ captured cells are permanently filled with $k$ distinct labels (none equal to $w$), each at its earliest post-$S_0$ timestamp. Because $|A_d| \le k$ and $w \in A_d$, at most $k - 1$ distinct labels can belong to $A_d$, so at least one captured cell carries a label outside $A_d$ (and sentinel `-1` is never in $A_d$). Taking the minimum timestamp among filled cells with `x not in A_d` over all $w \in A_d$ returns exact `first(d)` at every prefix.

*Worst-case bounds:* Each `append` marks at most $k$ labels, scans at most $k$ losers, partitions $k$ slots, and saves $k$ snapshot references per winner ($O(k)$ per winner, **$O(k^2)$ deterministic worst case**). Each `first(d)` marks $A_d$, reads at most $k^2$ cells, and unmarks $A_d$ (**$O(k^2)$ deterministic worst case**). No operation scans past events, chases update chains, or clears an $N$-element array.

*Tight $\Theta(Tk^2)$ history space (excluding separate $O(N + H)$ directories):* First **seed** the $k$ rival documents and $k$ winner documents once so every document has positive count (at count $0$, a rival would emit sentinel `-1` instead of $k$ conditional labels). On every subsequent event with linear bonus where every winner scores $1$ and every rival scores $0.5$ (via count offsets), every winner emits all $k$ conditional rivals and replaces and retains $k^2$ new cells ($\Theta(Tk^2)$ words). Empirically confirmed in `results/frequndo_4way_results.json` ($T=400, k=16$: `19,166.54 KB` vs `36.30 KB` forward and `26.91 KB` reverse; `191.67–267.19 B/Tk^2`). Conversely, after a winner's first appearance, zero-label events reuse existing `slots` lists with zero cell allocation. Also note the **no-hit case**: when fewer than $k$ distinct labels occur strictly after $S_0$, the snapshot simply retains all of them (and leaves remaining captured cells as `[None]`, contributing no candidate timestamp). $\square$

*Scope:* Shared cells eliminate the eager $\Omega(T)$ single-append output write (e.g., `r=100,000` simultaneous flips fill **one** shared cell), though enumerating all affected $d$ still costs $\Omega(T)$ output time. Replay from `first(d)` and live committed deletions remain outside the bound.

---

## 6e. Theorem 7 (`FreqUndo-Archive`: Progressive Compaction with $O(Tk + Uk^{3/2})$ History Space)

*Provenance:* Integrated verbatim from the independent prototype preserved in `docs/FREQUNDO_ARCHIVE_NOTE.md` (`FreqUndoArchive.zip`, 24 December 2026) and implemented in `src/freq_undo_archive.py`.

**Theorem 7 (`FreqUndo-Archive`, online lazy with progressive compaction).** *Let $M = \sum_{t=0}^{T-1} |W_t| \le Tk$ be the total number of winner occurrences and $U \le \min(N, M)$ be the number of distinct documents that have ever won. Under the dense-ID word model of Theorem 6 with preallocated capacity $H$, choosing integer radix $a \ge 2$ and block periods $a, a^2, \dots$ capped at $k$ ($L$ periods total; default $a = \max(2, \lceil\sqrt{k}\rceil)$ gives $L \le 2$) supports deterministic worst-case $O(Lk^2)$ `append` ($O(k^2)$ for the default) and $O(k^2)$ `first(d)` with live space:*
$$O\bigl(N + H + M + \min(Mk,\, U k a L)\bigr) \;\overset{\text{default}}{=}\; O\bigl(N + H + M + \min(Mk,\, U k^{3/2})\bigr) \;\le\; O\bigl(N + H + Tk + U k^{3/2}\bigr).$$

**Proof.**  
*Construction:* Each winner $w$ maintains a local 0-based occurrence clock $i$, a fixed $k$-entry ring of `(d, entry)` pointers (referencing the mutable `[w, slots]` entry stored in `history[d]`), and $L$ boundary snapshots `boundaries[j]` storing the latest snapshot taken immediately after local occurrence $e = \lfloor i / b_j \rfloor b_j - 1$ (a completed block of length $b_j$). A scalar `known[d]` tracks the minimum resolved hit time across retired entries of omission $d$.

Just before processing occurrence $i$ of $w$, for each period $b_j \le i$, fold entry $p = i - b_j$ (safe from ring overwrite since $b_j \le k$): inspect the entry's current $k$-cell snapshot against $A_d$ (`history[d]`).
- If a label outside $A_d$ is already visible at time $t_{\text{hit}}$, update `known[d] = min(known[d], t_hit)` and retire `entry[1] = ()`.
- If no such label is visible, redirect `entry[1]` to `boundaries[j]` (skipping if already retired or equal).

Then advance $w$'s lazy slots via Theorem 6, store the new `[w, slots]` entry in `history[d]` and `ring[i % k]`, and update `boundaries[j]` whenever $(i + 1) \bmod b_j = 0$. `first(d)` returns the minimum of `known[d]` and all remaining live entries in `history[d]`.

*Correctness:* Note $p = i - b_j \le \lfloor i / b_j \rfloor b_j - 1 = e < i$ always (even when periods do not divide one another or $k$). If folding finds a hit, later appends cannot improve that winner's earliest time, so folding into `known[d]` and retiring `entry[1]` is exact. If folding finds no hit, every label emitted for $w$ strictly after $p$ through the current prefix lies inside $A_d$; restarting at block end $e \ge p$ (even if a later non-dividing fold lands on an earlier boundary $e_2 < e_1$, since no hit occurred in $(p, i)$) yields the identical earliest future label outside $A_d$ for every continuation. Induction across completed prefixes proves exactness.

*Time and space:* Each fold marks/unmarks at most $k$ IDs and reads at most $k$ cells ($O(k)$ per fold, at most $L$ folds per winner, $O(Lk^2)$ per append; $O(k^2)$ for default $L \le 2$). `first(d)` checks `known[d]` plus at most $k$ live entries of $k$ cells ($O(k^2)$ regardless of $L$). For space, after $m$ occurrences of winner $w$: at most $a$ recent entries ($m - 1 - p < b_0$) retain private snapshots; between consecutive periods $b_j, b_{j+1}$, entries span at most $b_{j+1}$ local indices and land on at most $\lceil b_{j+1}/b_j \rceil + 1 \le a + 1$ block boundaries; entries past the final period $k$ land on at most $\lfloor m/k \rfloor$ completed $k$-block boundaries ($O(k) \cdot \lfloor m/k \rfloor = O(m)$ words total!). Including $L$ held boundaries, current `slots`, and the $k$-entry ring, summing over $U$ winners gives $O(M + UkaL)$ words (capped by $O(Mk)$ since at most $M$ original snapshots exist), plus $O(N + H)$ directories. $\square$

*Scope:* On repeated-winner workloads ($U \ll T$, e.g., dense witness $U = 2k$ with $T \ge k^{3/2}$), history space drops from $\Theta(Tk^2)$ to $O(Tk)$. When many winners are unique ($U = \Theta(Tk)$), worst-case history space remains $O(Tk^2)$, and ring/fold overhead can slightly increase memory (`+9%` when winner groups churn every `2` reads).

---

## 6f. Theorem 8 (`FreqUndo-Budget`: Parameterized $O(k^2)$ / $O(kB)$ / $O(Tk + kP/B)$ Trade-Off) & Proposition 8b

*Provenance:* Integrated verbatim from the independent prototype preserved in `docs/FREQUNDO_BUDGET_NOTE.md` (`FreqUndoBudget.zip`, 24 December 2026) and implemented in `src/freq_undo_budget.py`.

**Theorem 8 (`FreqUndo-Budget`, bounded raw scan between lazy checkpoints).** *Let $T \le H$, $k \ge 1$, $M = \sum_{t=0}^{T-1}|W_t| \le Tk$, and fix an integer budget $B \in [k, k^2]$. Under the dense-ID word model of Theorem 6 (distinct IDs in $[0, N)$, precomputed top-$\min(2k, |C_t|)$ rows `(id, K, D)`, `id >= 0`, sentinel `-1`, preallocated `history` of capacity $H$, sequential calls), `BudgetFreqUndo(n, k, H, B)` maintains:*
- *Initialization:* $O(N + H)$ words and time (`self.mark` length $N+1$, `self.slots` and `self.tail` length $N$, `self.history` length $H$).
- *Worst-case `append(row)`:* deterministic **$O(k^2)$** word operations (independent of $B$).
- *Worst-case `first(d)`:* deterministic **$O(kB)$** word operations.
- *Live space (including directories):* **$O\bigl(N + H + Tk + k \sum_w \lfloor P_w / B \rfloor\bigr) \le O(N + H + Tk + kP/B)$**, where $P = \sum_w P_w$ is the sum of non-terminal scan charges `max(1, b - a)` defined below ($P \le (k-1)(M - U) \le Tk(k-1)$).

In particular:
- **`Budget B = k^2` (`BudgetFreqUndo` default):** $O(k^2)$ `append`, $O(k^3)$ `first(d)`, and **unconditional $O(N + H + Tk)$** live space (history term $O(Tk)$ for every trace).
- **`Budget B = k` (`QuadraticTimeFreqUndo`):** $O(k^2)$ `append`, $O(k^2)$ `first(d)`, and $O(N + H + Tk + P)$ live space (linear history whenever $P = O(Tk)$).
- **Two-appearance winners:** If every winner appears at most twice, each winner emits at most one non-terminal batch with charge $\le k - 1 < B$, creating **zero checkpoints** and giving $O(Tk)$ history space even at $B = k$ and large $P$.

**Proof.**  
*Prefix sharing & terminal collapse:* Fix any event $t$ and winner $w \in W_t$. Scanning the at most $k$ losers in descending original key $K$ and stopping when $K(x) \le D(w)$ yields a prefix of the shared per-event loser-ID tuple `ids`. If any scanned loser has $D(x) > D(w)$ (unconditional flip) or if $k$ distinct conditional losers are emitted (forced flip since $w \in A_d$ and $|A_d| \le k$ cannot contain all $k$ losers), the batch collapses to a single terminal record `(t, (), 0, 0, 0, None, None)`. Any active `self.slots[w]` from an earlier checkpoint receives sentinel `-1` via `_advance(w, [-1])` and is then dropped (`self.slots[w] = None`); by Theorem 6's suffix lemma, every earlier checkpoint with fewer than $k$ distinct post-checkpoint labels captures `(-1, t)` (and any checkpoint that already saw $k$ distinct labels is already decided outside $A_d$). Notice for $k = 1$, every nonempty batch is immediately terminal (`size == 1 == k`).

*Shared tail links & interval trimming:* Each winner $w$ maintains `state = (link, spent, prev_ids, prev_width)`, where `link = [None]` is a single mutable tail cell. First appearances create an empty state (no older omission contains $w$). Zero-label events reuse `link`. The next nonempty batch writes one record through `link[0]` and installs a fresh `nxt = [None]`. For a non-terminal conditional batch $L$ (`size < k`) following a non-terminal batch $R$ (`prev_ids[:prev_width]`) for the same winner since the last terminal reset, `_span` marks $R$, trims the longest prefix and suffix of $L$ contained in $R$, and stores `[a, b)` covering every label of $L$ outside $R$ (or `[0, size)` if no $R$ exists). It charges `max(1, b - a)` to `spent` (and to $P_w$). Note `prev_ids` can be retained across a checkpoint because a query starting after a checkpoint always executes `initial=True` and scans its first batch in full.

*Checkpointing:* If `self.slots[w]` is already active, `_advance(w, ids[:size])` updates it with the **full** untrimmed batch (never the trimmed interval). Once `spent >= B`, the record attaches `checkpoint = self.slots[w]` (initializing an empty $k$-slot cache if `None`), sets `nxt = None` to terminate the raw chain, and resets `spent = 0`. (On terminal collapse, `spent = 0` discards partial credit $< B$, so actual checkpoints satisfy $\le \sum_w \lfloor P_w / B \rfloor$.)

*Correctness:* For any omission $d$ and winner $w \in A_d$, `first(d)` marks $A_d$ and walks from the tail captured at $d$. The first nonempty batch (`initial=True`) scans `[0, size)` in full. Reaching any later batch along the chain proves every label of the preceding non-terminal batch $R$ lies in $A_d$ (even across intervening zero-label events for $w$), so checking only `[a, b)` finds an outside label if and only if `[0, size)` contains one. Encountering a terminal record (`size == 0`) or an attached `checkpoint` (verified by Theorem 6's suffix lemma, since the cache saw every full batch strictly after the checkpoint) returns the exact minimum hit time for $w$. Taking the minimum over $w \in A_d$ (breaking early when `t >= best`) is exact at every prefix.

*Complexity:*
- `append`: One tuple `ids` of length $\le k$ is shared across all winners in event $t$. Per winner: loser scan ($\le k$), `_span` ($O(k)$), optional `_advance` ($O(k)$), and at most one checkpoint capture ($O(k)$) give $O(k)$ per winner and **$O(k^2)$ worst case** per append (independent of $B$).
- `first(d)`: For each winner $w \in A_d$, the raw chain stops at the first checkpoint (or terminal/empty tail). Every skipped node advances `spent` by at least `max(1, b - a) >= 1`, so there are $< B$ nodes before the crossing batch, with total raw label checks $< B$ plus $\le k$ for the initial full scan, $\le k$ for the crossing batch, and $\le k$ for the checkpoint. Hence $O(B + k) = O(B)$ per winner and **$O(kB)$ worst case** overall.
- Space: Event tuples `ids` ($\le k$ words each, shared per event), winner arrays, mutable `link` cells, and chain records occupy $O(Tk)$ words total. Each checkpoint and its single active `self.slots[w]` hold $O(k)$ words (no cell references any earlier snapshot). Since each checkpoint consumes $\ge B$ disjoint charge units, total checkpoint/cache space is $O(k \sum_w \lfloor P_w / B \rfloor) \le O(kP/B)$, plus $O(N + H)$ directories. $\square$

**Proposition 8b (Matching $\Omega(kB)$ traversal lower bound and $B=k$ space witness).** *For odd $k \ge 3$ and any $B \in [k, k^2]$, there exists a realizable linear-bonus history (static relevance offsets determined strictly from original counts) on which `BudgetFreqUndo(n, k, H, B)` executes exactly $k \cdot h \cdot \lceil B / h \rceil = \Theta(kB)$ raw label checks in `first(0)` before reaching checkpoints, where $h = (k - 1)/2$. Furthermore, for even $k$ and $B = k$, alternating two disjoint $\approx k/2$-rival halves across a fixed $k$-winner group triggers a fresh checkpoint every two events, yielding $\Theta(Tk^2)$ live space for `QuadraticTimeFreqUndo`.*

**Proof sketch.** Seed event $0$ with $A_0 = \{0, \dots, k-1\}$. For each $w \in A_0$ separately, run $\lceil B / h \rceil$ events in which $w$ wins alongside $k - 1$ strong fillers (original key $3$, decremented key $2$ once count $\ge 1$, or $3$ on first win), $w$ has $(1, 0)$, and conditional losers alternate between two disjoint $h$-element subsets of $A_0 \setminus \{w\}$ with $(0.5, -0.5)$. Because adjacent batches are disjoint, `_span` performs no trimming (`b - a = h`), every batch lies inside $A_0$ so `first(0)` remains `None`, and each winner inspects $h \cdot \lceil B / h \rceil$ raw labels before checkpointing (`src/stress_freq_undo_budget.py`: at $k=65$, `6,240` checks at $B=k$ and `276,640` at $B=k^2$). A final zero-count rival triggers the checkpoint. $\square$

*Scope:* Proposition 8b lower-bounds this specific traversal; it does not rule out a different data structure achieving unconditional $O(Tk)$ space with $O(k^2)$ `append` and $O(k^2)$ `first(d)` simultaneously (that question remains open).

*Scope:* Proposition 8b lower-bounds this specific traversal; it does not rule out a different data structure achieving unconditional $O(Tk)$ space with $O(k^2)$ `append` and $O(k^2)$ `first(d)` simultaneously (that question remains open).

---

## 6g. Theorem 9 (Identical-State Order Sensitivity) & Theorem 10 (Algorithm-Independent $\Omega(T)$-Bit Lower Bound)

*Provenance:* Integrated from the independent construction preserved in `docs/ORDER_EFFECT_PROOF.md` (`OrderEffect.zip`, 25 December 2026) and implemented in `src/order_effect*.py`.

**Construction (Fixed Unit Cosine Vectors, $k=2$, $f(c)=0.1\ln(1+c)$).** Let documents $w, x, y$ be the first three standard basis vectors of $\mathbb{R}^4$ (all three present on every read). Define unit queries by appending $\sqrt{1 - \|v\|^2}$ to:
- $A = (0.1\ln(3/2),\, 0,\, 0.50)$ (intended winners: $y, w$)
- $B = (0,\, 0.50,\, 0.45)$ (intended winners: $x, y$)
- $C = (0.40,\, 0.50,\, 0)$ (intended winners: $w, x$)
- Held-out probe $D = (0.1\ln(13/6),\, 0,\, 0.50)$

Each triple has squared norm $< 1$ ($0.2516, 0.4525, 0.41, 0.2560$), so all four are exact unit vectors in $\mathbb{R}^4$ whose cosine similarities equal the listed entries. For any integer $r \ge 1$ and any partition $g_1, \dots, g_m$ of $r$ into positive integers, form the history of length $T = 7r + 1$:
$$\underbrace{(CCB)^r C}_{\text{common prefix, length } 3r+1} \;\Vert\; \prod_{j=1}^m A^{g_j} C^{g_j} B^{2g_j}.$$

**Theorem 9 (Identical-State Order Sensitivity).** *Every partition $g_1, \dots, g_m$ of $r \ge 1$ produces the exact same query histogram, original per-query winner sets, prefix up to and including the first $A$ (index $3r+1$), and final counts $(4r+1, 6r+1, 4r)$. Precisely the first $A$ of each block emits one conditional label $x$ on $w$ ($m$ conditional events, $0$ forced events, $\lfloor m/4 \rfloor$ checkpoints for `BudgetFreqUndo` with $B=4$). Deleting any $A$ in block $j$ changes exactly the $A$ reads in all subsequent blocks ($u = \sum_{\ell>j} g_\ell$ changes), leaves exact final counts $(4r-u, 6r+1+u, 4r-1)$, leaves oracle local repair of $(w, y)$ short on $x$ by $u$, and causes no change for any deleted $B$ or $C$. For $g=1$ (interleaved) vs $g=r$ (grouped) and $r \ge 7$, omitting the identical first $A$ gives `yx` (exact) vs `yw` (local) on held-out query $D$ at $g=1$, and `yw` vs `yw` at $g=r$.*

**Proof (with audit clarifications).**  
*Prefix induction:* Before prefix triplet $j \ge 0$, the counts are **`(2j, 3j, j)`** *(correcting the `(2j, 2j, j)` typo in the standalone note; each `CCB` adds `(2, 3, 1)`)*. Even after decrementing one winner by $1$ (clamped at $0$), the outsider-to-winner count-plus-one ratio on $C$ is $\le (j+1)/\max(1, 2j) \le 1 < 5$ and on $B$ (from $(2j+2, 3j+2, j)$) is $\le (2j+3)/\max(1, j) \le 5$ (and vs $x$: $(2j+3)/(3j+2) \le 1.5 < 5$). Since $0.1\ln 5 \approx 0.1609 < 0.40 < 0.45$, all prefix winners (and the trailing $C$, reaching $(2r+1, 3r+1, r)$) stay intact even under one omission.

*Suffix spread bound (covers full $u$-flip cascades):* Throughout the suffix, under either the original trace, any single omission, or the entire resulting cascade of $u \le r$ flips ($x$ gaining and $w$ losing $u$ increments), we maintain $c_y \ge r - 1$, $c_w \ge r$, and $c_x \le 7r + 1$. Thus $(c_{\max} + 1)/(c_{\min} + 1) \le (7r + 2)/r \le 9$ for all $r \ge 1$ (no division by zero at $r=1$). Since $0.1\ln 9 \approx 0.2197 < 0.40 < 0.45 < 0.4595$, every $B$ and $C$ winner and $y$'s win on $A$ remain invariant across all suffix states.

*Block-start conditional inequality:* Put $q = r + \sum_{\ell<j} g_\ell$, giving $(c_w, c_x) = (2q+1, 3q+1)$. Exponentiating $\text{score}/0.1$ yields the strict chain
$$D(x) = 3q + 1 \;<\; D(w) = 3q + 1.5 \;<\; K(x) = 3q + 2 \;<\; K(w) = 3q + 3.$$
Thus only the first $A$ of each block emits conditional label $x$ on $w$. Subsequent $A$ reads in the same block ($s \ge 1$) have $D(w) = 3q + 1.5 + 1.5s \ge 3q + 3 > K(x)$, remaining safe even after omitting an earlier $A$ (including $s=0$, where $K_{\mathrm{cf}}(w) = 3q+3 > 3q+2$). Restoring the block's $(+g, +g, 0) + (0, +2g, +2g) + (+g, 0, +g) = (+2g, +3g, +3g)$ preserves the induction. Deleting an $A$ in block $j$ lowers $w$ by $1$ entering block $j+1$, giving $K_{\mathrm{cf}}(w) = 3q'+1.5 < 3q'+2 = K(x)$ and flipping every subsequent $A$. On held-out query $D$ at $g=1$ ($d = 3r+1$), exact counts $(3r+1, 7r, 4r-1)$ vs local repair $(3r+1, 6r+1, 4r-1)$ put $\exp(D(w)/0.1) = (13/6)(3r+2) = 6.5r + 13/3$ strictly between $6r+2$ and $7r+1$ for all $r > 20/3$, i.e., $r \ge 7$. On uniform random omissions with equal $g$, `RawRows` performs $\ge (2r+1)(r/g)$ link checks ($\Theta(1 + r/g)$ mean work), whereas `BudgetFreqUndo` ($k=2, B=4$) stays $O(1)$ per cut lookup. $\square$

**Theorem 10 (Algorithm-Independent $\Omega(T)$-Bit Lower Bound).** *Any deterministic exact system with no access to the original history after preprocessing must retain $\Omega(T)$ bits of history-dependent information in the worst case to answer either exact single-read first-change queries or exact counterfactual $x$-counts after a specified omission, even with $3$ fixed documents and $3$ fixed unit cosine queries.*

**Proof.** Set $r = 2m$ and $T = 14m + 1$. Append $m$ independent 8-event suffix modules after $(CCB)^r C$: encode bit `0` as `ACBBACBB` (parts `1, 1`) and bit `1` as `AACCBBBB` (part `2`). All $2^m$ histories share the identical prefix, document set, query vectors, query histogram, and final counts $(4r+1, 6r+1, 4r)$. For module $j \in \{0, \dots, m-1\}$ at index $d_j = 3r + 1 + 8j$ (always query $A$), Theorem 9 gives:
- `first(d_j)` equals $d_j + 4$ for bit `0`, and $d_j + 8$ (or `None` when $j = m-1$) for bit `1`.
- Exact counterfactual count of $x$ equals $6r + 1 + r - 2j - 1 - \mathrm{bit}_j$.

Either answer vector uniquely decodes all $m$ bits. By the pigeonhole principle, at least $2^m$ distinct retained states are required, hence at least $m = (T - 1)/14 = \Omega(T)$ bits in the worst case. Padding with at most $13$ trailing $C$ reads extends the bound to all sufficiently large $T$. $\square$

*Scope:* Theorem 10 lower-bounds **total** retained history-dependent bits (including any logs or indexes) with no external trace access; it is in bits, not words, and does not resolve whether unconditional $O(Tk)$ word space can coexist with deterministic $O(k^2)$ `append` and `first(d)`. For the fixed cyclic construction, strict score perturbation tolerance narrows as $0.1\ln(1 \pm 0.5/(6r - 1.5))$ ($\approx \pm 5.83 \times 10^{-7}$ at $r=14,285$).

*Scope:* Theorem 10 lower-bounds **total** retained history-dependent bits (including any logs or indexes) with no external trace access; it is in bits, not words, and does not resolve whether unconditional $O(Tk)$ word space can coexist with deterministic $O(k^2)$ `append` and `first(d)`. For the fixed cyclic construction, strict score perturbation tolerance narrows as $0.1\ln(1 \pm 0.5/(6r - 1.5))$ ($\approx \pm 5.83 \times 10^{-7}$ at $r=14,285$).

---

## 6h. Theorem 11 (Single Adjacent Swap, Constant Margin), Theorem 12 ($\ell_1$ Noncontraction), and Exact Swap/Pair Criteria

*Provenance:* Integrated verbatim from the independent proofs preserved in `docs/SWAP_AUDIT_PROOF.md` (`SwapAudit.zip`, 25 December 2026) and implemented in `src/balanced_swap.py`, `src/swap_audit.py`, `src/swap_schedule.py`, `src/pair_search.py`, and `src/verify_swap_audit.py`.

**Theorem 11 (One Adjacent Swap, Length-Independent Margin).** *Let documents $x, y, z$ be the first three standard basis vectors of $\mathbb{R}^4$, $k = 2$, zero initial counts, bonus $f(c) = 0.1\ln(1+c)$, and let $v = 0.05\ln 2 \approx 0.034657$. Complete unit queries $A = (0, v, 0.4, \sqrt{1 - v^2 - 0.16})$ and $B = (v, 0, 0.4, \sqrt{1 - v^2 - 0.16})$. For any $T \ge 3$ and any suffix $S \in \{A, B\}^{T-3}$, the two histories*
$$\mathrm{Left} = B\, A\, B\, S \qquad\text{and}\qquad \mathrm{Right} = B\, B\, A\, S$$
*(differing by a **single adjacent swap** at positions $1, 2$) share the exact same query multiset, initial event, entire original winner-set sequence ($X = \{x, z\}$ throughout), entire original count trajectory, and final counts $(T, 0, T)$. Omitting index $0$ flips **all $T-1$** retained reads in `Left` to $Y = \{y, z\}$ (final $(0, T-1, T-1)$; oracle local repair of $x, z$ leaves $(0, 0, T-1)$, short by $T-1$ on untouched $y$; held-out probe $B$ returns $X$ locally vs $Y$ exactly) and changes **$0$** reads in `Right` (final $(T-1, 0, T-1)$). Every cutoff margin is at least $v$ **independently of $T$**, surviving all independent static-score perturbations $|\varepsilon| < v/2$ (including $\varepsilon = 0.017$).*

**Proof.** On the first read, $B$ picks $X$ and $A$ picks $Y$. Once $X$ has won $s \ge 1$ times, $(c_x, c_y, c_z) = (s, 0, s)$, giving $x$ and $z$ a count bonus of $0.1\ln(1+s) \ge 0.1\ln 2 = 2v$. Even query $A$ then ranks $x$ ahead of $y$ by at least $2v - v = v$ (and $z$ ahead of $y$ by $\ge 0.4 + v$). By symmetry, once $Y$ wins once, $Y$ wins every continuation in $\{A, B\}^*$. Perturbing each static score by $|\varepsilon| < v/2$ preserves strict gaps $\ge v - 2\varepsilon > 0$ (at $\varepsilon = 0.017$, $v - 0.034 \approx 0.000657 > 0$). On `Left`, index $1$ is the **first divergence** after omitting index $0$ (not the only changed read; all $T-1$ retained reads change), and it triggers unconditionally since $y$ has count $0$, so `BudgetFreqUndo` creates **$0$ checkpoints** — separating cascade length from cut-lookup cost. $\square$

*Scope:* Maximal $T-1$ cascade relies on deleting the distinguished first read (probability $1/T$ under uniform deletion on `Left`); Theorem 11 proves length-independent worst-case sensitivity, not average traffic prevalence.

**Theorem 12 ($\ell_1$ Noncontraction of Cumulative-Frequency Updates).** *Let $F_q(c) = c + \mathbf{1}_{W_q(c)}$ for a fixed event $q$ (fixed candidate pool, fixed base scores, fixed total tie order, coordinate-local nondecreasing count bonus $f$, unit winner increments). For every pair of nonnegative integer count vectors $c, d$, let $m = |W_q(c) \setminus W_q(d)| = |W_q(d) \setminus W_q(c)|$ and let $r = |\{i \in W_q(c) \setminus W_q(d) : c_i < d_i\}| + |\{j \in W_q(d) \setminus W_q(c) : d_j < c_j\}|$ be the number of unmatched-winner increments that strictly reduce an existing coordinate difference. Then*
$$\|F_q(c) - F_q(d)\|_1 - \|c - d\|_1 \;=\; 2(m - r) \;\ge\; 0.$$
*Hence every common suffix preserves any strictly positive $\ell_1$ gap, and endpoint equality after a common suffix holds iff equality held before it.*

**Proof (corrected exact identity, including zero-difference coordinates).** Coordinates in $W_q(c) \cap W_q(d)$ and outside $W_q(c) \cup W_q(d)$ have unchanged differences. Among the $2m$ unmatched-winner increments ($m$ in $W_q(c) \setminus W_q(d)$ applied to $c$, and $m$ in $W_q(d) \setminus W_q(c)$ applied to $d$), each of the $r$ increments that moves a strictly smaller coordinate closer to the larger decreases that coordinate's absolute difference by $1$; each of the remaining $2m - r$ increments (including **zero-difference equality coordinates** $c_i = d_i$ or $d_j = c_j$, which move from $0$ to $1$) increases that coordinate's absolute difference by $1$. Summing gives $\Delta \ell_1 = (2m - r) - r = 2(m - r)$.

To prove $r \le m$, pair $W_q(c) \setminus W_q(d)$ and $W_q(d) \setminus W_q(c)$ arbitrarily into $m$ disjoint pairs $(i, j)$. We cannot have both $c_i \le d_i$ and $c_j \ge d_j$, because monotonicity of $f$ would give $\mathrm{key}_d(i) \ge \mathrm{key}_c(i) > \mathrm{key}_c(j) \ge \mathrm{key}_d(j)$ under the strict total tie order, contradicting $j \in W_q(d), i \notin W_q(d)$. In particular, we cannot have both $c_i < d_i$ and $d_j < c_j$, so each pair contributes at most $1$ to $r$. Therefore $r \le m$ and $\Delta \ell_1 = 2(m - r) \ge 0$. $\square$

*(Correction note: the earlier proof erroneously stated that $c_i = d_i$ or $c_j = d_j$ decreases $|c_z - d_z|$ by $1$; zero-difference unmatched increments actually increase it by $1$. The exact identity $\Delta \ell_1 = 2(m - r)$ was verified across `734,832` finite transitions in `src/check_phase8_bound.py`, including `99,120` one-pair equality cases growing by `2`, `0` mismatches. Also, because $m \le \max(|\{i : c_i > d_i\}|, |\{j : c_j < d_j\}|)$, conditional on initial post-swap gap $G_0 = 2$ at `t=15, T=512, k=2`, the first suffix event adds at most `2` and each of the remaining `494` events adds at most `4`, giving the sharp attainable ceiling $G_{\mathrm{final}} \le 2 + 2 + 494 \cdot 4 = 1,980$, attained by `src/check_phase8_bound.py`.)*

*Scope:* Does not extend directly to overwrite-reset (`ReadUndo`), state-dependent candidate generation, or feedback-altered queries, nor does it assert monotonicity of local-repair error or downstream LLM answers.

**Corollary 2 (Exact Local Adjacent-Swap Test).** *Let $X = W_a(c)$, $Y = W_b(c)$, $Y' = W_b(c + \mathbf{1}_X)$, and $X' = W_a(c + \mathbf{1}_Y)$. Then $c + \mathbf{1}_X + \mathbf{1}_{Y'} = c + \mathbf{1}_Y + \mathbf{1}_{X'}$ iff $Y' = Y$ and $X' = X$. Combined with Theorem 12, for any deletion $d < t$, a clean swap gap of $0$ and a deleted swap gap $> 0$ immediately after $(t, t+1)$ are **necessary and sufficient** for identical original final counts and strictly distinct deleted final counts.*

**Proof.** Only coordinates in $X$ increase between $c$ and $c + \mathbf{1}_X$, so $Y' \setminus Y \subseteq X \setminus Y$; symmetrically $X' \setminus X \subseteq Y \setminus X$. Endpoint equality implies $\mathbf{1}_{Y'} - \mathbf{1}_Y = \mathbf{1}_{X'} - \mathbf{1}_X$. Since their positive supports are disjoint, both positive supports are empty, and equal cardinality forces $Y' = Y$ and $X' = X$. $\square$

**Proposition 13 (Directed & Mutual Query-Pair Criterion on Unmodified Scores).** *For common candidate pools, zero initial counts, $f(c) = w\ln(1+c)$ ($h = w\ln 2$), and distinct static top-$k$ sets $X$ (for $B$) and $Y$ (for $A$), if $\min_{i \in X} s_A(i) + h > \max_{j \notin X} s_A(j)$, then `Left = B A B A^{T-3}` and `Right = B B A A^{T-3}` end at identical original counts, while omitting index $0$ leaves post-omission $\ell_1$ gap $2((T-2)|Y \setminus X| + |Z \setminus X|)$ (where $Z$ is $B$'s winners after $Y$) and oracle local-repair error half that amount. When the reverse inequality also holds (mutual pair), every continuation in $\{A, B\}^{T-3}$ yields $\ell_1$ gap $2|Y \setminus X|(T-1)$ and local-repair error $|Y \setminus X|(T-1)$.*

**Proof.** The directed inequality guarantees that $A$ returns $X$ once every member of $X$ has count $\ge 1$ and every outsider has count $0$. Further $X$ wins only increase that advantage (preserving $X$ on both $A$ and $B$). Both clean histories and the deleted `Right` history therefore select $X$ throughout. In the deleted `Left` history, the first retained $A$ selects $Y$, then $B$ selects some $Z$; thereafter every member of $Y$ has count $\ge 1$ and every outsider has count $\le 1$, so every remaining $A$ selects $Y$ (since $A$'s static top-$k$ is $Y$). Total mass outside $X$ is $(T-2)|Y \setminus X| + |Z \setminus X|$, which equals oracle local-repair error after restoring $X$; the $\ell_1$ gap vs `Right` is twice that amount (equal total mass, `Right` holding $T-1$ on every $x \in X$). Under mutuality, $Z = Y$ and every continuation over $\{A, B\}$ preserves the initial pair in both histories. Re-querying repeated probe $B$ on the exact `Left` state yields $Y$ (by mutuality), whereas oracle local repair boosts only $X \cap Y$ and yields $X$. $\square$

---

## 6i. Bounded Frequency Bonuses (`CapIndex`, Quality Certificate & Matching $\Omega(N\log T)$-Bit Bound)

*Provenance:* Integrated from the independent proofs preserved in `docs/PHASE10_PROPOSITIONS.md` (`Phase9Review.zip`, 25 December 2026) and implemented in `src/cap_index.py`, `src/cap_quality.py`, `src/capped_swap.py`, and `src/check_cap_*.py`.

Assume a nondecreasing bonus $f(c)$ that reaches a permanent plateau $f(c) = f(h) = C$ for all $c \ge h$ (e.g., $f(c) = \min(w\ln(1+c), C)$), with raw counts kept intact even after saturation and fixed candidate pools / total tie order.

**Proposition 14 (Bounded-Bonus Quality Certificate & High-Quality Cascade).** *When every candidate's additive bonus lies in $[0, C]$, let $L(q)$ be binary `Hit@k` after boosting **only non-gold** candidates by $C$, and let $U(q)$ be binary `Hit@k` after boosting **only gold** candidates by $C$. Then for every reachable state $c$, $L(q) \le \mathrm{Hit}_c(q) \le U(q)$, and $\mathrm{mean}(U - L)$ upper-bounds the fraction of probes whose hit status can differ between any two states. Moreover, a dense $k$-th vs $(k+1)$-st gap strictly above $C$ certifies winner-set invariance across all $[0, C]^N$ states. On the synthetic construction of `src/capped_swap.py` ($C = 0.04$, $w \in \{0.02, 0.10\}$, $T = 100,000$, $100$ frozen probes), both deleted histories retain `98%` `Hit@2` (`L=96%`, `U=100%`) while all `99,999` retained `Left` reads and all `100/100` unseen top-2 sets differ (`4` gold hit flips: `2` gains, `2` losses).*

**Theorem 15 (Saturation Bound & `CapIndex`).** *Write $W_t$ for the original winners, $c_t$ for pre-event raw counts, $D_t = \{i \in W_t : c_t(i) < h\}$, and $M = \sum_t |D_t| = \sum_i \min(c_{\mathrm{final}}(i), h) \le \min(Tk, Nh)$.*
1. *If $D_d = \emptyset$, deleting event $d$ leaves every subsequent ranking and winner set identical (at event $d+1$, every $i \in W_d$ has $c_{d+1}(i) - 1 \ge h$, so its bonus stays $f(h)$; induction preserves all later winners). Thus at most $M$ omissions can ever cause a winner-set change (uniform probability $\le \min(1, M/T)$), and the order $h(N - k)$ is tight.*
2. *`CapIndex` (`src/cap_index.py`) posts each event $d$ only to documents $w \in D_d$ (sharing one `frozenset` $D_d$), scans $w$'s postings at event $t$ only when $1 \le c_t(w) \le h$ and decrementing $w$ drops it below the leading original loser, and reranks using the original top-$2k$ shortlist. Because $|W_t \cup L_t| = 2k$ and $|D_d| \le k$, at least $2k - |D_d| \ge k$ candidates inside the original top-$2k$ are **unaffected** by omitting $d$; any candidate outside the original top-$2k$ cannot outrank any unaffected candidate and therefore remains behind at least $k$ unaffected candidates, so it can never enter the top-$k$. Total posting visits satisfy $\le Nh(h+1)/2$, storage is **$O(N + M) = O(N + \min(Tk, Nh))$ words** (bounded independently of $T$ for fixed $N, h$), expected work is $O(Tk + Nkh^2)$ with precomputed top-$2k$ rows, and lookup is expected $O(1)$.*

**Theorem 16 (Matching $\Omega(N \log T)$-Bit Lower Bound for Fixed Saturation Threshold).** *For $m \ge 2$, $L \ge m$, $h \ge 1$, $N = 2m + 2$, $T = m + hL$, $k = 2$, and strictly increasing bonus steps $f(j) = 0.04\ln(1+j)/\ln(1+h)$ capped at $h$, there exist $(L!/(L-m)!)^h$ unit-cosine histories sharing identical final counts and query multisets whose exact single-omission first-change answers decode the entire assignment. Hence any deterministic exact system without post-preprocessing trace access requires at least $h\log_2(L!/(L-m)!)$ bits; for fixed $h$ and $L = \Theta(T/h)$, this is $\Omega(N\log T)$ bits, matching `CapIndex`'s $O(N)$ word storage ($\Theta(\log T)$-bit words) on this family.*

**Proof sketch.** Use basis documents $x_i, y_i$ ($i=1,\dots,m$), anchor $z$, and dummy $u$. Seed $m$ events picking $\{z, x_i\}$. In each round $j = 1,\dots,h$, place $m$ labeled queries (scoring $x_i=0.10$, $y_i=0.10+(f(j-1)+f(j))/2$, $z=0.40$) into distinct slots of a block of length $L$ padded with dummy queries ($u=0.20$). Clean runs always pick $\{z, x_i\}$; omitting the seed reveals round-1 slot $p_{i,1}$, omitting $p_{i,1}$ reveals $p_{i,2}$, and so on inductively across all $h$ rounds and $m$ pairs. $\square$

---

## 7. Empirical Verification Summary

### Core Suite (Frozen Phase 1, Unchanged)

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

**Core suite totals (verified by script):** exact algorithms = **`55,068`** checks, `0` mismatches; including the broken overwrite-reset baseline (`6,048`, `184` silently missed flips) = **`61,116`** total checks.

### Phase 2 Addendum: Offline `FreqUndo-Reverse` (Kept Separate)

| Result | Script | Checks | Mismatches |
|---|---|---:|---:|
| Theorem 4 exhaustive 3-doc tied (`k=2, T=5`, dense + compact) | `src/verify_freq_undo_reverse.py` | 38,880 | 0 |
| Theorem 4 random sparse (6 bonus fns, `k in {1,2,4,8,16}`) | `src/verify_freq_undo_reverse.py` | 36,000 | 0 |
| Block worst case (`T=9..2,400`, vs actual `eval_freq_undo.py` & brute force) | `src/eval_freq_undo_reverse.py` | 243 | 0 |
| Real `BEIR` x 3 embeddings (index + final state vs brute force) | `src/eval_freq_undo_reverse.py` | 7,620 | 0 |
| Real `LoCoMo` & `LongMemEval` (index + final state vs brute force) | `src/eval_freq_undo_reverse.py` | 1,520 | 0 |
| Sparse high-$N$ (`N=100,000, T=1,000, k=4`, sampled brute force) | `src/eval_freq_undo_reverse.py` | 40 | 0 |
| Real-corpus $k$ sweep (`SciFact`/`NFCorpus`, `k in {1,2,4,8,16}`) | `src/eval_freq_undo_reverse.py` | 7,650 | 0 |

**Addendum totals (verified by script):** `74,880` exhaustive/random checks + `17,073` brute-force checks against actual `src/eval_freq_undo.py` = **`91,953`** checks, `0` mismatches. (Original prototype verification output is preserved separately in `results/frequndo_reverse_astra_verification.txt`.)

### Phase 3 Addendum: Online `FreqUndo-Online` & Controlled 3-Way Re-Benchmark (Kept Separate)

| Result | Script | Checks | Mismatches |
|---|---|---:|---:|
| Theorem 5 exhaustive 3-doc tied (`k=2, T=5`) | `src/verify_freq_undo_online.py` | 38,880 | 0 |
| Theorem 5 random sparse (6 bonus fns, `k in {1,2,4,8,16}`) | `src/verify_freq_undo_online.py` | 21,600 | 0 |
| Theorem 5 adversarial fuzzer (LRU eviction, plateaus, ties, prefix checks) | `src/verify_freq_undo_online.py` | 22,564 | 0 |
| Controlled 3-way block worst case (`T=9..2,400`, vs actual `eval_freq_undo.py`) | `src/eval_freq_undo_online.py` | 243 | 0 |
| Real `BEIR` x 3 embeddings (index + final state vs brute force) | `src/eval_freq_undo_online.py` | 7,620 | 0 |
| Real `LoCoMo` & `LongMemEval` (index + final state vs brute force) | `src/eval_freq_undo_online.py` | 1,520 | 0 |
| Real-corpus $k$ sweep (`SciFact`/`NFCorpus`, `k in {1,2,4,8,16}`) | `src/eval_freq_undo_online.py` | 7,650 | 0 |

**Phase 3 totals (verified by script):** `83,044` verification/fuzz checks + `17,033` brute-force checks = **`100,077`** checks, `0` mismatches (`max visits / [T(k(k-1)+1)] = 0.433` on random/adversarial fuzzing). Separate **tightness validation** (`src/eval_freq_undo_online_tightness.py`, Proposition 5b): **`3,565`** `linear` + **`3,565`** `log1p` = **`7,130`** brute-force first-change comparisons, `0` mismatches, hitting **`98.12%–99.61%`** (`linear`) and **`96.79%–99.81%`** (`log1p`) of `T(k(k-1)+1)` at $r=512$. (Original standalone verification output is preserved separately in `results/frequndo_online_astra_results.txt`.)

### Phase 4 Addendum: Online `FreqUndo-Lazy` & Controlled 4-Way Benchmark (Kept Separate)

| Result | Script | Checks | Mismatches |
|---|---|---:|---:|
| Slot-cache suffix invariant (`k=1,2,3`) | `src/verify_freq_undo_lazy.py` | 290,909 | 0 |
| Theorem 6 exhaustive tied prefix queries (`k=2, T=5`) | `src/verify_freq_undo_lazy.py` | 116,640 | 0 |
| Theorem 6 random prefix queries (6 bonus fns, `k in {1,2,4,8,16}`) | `src/verify_freq_undo_lazy.py` | 270,000 | 0 |
| Theorem 6 tightness final queries (`linear` + `log1p`) | `src/verify_freq_undo_lazy.py` | 7,130 | 0 |
| 4-way benchmark (`block`, `BEIR` x 3, `LoCoMo`/`LongMemEval`, `k` sweep) | `src/eval_freq_undo_4way.py` | 16,826 | 0 |

**Phase 4 totals (verified by script):** `684,679` standalone/slot/prefix/tightness checks + `16,826` 4-way brute-force checks = **`701,505`** checks, `0` mismatches (plus `r=100,000` simultaneous-flip spike: `4` pending cells, `1` filled, `100,000` answers updated). (Original preserved captures: `results/frequndo_lazy_astra_results.txt`, `results/frequndo_lazy_astra_visits.txt`.)

### Phase 5 Addendum: Online `FreqUndo-Archive` & Controlled 5-Way Benchmark (Kept Separate)

| Result | Script | Checks | Mismatches |
|---|---|---:|---:|
| Theorem 7 tied prefix queries | `src/verify_freq_undo_archive.py` | 116,640 | 0 |
| Theorem 7 random prefix queries | `src/verify_freq_undo_archive.py` | 270,000 | 0 |
| Theorem 7 long prefix queries | `src/verify_freq_undo_archive.py` | 118,834 | 0 |
| Theorem 7 tightness final queries (`linear` + `log1p`) | `src/verify_freq_undo_archive.py` | 7,130 | 0 |
| Direct one-step reranking prefix stress test | `src/stress_freq_undo_archive.py` | 214,944 | 0 |
| 5-way real-corpus brute-force checks (`BEIR` x 3 + `LoCoMo`/`LongMemEval` + `k` sweep) | `src/eval_freq_undo_5way.py` | 3,502 | 0 |

**Phase 5 totals (verified by script):** `512,604` full-replay checks + `214,944` reranking stress checks + `3,502` real-corpus brute-force spot checks = **`731,050`** checks, `0` mismatches (plus `r=100, 2,000, 100,000` spikes: `4` pending cells, `1` filled, and exact 5-way agreement across `churn_sweep` and `block_worstcase`). (Original preserved captures: `results/frequndo_archive_astra_results.txt`, `results/frequndo_archive_astra_stress.txt`, `results/frequndo_archive_astra_bench.txt`.)

### Phase 6 Addendum: Online `FreqUndo-Budget` & Controlled 7-Way Real-Corpus Benchmark (Kept Separate)

| Result | Script | Checks | Mismatches |
|---|---|---:|---:|
| Theorem 8 tied prefix queries (per endpoint; run on both $B=k^2$ and $B=k$) | `src/verify_freq_undo_budget.py` | 116,640 | 0 |
| Theorem 8 random prefix queries (per endpoint) | `src/verify_freq_undo_budget.py` | 270,000 | 0 |
| Theorem 8 long prefix queries (per endpoint) | `src/verify_freq_undo_budget.py` | 118,834 | 0 |
| Theorem 8 tightness final queries (`linear` + `log1p`, per endpoint) | `src/verify_freq_undo_budget.py` | 7,130 | 0 |
| Direct one-step reranking stress (`71,648` each across $B \in \{k^2, 2k, k\}$) | `src/stress_phase6_split.py` | 214,944 | 0 |
| Prop 8b matching query adversary ($k \in \{5,9,17,33,65\}$, both endpoints) | `src/stress_freq_undo_budget.py` | 10 traces (`30..276,640` checks) | exact $k h \lceil B/h \rceil$ |
| 7-way real-corpus brute-force checks (BEIR x 3 + Conv + $k$-sweep + `T=1,000` probe) | `src/eval_freq_undo_7way.py` | 5,500 | 0 |

**Phase 6 totals (corrected per `src/stress_phase6_split.py`):** `512,604` full-replay checks **per endpoint** + `71,648` reranking stress checks **per endpoint** = **`584,252` standalone checks per endpoint** (or **`589,752` per endpoint** including the `5,500` real-corpus brute-force spot checks covering both endpoints). Aggregate total across both endpoints and all three stress budgets: `2 * 512,604 + 3 * 71,648 + 5,500` = **`1,245,652`**, `0` mismatches. *(Note: the earlier draft listed `733,048` per-endpoint by counting all three stress settings `214,944` against one endpoint; traces are reused across checks, not independent samples.)* (Original preserved captures: `results/frequndo_budget_astra_results.txt`, `results/frequndo_budget_astra_stress.txt`, `results/frequndo_budget_astra_bench.txt`.)

### Phase 6b Addendum: Checkpoint Ablation Controls (`NoCheckpoint`, `RawRows`) & `T=10k-100k` Audit (Kept Separate)

| Result | Script | Checks | Mismatches |
|---|---|---:|---:|
| `RawRows` & `NoCheckpoint` full-replay + spike checks (each) | `src/verify_phase6_audit.py` | 512,604 | 0 |
| `RawRows` & `NoCheckpoint` direct one-step reranking stress (each) | `src/stress_phase6_split.py` | 71,648 | 0 |
| Real-corpus ablation brute-force spot checks (stream 0, up to 32/cell) | `src/eval_phase6_audit.py` | 558 | 0 |

**Phase 6b totals:** `584,252` standalone checks **for each control** (`RawRows` and `NoCheckpoint`), plus `558` real-corpus brute-force spot checks (with exact 6-way agreement across all `40` real-corpus cells, `T=96..100,000`, and `4` repeated-rival synthetic cells), `0` mismatches. (Preserved captures: `results/phase6_audit_astra_*.txt`.)

### Phase 7 Addendum: Order Sensitivity & Algorithm-Independent $\Omega(T)$-Bit Lower Bound (Kept Separate)

| Result | Script | Checks | Mismatches |
|---|---|---:|---:|
| Theorem 9 full-replay omission cases (3 methods: `Budget`, `NoCheckpoint`, `RawRows`) | `src/order_effect.py` | 6,776 / method | 0 |
| Theorem 9 full counterfactual trajectory replays + `D` probe | `src/order_effect_cascade.py` | 10,931 | 0 |
| Theorem 10 exhaustive bit-string distinguishability (`m=1..8`, `T=15..113`) | `src/order_effect_distinguish.py` | 510 histories ($2^1+\dots+2^8$) | 0 |
| Shuffle (`32` seeds), `delta` sweep, `float32`/`float64` margin checks | `src/order_effect_sensitivity.py` | 32 shuffles + 9 deltas | 0 non-strict gaps |
| Burst-size timing sweep (`T=28,673` & `99,996`, `g=1..r`) | `src/order_effect_dose.py` | 9 configs | 0 |
| Real-corpus order sensitivity (`BEIR`, `LoCoMo`, `LongMemEval`, untouched cosine scores) | `src/eval_real_order_sensitivity.py` | 28 cells x (G, I, 20 shuffles) | 0 |

*(Preserved captures: `results/order_effect_astra_*.txt`. Real-corpus outputs: `results/real_order_sensitivity_results.json`.)*

### Phase 8 Addendum: Single-Swap Constant-Margin Construction, $\ell_1$ Noncontraction & Real-Corpus Collision Search (Kept Separate)

| Result | Script | Checks | Mismatches |
|---|---|---:|---:|
| Theorem 11 perturbation corners (`±0.017`, `T=100`) & traces up to `T=100,000` | `src/balanced_swap.py` | 64 corners + 4 lengths (`3` indexers) | 0 |
| Theorem 12 finite $\ell_1$ noncontraction transitions | `src/verify_swap_audit.py` | 144,342 | 0 |
| Corollary 2 two-event swap equivalences | `src/verify_swap_audit.py` | 176,418 | 0 |
| Full suffix swap/omission replays (`15,504` matched, `447` witnesses) | `src/verify_swap_audit.py` | 16,500 | 0 |
| Proposition 13 directed synthetic query pairs (`5,606` replayed hits) | `src/verify_swap_audit.py` | 13,920 | 0 |
| Real-corpus Priority 1 swap audit (`76` schedules, full `[Q, N]` float64 pools) | `src/eval_real_swap_audit.py` | `782` witnesses (`42/76` cells) | 0 |
| Real-corpus Priority 2 pair search (`16` cells, 4 full `[Q, N]` matrices) | `src/eval_real_swap_audit.py` | `609,171` strict / `128,869` mutual | 0 |

*(Preserved captures: `results/swap_audit_astra_*.txt`. Real-corpus outputs: `results/real_swap_audit_results.json`.)*

### Phase 9 Addendum: Theorem 12 Correction, Downstream Unseen-Query Cascades & Per-Conversation Isolation (Kept Separate)

| Result | Script | Checks | Mismatches |
|---|---|---:|---:|
| Theorem 12 exact identity $\Delta\ell_1 = 2(m - r)$ (`99,120` eq. cases) + sharp `1,980` witness | `src/check_phase8_bound.py` | 734,832 | 0 |
| Full replay witness audit (`1,980` sharp + `T=10` two-query) | `src/test_phase8_audit.py` | 2 traces | 0 |
| Real swap-witness full counterfactual trajectories & unseen queries | `src/eval_phase9_downstream.py` | `9` witnesses (incl. `4` WOR) | 0 |
| Strict per-conversation `LoCoMo` isolation (`10/10` conversations, `k=2, 4`) | `src/eval_phase9_downstream.py` | `376` (`k=4`) / `383` (`k=2`) witnesses | 0 |
| Local `Qwen2.5-1.5B-Instruct` unseen-query LLM check | `src/eval_phase9_downstream.py` | `36` unseen displaced queries | 0 errors |

*(Outputs: `results/phase9_downstream_results.json`.)*

### Phase 10 Addendum: Bounded Frequency Bonuses (`CapIndex`, Quality Certificate & Matching $\Omega(N\log T)$-Bit Bound)

| Result | Script | Checks | Mismatches |
|---|---|---:|---:|
| Theorem 15 exhaustive `CapIndex` omissions | `src/check_cap_index.py` | 41,472 | 0 |
| Theorem 15 random `CapIndex` omissions | `src/check_cap_index.py` | 13,997 | 0 |
| Theorem 15 `h(N-k)` tightness constructions | `src/check_cap_index.py` | 12 | 0 |
| Theorem 16 decoded schedules (same clean endpoint) | `src/check_cap_positions.py` | 1,172 | 0 |
| Proposition 14 bounded-perturbation quality certificates | `src/check_cap_quality.py` | 17,496 | 0 |
| Proposition 14 `T=100,000` capped vs uncapped demos | `src/capped_swap.py` | 3 configs (`12` replays) | 0 |
| Real-embedding Phase 10 protocol (curves, prevalence, isolated swaps, `CapIndex` `T=10k`) | `src/eval_phase10_capped.py` | `4` curves + `12` prev + `36` swap cells + `4` `CapIndex` | 0 |

*(Preserved captures: `results/phase10_astra_*.txt`. Real-embedding outputs: `results/phase10_capped_results.json`.)*

### Phase 11 Addendum: Fair `CapIndex` Benchmark & Three-Family Kaggle LLM Evaluation

| Result | Script | Checks | Mismatches |
|---|---|---:|---:|
| Fair precomputed `CapIndexPrecomputed` vs `RawRows` & `Forward` (`T=10,000, k=4`) | `src/bench_cap_index_fair.py` | 40,000 omissions (`4` configs) | 0 |
| Three-family Kaggle LLM eval (`Qwen2.5-7B`, `Mistral-7B-v0.3`, `Phi-3.5-mini` [3.8B]) | `kaggle/readundo_phase11_llm_eval/run_phase11_llm.py` | `432` generations (`0/12` ctrl diffs x `3`) | 0 |

*(Note: `conv8 q28` overlaps between `c1` and `c3` and is not double-counted; `Forward` lookup timing was not measured in `phase11_cap_index_fair.json`. Outputs: `results/phase11_cap_index_fair.json`, `results/phase11_llm_out/phase11_llm_out/phase11_llm_summary.json`.)*
