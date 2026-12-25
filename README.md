# ReadUndo & FreqUndo

Exact unlearning of retrieval events in adaptive agent memory.

When an assistant reads a memory in an adaptive retriever (for example, LangChain's `TimeWeightedVectorStoreRetriever`, Generative Agents with static importance, or frequency-boosted retrieval), the read promotes the retrieved documents. If you later delete that read, even a privileged oracle that restores every document the deleted read directly touched can leave *other* documents displaced, because a later ordinary query promoted a winner that would not have won in the counterfactual history.

This repository centers on three core contributions:
1. **Deletion sensitivity (`Theorems 9, 11, 12`, `Corollary 2`, `Proposition 13`):** A **single adjacent swap** (`B A B S` vs `B B A S`) with **constant margin `0.03466`** (surviving `±0.017` perturbations) preserves identical per-position original winners and final counts `(100000, 0, 100000)` while flipping **`99,999` vs `0`** reads after deleting index `0`. (By contrast, Corollary 2 guarantees clean *endpoint* equality; clean sets at swapped positions may differ.) Cumulative-frequency updates satisfy **$\Delta\ell_1 = 2(m - r) \ge 0$**. On untouched full `[Q, N]` real `BEIR`, `LoCoMo`, and `LongMemEval` matrices, we found **`782` exact identical-state adjacent-swap witnesses across `326` `(schedule, d)` pairs and `42/76` schedules** (`485,366` triples searched; `496x` amplification `2 -> 992` vs sharp ceiling `1,980` on `LoCoMo`, `495/495` changed reads, **`1,502/1,502`** genuinely unseen queries flipped; **`10/10` strictly isolated `LoCoMo` conversations positive** with `376` witnesses at `k=4`, `w=0.10`).
2. **Information requirements (`Theorem 10`):** An algorithm-independent **$\Omega(T)$-bit** lower bound showing that *any* deterministic exact system without post-preprocessing trace access must retain $\Omega(T)$ bits of history-dependent information, even with $3$ documents and $3$ fixed unit cosine queries.
3. **Exact indexing & practical trade-offs (`Theorems 1–8`):** Exact first-change indexers across overwrite-reset (`ReadUndo`) and cumulative-frequency (`FreqUndo`) rules, showing that the simple online **`RawRows`** baseline dominates typical real workloads up to `T=100,000`, while **`FreqUndo-Budget`** bounds worst-case latency (`740x` faster than `RawRows` on `T=99,996` interleaved histories; `101x` at `T=4,096`).

Algorithm catalog:
- **`ReadUndo` (`Theorem 1`):** Exact first-change indexing for overwrite-reset adaptive memory rules in $O(Tk)$ expected extra indexing time (given top-$2k$ shortlists) and $O(1)$ lookup.
- **`FreqUndo` (`Theorem 2`):** Exact vulnerable-winner inverted-posting-list indexing for cumulative frequency-based rules ($\phi(c) = w_{\mathrm{freq}}\log(1+c)$), where naive overwrite-reset indexing fails (`184 / 6,048` silently missed flips, **Proposition 2a**).
- **Tight worst-case bound (`Proposition 2b`):** Proof and exact construction showing `FreqUndo` cleanup is strictly $O(Tk)$ while worst-case unresolved candidate checks are $O(T^2 k)$ and $\Omega(T^2)$ (exact closed form $r^2 + r - 1$ for $r = \lfloor T/3 \rfloor$).
- **`FreqUndo-Reverse` (`Theorem 4`, offline addendum):** Reverses the scan to track at most $k$ distinct future rival labels per document, eliminating the quadratic worst case **offline** in $O(N + Tk^2)$ worst-case time / $O(Nk + T)$ space for dense IDs, or $O(Tk^2)$ expected time / **$O(Tk^2)$ auxiliary space** with compact IDs (corrected from $O(Tk)$, including ID remapping costs).
- **`FreqUndo-Online` (`Theorem 5` & `Proposition 5b`, online eager):** Tracks per-rival LRU-$k$ cursors over live active omissions, eliminating the quadratic worst case **online** (append-only) with tight $\Theta(Tk^2)$ worst-case membership tests ($\le T(k(k-1)+1)$; at $r=512$, `linear` hits `98.12%–99.61%` and concave `0.1*log1p` hits `96.79%–99.81%`), $O(Tk^2)$ expected amortized total time, $O(1)$ lookup, and $O(Tk + Uk) \le O(Tk^2)$ live space.
- **`FreqUndo-Lazy` (`Theorem 6`, online lazy):** Shares immutable snapshot references to mutable LRU cells, giving **deterministic worst-case $O(k^2)$ `append` and $O(k^2)$ `first(d)`** under dense IDs and preallocated capacity $H$, eliminating the $\Omega(T)$ eager single-append spike at a tight $\Theta(Tk^2)$ worst-case storage trade-off.
- **`FreqUndo-Archive` (`Theorem 7`, online lazy with progressive compaction):** Adds a $k$-entry per-winner ring and radix-$\lceil\sqrt{k}\rceil$ boundary checkpoints ($L \le 2$), preserving deterministic worst-case **$O(k^2)$ `append` and $O(k^2)$ `first(d)`** while reducing live history space to $O(Tk + Uk^{3/2})$ (cutting `Lazy` peak memory up to `9.65x` when winners repeat; still $O(Tk^2)$ in the unrestricted worst case).
- **`FreqUndo-Budget` (`Theorem 8` & `Proposition 8b`, parameterized lazy + scan budget):** Shares per-event loser tuples, mutable tail links, and interval-trimmed scans, checkpointing only after charge $B \in [k, k^2]$: deterministic **$O(k^2)$ `append`**, **$O(kB)$ `first(d)`** (matching $\Omega(kB)$ traversal lower bound), and **$O(N + H + Tk + kP/B)$** space. `B=k` cuts high-churn memory `11.99x` vs `Archive`; `B=k^2` achieves **unconditional $O(Tk)$ history space** (trading `O(k^3)` worst-case lookup) and beats `Archive` by `4.75x-5.40x` in peak memory on real `k=16` corpora.
- **Multi-read & sequential bounds (`Theorem 3`, `Corollary 1`):** Exact generalization to conversation deletion ($m$ reads, $(m+1)k$ shortlist) and live sequential deletions with incremental shortlist refresh.

## Verification Summary

| Result | Script | Checks | Mismatches |
|---|---|---:|---:|
| `ReadUndo` overwrite-reset (`BEIR SciFact` & `NFCorpus`, 6 weights) | `src/eval_real_embeddings.py` | 12,096 | 0 |
| Long histories (`T=1,000-5,000`, sparse checkpoints + delta log) | `src/bench_scale_and_cost.py` | 480 | 0 |
| 3 embeddings x 2 overwrite-reset architectures | `src/eval_architectures_and_embeddings.py` | 12,096 | 0 |
| Naive overwrite-reset on `frequency_log1p` (broken baseline) | `src/eval_architectures_and_embeddings.py` | 6,048 | 184 silently missed |
| `FreqUndo` randomized sparse tied stress tests | `src/eval_freq_undo.py` | 11,040 | 0 |
| `FreqUndo` real `BEIR` x 3 embeddings | `src/eval_freq_undo.py` | 7,620 | 0 |
| Multi-read conversation deletion (v1 + v2, `m in {1,2,4,8,16}`) | `src/eval_multi_read.py`, `src/eval_multi_read_v2.py` | 4,400 | 0 |
| Sequential live deletions (`R=20`, full + incremental patch) | `src/eval_sequential_deletions.py`, `src/eval_sequential_fast.py` | 800 | 0 (`0/20` index drift) |
| Vectorized `p95` replay (`FAISS` candidate pools, `T=1k-5k`) | `src/bench_real_vectordb.py` | 480 | 0 |
| `LoCoMo` + `LongMemEval` real multi-session histories | `src/eval_conv_benchmarks.py` | 6,056 | 0 |
| `FreqUndo` $\Theta(T^2)$ worst case ($T \in \{9,30,60,120,300,600\}$) | `src/eval_frequndo_worstcase.py` | 5 traces | exact $r^2 + r - 1$ |

Totals verified by script (core Phase 1 suite, unchanged): **`55,068`** exact-algorithm checks (`0` mismatches); **`61,116`** total including the `6,048` broken-baseline checks.

*Phase 2 addendum (`FreqUndo-Reverse`, kept separate; `src/verify_freq_undo_reverse.py` & `src/eval_freq_undo_reverse.py`):* **`74,880`** exhaustive/random checks + **`17,073`** brute-force checks (first-change index and final state) against actual `src/eval_freq_undo.py` = **`91,953`** checks, `0` mismatches.

*Phase 3 addendum (`FreqUndo-Online` & controlled 3-way re-benchmark, kept separate; `src/verify_freq_undo_online.py`, `src/eval_freq_undo_online.py`, `src/eval_freq_undo_online_tightness.py`):* **`83,044`** exhaustive/random/adversarial checks + **`17,033`** brute-force checks = **`100,077`** checks, `0` mismatches; separate **tightness validation** (`Proposition 5b`, `linear` + concave `0.1*log1p`): **`7,130`** brute-force checks (`3,565` each), `0` mismatches.

*Phase 4 addendum (`FreqUndo-Lazy` & controlled 4-way benchmark, kept separate; `src/verify_freq_undo_lazy.py`, `src/eval_freq_undo_4way.py`):* **`684,679`** slot/prefix/tightness checks + **`16,826`** brute-force checks = **`701,505`** checks, `0` mismatches (plus `r=100,000` simultaneous-flip spike: `4` pending cells, `1` filled, `100,000` answers updated).

*Phase 5 addendum (`FreqUndo-Archive` & controlled 5-way benchmark, kept separate; `src/verify_freq_undo_archive.py`, `src/stress_freq_undo_archive.py`, `src/eval_freq_undo_5way.py`):* **`512,604`** full-replay checks + **`214,944`** direct one-step reranking checks + **`3,502`** real-corpus brute-force checks = **`731,050`** checks, `0` mismatches (plus `r=100, 2,000, 100,000` spikes: `4` pending cells, `1` filled).

*Phase 6 addendum (`FreqUndo-Budget` & controlled 7-way real-corpus benchmark, kept separate; `src/verify_freq_undo_budget.py`, `src/stress_freq_undo_budget.py`, `src/stress_phase6_split.py`, `src/eval_freq_undo_7way.py`):* **`512,604`** full-replay checks + **`71,648`** stress checks per endpoint = **`584,252` standalone / `589,752` per endpoint** (incl. **`5,500`** real-corpus brute-force checks); aggregate **`1,245,652`** across both endpoints and all three stress budgets (`B=k, 2k, k^2`), `0` mismatches.

*Phase 6b addendum (checkpoint ablation controls `NoCheckpoint`, `RawRows` & `T=10k-100k` real-corpus audit, kept separate; `src/verify_phase6_audit.py`, `src/stress_phase6_split.py`, `src/eval_phase6_audit.py`):* **`584,252`** standalone checks each for `RawRows` and `NoCheckpoint` + **`558`** real-corpus brute-force checks + exact 6-way agreement across `44` cells (`T=96..100,000`), `0` mismatches.

*Phase 7 addendum (order sensitivity, $\Omega(T)$-bit lower bound & real-corpus order experiments; `src/order_effect*.py`, `src/eval_real_order_sensitivity.py`):* **`6,776`** brute-force omission checks/method (`3` methods), **`10,931`** full counterfactual trajectory replays, **`510`** exhaustive bit-string histories (`m=1..8`), **`32`** shuffles + `float32`/`float64` gap checks (`0` non-strict gaps), and **`28`** untouched real-corpus multiset experiments (`0` mismatches).

*Phase 8 addendum (single-swap constant margin, $\ell_1$ noncontraction & real-corpus collision/pair search; `src/balanced_swap.py`, `src/verify_swap_audit.py`, `src/eval_real_swap_audit.py`):* **`64`** perturbation corners + `T=100,000` (`99,999` vs `0`), **`144,342`** $\ell_1$ transition checks (corrected exact identity $\Delta\ell_1 = 2(m-r)$ incl. `21,420` zero-diff unmatched cases), **`176,418`** two-event equivalences, **`16,500`** full swap/omission replays (`447` witnesses), **`13,920`** directed pair checks (`5,606` hits), **`782`** real-schedule exact identical-state witnesses (`42/76` cells), and **`11,540`/`1,719`** (`w=0.10`) + **`597,631`/`127,150`** (`w=0.30`) strict/mutual pair-by-configuration hits (`16/16` cells, `0` mismatches).

*Phase 9 addendum (Phase 8 review, Theorem 12 correction, downstream unseen-query cascades, strict per-conversation `LoCoMo` isolation & local LLM check; `src/check_phase8_bound.py`, `src/test_phase8_audit.py`, `src/eval_phase9_downstream.py`):* **`734,832`** finite transitions (`99,120` equality cases growing by `2`) + sharp `1,980` witness, **`9`** real identical-state witnesses replayed end-to-end (up to `495/495` changed reads & `1,502/1,502` unseen-query flips; `13` gold `Hit@k` flips: `7` gains + `6` losses, missed by the `36`-query LLM sample), **`10/10`** strictly isolated `LoCoMo` conversations positive (`376` witnesses at `k=4`, `37/39` unseen flips in `conv=7`), and **`5/36`** answer diffs (`2` abstention flips) on `Qwen2.5-1.5B-Instruct` unseen displaced queries.

*Phase 10 addendum (bounded frequency bonuses `CapIndex`, quality certificate & matching $\Omega(N\log T)$-bit bound; `src/check_cap_*.py`, `src/capped_swap.py`, `src/eval_phase10_capped.py`):* **`41,472`** exhaustive + **`13,997`** random `CapIndex` checks + **`12`** tightness + **`1,172`** decoded schedules + **`17,496`** bounded-perturbation certificates + `T=100,000` capped `98%` Hit@2 demos + real-embedding protocol (`31.2%-50.0%` unfiltered deletion prevalence on short `T=121-258` histories vs **`1.41%-5.26%` at `T=10,000`**; `10/10` isolated `LoCoMo` convs positive at `h=1`, `4/10` with unseen flips preserving `Hit@4`; dict-sorting `CapIndex` prototype has faster lookups [`3.2x-9.9x`] but requires `~173k-231k` lookups to break even on build time vs `RawRows`, `0` mismatches).

*Phase 11 addendum (fair precomputed `CapIndex` & three-family Kaggle LLM eval; `src/bench_cap_index_fair.py`, `src/build_phase11_kaggle_bundle.py`, `kaggle/readundo_phase11_llm_eval/run_phase11_llm.py`):* **`40,000`** omissions exact (`4,709-7,178` lookup break-even vs `RawRows`; beats `Forward` on build time & peak RAM up to `13.8x`; `Forward` lookup not measured here); `Qwen2.5-7B`, `Mistral-7B-v0.3`, `Phi-3.5-mini` (**3.8B**) on `4` cohorts (`0/12` identical-context control diffs on all `3/3`; **`7/15, 8/15, 11/15`** behavioral diffs on `c1`; manual audit finds **`3` evidence-backed correctness/support flips** [`c2 q649`, `c2 q306`, `c1 conv3 q135`] and `3` abstention-vs-guess/qualifier flips; `conv8 q28` overlaps between `c1` and `c3` and is not double-counted).

## Headline Findings

- **Displacement persists at strong dense retrieval quality (`BAAI/bge-small-en-v1.5`):**
  - Pure dense full-query baseline: `SciFact` (`300` Qs) `Hit@4=0.750`, `NFCorpus` (`323` Qs) `Hit@4=0.625` (note: the `16`-stream probe subset at `w_rec=0.0` in `results/beir_gate_results.json` is `0.750` and `0.562`).
  - `LoCoMo` (`5,879` turns, `1,534` QAs, `Hit@4=0.495`) & `LongMemEval` (`10,864` turns, `940` sessions, `500` QAs, `Hit@4=0.498`) with real parsed timestamps: oracle local restore left `144-412 / 756` states wrong (`1-19` top-4 set changes); `ReadUndo` achieved `1.53x-4.34x` wall-clock speedup and `FreqUndo` achieved `3.25x-4.33x` (`0.32-0.41` checks/event).
- **Real vector DB query latency & vectorized `p95` fix (`results/real_vectordb_and_p95_results.json`):**
  - Top-100 backend latency on `SciFact` (`5,183` docs): `FAISS IndexFlatIP` `p50=0.2288ms / p95=0.3753ms`, `sqlite-vec` `p50=3.7779ms / p95=4.1635ms`, `Qdrant (:memory:)` `p50=10.1204ms / p95=10.9036ms`.
  - Vectorized replay on `SciFact T=5000 bursty`: `p50` `22.5303ms -> 0.0053ms` (`5.3 us`), `p95` `48.2723ms -> 19.8873ms` (`2.43x` faster than full replay), `skip_p50=4.4us`.
  - Sparse checkpoints (`C=250`) + delta log + index cut RAM `156x-175x` (`207.32 MB -> 1.18 MB` on `SciFact T=5,000`).
- **Honest systems trade-offs:**
  - **Low deletion rates & sequential live streams:** zero-index on-demand scanning beats prebuilt `ReadUndo` on total amortized cost at low deletion rates (`f=0.1%-5%`) and on back-to-back sequential deletions (`2.99-4.66 ms/del` vs `8.27-13.97 ms/del` incremental patch and `4.70-5.00 ms/del` full replay).
  - **Multi-read crossover (`4,000` trials):** hybrid scanning beats full replay on contiguous `m=1-2` (`1.02x-2.48x`) and scattered `m=1-16` (`1.00x-2.32x`), while contiguous `m>=4` flips to `0.64x-0.93x` (switch straight to vectorized replay).
  - **`FreqUndo` 7-way trade-off (`results/frequndo_5way_results.json`, `results/frequndo_7way_results.json`):** on the $\Theta(T^2)$ block worst case (`T=2,400, k=2`), `Rev` is `199.17x` faster than `forward` (`2.72 ms`, `42 KiB`), `Lazy`/`Eager` `~125x`, `Budget B=k^2` `103.26x`, `Budget B=k` `98.48x`, and `Archive` `61.93x` vs `forward` (`541.59 ms`). On simultaneous-flip spikes (`r=10,000`), flip-event latency stays flat at **`5.4 us` (`B=k^2`), `7.4 us` (`B=k`), `14.8 us` (`Lazy`), `19.7 us` (`Archive`)** vs **`9,311.2 us` (`Eager`)**. On high-churn synthetic (`T=400, k=16`), `Budget B=k` uses **`11.99x` less** peak memory than `Archive` (`17,899.7 -> 1,493.4 KiB`). On real `k=4` rows `Budget B=k^2` cuts `Archive` peak memory `1.70x-2.56x` (`5.40x` at `SciFact k=16`, `4.75x` at `NFCorpus k=16`) and matches or beats `forward` build time on `4/8` rows (`3/6` at `T=1,000`). Original `forward` still uses the least peak memory **among online indexes** across all real rows in Phase 6 (`longmemeval`'s `O(N)` dense arrays dominate at `N=10,864`; offline `Reverse` wins all 6/6 `T=1,000` rows in memory).
  - **Checkpoint ablation & simple online control (`results/phase6_audit_results.json`):** Across `40` real-corpus cells (`T=96..100,000`, `k=1..16`, uniform/Zipf, `w=0.10..3.00`), `Budget B=k^2` opened **`0` checkpoints on `39/40` cells** (`NoCheckpoint` matched identically). On real corpora, the simple **`RawRows`** baseline (`O(k)` append, `O(Tk)` space/lookup) beat all other online indexes on `8/8` `k=4` rows and up to **`T=100,000`** (`133.4 ms` build, `1.58 us` lookup vs `Budget` `245.8 ms`, `2.67 us`; offline `Reverse` wins `f=1.0` at `T=10k-50k`). Trade-offs where `Budget` wins: (1) reachable object footprint at `T=256, k=16` (`RawRows` retains `row[k:]` triples: `1,507` vs `881 KiB` on `SciFact`), and (2) repeated-rival streaks (`T=4,096, k=2`: checkpoints cut lookup **`151.0x` vs `NoCheckpoint`** and **`101.0x` vs `RawRows`**, `2.25 us` vs `340.29 / 227.46 us`).
- **Downstream LLM answer impact (`results/llm_eval_summary.json`, Kaggle dual-T4):**
  - *Conditional on displacement (`beir_displaced`, `n=56` unique queries):* `Qwen2.5-1.5B` `16/56` exact diffs (`8` abstention flips); `Qwen2.5-7B` `8/56` (`2` abstention flips); `Mistral-7B-v0.3` `39/56` (`6` abstention flips); `Phi-3.5-mini` `42/56` (`4` abstention flips).
  - *Conditional on displacement (`conv_displaced`, `n=11`):* unanimous 3/3-family flip on `LoCoMo` (`"What did John do to help his community last year in his hometown?"`): **5K charity run for veterans** (`== ReadUndo`) vs **renovating a rundown community center** (oracle local restore).
  - *Unfiltered random single-read cohorts (`m=1, w_rec=0.20`):* `beir_random_unfiltered` (`n=80`) had `2/80` non-identical ordered contexts (`1` set-change + `1` rank-order permutation; wording diffs only, `0/80` abstention flips across all 3 families); `conv_random_unfiltered` (`n=24`) had `0/24` non-identical contexts. Single-read displacement is rare on unfiltered queries (`~1-2.5%`), grows sharply under conversation deletion (`m=8-16`, up to `46%-75%` wrong top-4 sets), and alters answers/abstentions when it occurs.
  - Note: extra content tokens from displaced public documents are reported as **displaced-context novel tokens**, not privacy leakage.

Full numbers and breakdown tables live in [docs/RESULTS.md](docs/RESULTS.md). Mathematical proofs live in [PROOFS.md](PROOFS.md).

## Repository Layout

```text
readundo/
├── README.md                              # Overview, verification summary, headline findings
├── PROOFS.md                              # Formal proofs (Lemma 1, Theorems 1-3, Props 2a-2b, Cor 1)
├── requirements.txt                       # Dependencies for the full benchmark suite
├── docs/
│   ├── RESULTS.md                         # Complete experiment-by-experiment tables & trade-offs
│   ├── PILOT_NOTE.md                      # Original exploratory pandas TF-IDF pilot note
│   ├── FREQUNDO_REVERSE_NOTE.md           # Independent offline reverse-scan addendum (provenance)
│   ├── FREQUNDO_ONLINE_NOTE.md            # Independent online LRU-cursor addendum (provenance)
│   ├── FREQUNDO_LAZY_NOTE.md              # Independent online lazy shared-cell addendum (provenance)
│   ├── FREQUNDO_ARCHIVE_NOTE.md           # Independent online archive compaction addendum (provenance)
│   ├── FREQUNDO_ARCHIVE_PROOF_REVIEW.md   # Six proof/reporting corrections applied in Phase 5
│   ├── FREQUNDO_BUDGET_NOTE.md            # Independent parameterized scan-budget addendum (provenance)
│   ├── PHASE6_AUDIT_NOTE.md               # Checkpoint ablation & RawRows control note (provenance)
│   ├── ORDER_EFFECT_PROOF.md              # Standalone Theorems 9-10 proof note (provenance)
│   ├── ORDER_EFFECT_NOTE.md               # Order sensitivity & Ω(T)-bit note (provenance)
│   ├── SWAP_AUDIT_PROOF.md                # Theorems 11-12, Cor 2, Prop 13 note (provenance)
│   ├── SWAP_AUDIT_NOTE.md                 # Adjacent-swap & pair-search note (provenance)
│   ├── PHASE8_REVIEW.md                   # Independent Phase 8 review & 1,980 bound proof
│   ├── PHASE10_PROPOSITIONS.md            # Bounded-bonus Propositions 14-16 (provenance)
│   └── PHASE10_NOTE.md                    # Phase 10 protocol & related-work note (provenance)
├── src/                                   # Main experiment scripts
│   ├── eval_real_embeddings.py            # BEIR SciFact & NFCorpus gate
│   ├── bench_scale_and_cost.py            # Long histories (T=1k-5k), RAM, amortized cost
│   ├── bench_real_vectordb.py             # FAISS, sqlite-vec, Qdrant + vectorized p95 fix
│   ├── eval_architectures_and_embeddings.py # 3 embeddings x 3 adaptive memory rules
│   ├── eval_freq_undo.py                  # FreqUndo stress test + BEIR evaluation
│   ├── eval_frequndo_worstcase.py         # Exact Theta(T^2) worst-case verification
│   ├── freq_undo_reverse.py               # Offline FreqUndo-Reverse (dense + compact-ID)
│   ├── verify_freq_undo_reverse.py        # 74,880 exhaustive + random verification checks
│   ├── eval_freq_undo_reverse.py          # Forward vs Reverse real/synthetic/k-sweep benchmark
│   ├── freq_undo_online.py                # Online FreqUndo-Online (per-rival LRU-k cursors)
│   ├── verify_freq_undo_online.py         # 83,044 exhaustive + random + adversarial checks
│   ├── eval_freq_undo_online.py           # Controlled 3-way benchmark (fwd / rev / online)
│   ├── eval_freq_undo_online_tightness.py # Proposition 5b tight Omega(Tk^2) lower bound
│   ├── bench_freq_undo_timing_fix.py      # Identical-path inline fwd idx vs E2E timing check
│   ├── freq_undo_lazy.py                  # Online LazyFreqUndo (O(k^2) append & query)
│   ├── verify_freq_undo_lazy.py           # 684,679 slot/prefix/tightness + 100k spike checks
│   ├── eval_freq_undo_4way.py             # Controlled 4-way benchmark (fwd/rev/eager/lazy)
│   ├── freq_undo_archive.py               # Online ArchiveFreqUndo (O(k^2) + O(Tk+Uk^1.5) space)
│   ├── verify_freq_undo_archive.py        # 512,604 full-replay + tightness + spike checks
│   ├── stress_freq_undo_archive.py        # 214,944 direct one-step reranking checks
│   ├── eval_freq_undo_5way.py             # Controlled 5-way benchmark + reuse/churn sweep
│   ├── freq_undo_budget.py                # Online BudgetFreqUndo (O(k^2)/O(kB)/O(Tk+kP/B))
│   ├── verify_freq_undo_budget.py         # 512,604 full-replay checks/endpoint + spike
│   ├── stress_freq_undo_budget.py         # 214,944 stress + matching Omega(kB) adversary
│   ├── eval_freq_undo_7way.py             # Controlled 7-way real-corpus + T=1,000 probe
│   ├── raw_baselines.py                   # NoCheckpoint and RawRows exact diagnostic controls
│   ├── verify_phase6_audit.py             # 512,604 full-replay checks/control + spikes
│   ├── stress_phase6_split.py             # Per-setting stress split (71,648 each x 5)
│   ├── eval_phase6_audit.py               # Real-corpus ablation, T=10k-100k, activation sweep
│   ├── order_effect.py                    # Theorem 9 identical-state construction (T=99,996)
│   ├── order_effect_cascade.py            # 10,931 full counterfactual replays + D probe
│   ├── order_effect_distinguish.py        # Theorem 10 exhaustive 1..8 bit check (510 histories)
│   ├── order_effect_dose.py               # Burst-size sweep & Budget vs RawRows timings
│   ├── order_effect_sensitivity.py        # 32 shuffles, delta sweep, float32/64 gaps
│   ├── eval_real_order_sensitivity.py     # Real BEIR/Conv grouped vs interleaved vs shuffles
│   ├── balanced_swap.py                   # Theorem 11 single-swap T=100,000 + ±0.017 test
│   ├── swap_audit.py                      # Exact local adjacent-swap scanner (Corollary 2)
│   ├── swap_schedule.py                   # Existing-schedule CLI + full-replay witness check
│   ├── pair_search.py                     # Directed/mutual unmodified query-pair scanner
│   ├── verify_swap_audit.py               # L1 noncontraction, swaps, replays & pair checks
│   ├── eval_real_swap_audit.py            # Full [Q, N] real-corpus swap & pair searches
│   ├── check_phase8_bound.py              # 734,832 ΔL1=2(m-r) checks & sharp 1,980 witness
│   ├── replay_witness.py                  # Standalone full replay CLI for swap witnesses
│   ├── test_phase8_audit.py               # Verifies sharp 1,980 & T=10 two-query witnesses
│   ├── eval_phase9_downstream.py          # Unseen-query cascades, isolated LoCoMo & 1.5B LLM
│   ├── cap_index.py                       # Bounded-bonus CapIndex (O(N+min(Tk,Nh)) words)
│   ├── cap_quality.py                     # Bounded-bonus [L, U] Hit@k quality certificate
│   ├── capped_swap.py                     # T=100,000 capped 98% Hit@2 vs uncapped 0% demo
│   ├── check_cap_index.py                 # 41,472 exh + 13,997 rand + 12 tightness checks
│   ├── check_cap_positions.py             # 1,172 Theorem 16 decoded schedules
│   ├── check_cap_quality.py               # 17,496 bounded-perturbation checks
│   ├── eval_phase10_capped.py             # Real-embedding Phase 10 capped protocol
│   ├── bench_cap_index_fair.py            # Fair precomputed-row CapIndex vs RawRows/Fwd
│   └── build_phase11_kaggle_bundle.py     # Builds 4-cohort Phase 11 Kaggle LLM bundle
│   ├── eval_multi_read.py                 # Multi-read conversation deletion (v1)
│   ├── eval_multi_read_v2.py              # Expanded multi-read + hybrid crossover (v2)
│   ├── eval_sequential_deletions.py       # Sequential live deletions (full re-index baseline)
│   ├── eval_sequential_fast.py            # Sequential live deletions (incremental patch)
│   ├── eval_conv_benchmarks.py            # LoCoMo & LongMemEval real multi-session eval
│   ├── eval_downstream_llm.py             # Local Qwen2.5-1.5B downstream eval (v1)
│   ├── eval_downstream_llm_v2.py          # Local Qwen2.5-1.5B deduplicated eval (v2)
│   └── build_kaggle_llm_bundle.py         # Builds private Kaggle multi-family LLM eval bundle
├── kaggle/
│   └── readundo_multi_family_llm_eval/    # Kaggle dual-T4 script & metadata
│       ├── run_llm_eval.py
│       └── kernel-metadata.json
├── pilot/                                 # Initial synthetic & pandas TF-IDF pilot
│   ├── pilot.py, replay.py, stress.py
│   ├── requirements-pilot.txt
│   └── summary.txt, replay_summary.txt, stress.txt, trials.csv, replay_results.csv
└── results/                               # All JSON outputs + Kaggle execution log
```

## Reproduction

```bash
python -m pip install -r requirements.txt

# Local proofs and benchmarks (BEIR downloads automatically via Hugging Face datasets)
python src/eval_frequndo_worstcase.py
python src/verify_freq_undo_reverse.py
python src/eval_freq_undo_reverse.py
python src/verify_freq_undo_online.py
python src/eval_freq_undo_online.py
python src/eval_freq_undo_online_tightness.py
python src/bench_freq_undo_timing_fix.py
python src/verify_freq_undo_lazy.py
python src/eval_freq_undo_4way.py
python src/verify_freq_undo_archive.py
python src/stress_freq_undo_archive.py
python src/eval_freq_undo_5way.py
python src/verify_freq_undo_budget.py
python src/stress_freq_undo_budget.py
python src/eval_freq_undo_7way.py
python src/verify_phase6_audit.py
python src/stress_phase6_split.py
python src/eval_phase6_audit.py
python src/order_effect.py
python src/order_effect_cascade.py
python src/order_effect_distinguish.py
python src/order_effect_dose.py
python src/order_effect_sensitivity.py
python src/eval_real_order_sensitivity.py
python src/balanced_swap.py
python src/verify_swap_audit.py
python src/eval_real_swap_audit.py
python src/eval_phase9_downstream.py
python src/check_cap_index.py
python src/check_cap_positions.py
python src/check_cap_quality.py
python src/capped_swap.py
python src/eval_phase10_capped.py
python src/bench_cap_index_fair.py
python src/build_phase11_kaggle_bundle.py
python src/eval_real_embeddings.py
python src/bench_scale_and_cost.py
python src/bench_real_vectordb.py
python src/eval_architectures_and_embeddings.py
python src/eval_freq_undo.py
python src/eval_multi_read_v2.py
python src/eval_sequential_fast.py

# Conversational benchmarks (place locomo10.json and longmemeval_oracle.json in data_conv/)
python src/eval_conv_benchmarks.py

# Multi-family LLM evaluation on Kaggle dual-T4 (Qwen2.5-7B, Mistral-7B-v0.3, Phi-3.5-mini)
python src/build_kaggle_llm_bundle.py
```

`meta-llama/Llama-3.1-8B-Instruct` is `gated=manual` on Hugging Face; the Kaggle bundle uses three ungated model families pinned to exact commit SHAs.

## Limitations

- Proofs assume a fixed corpus, fixed candidate lists per event, deterministic tie-breaking, and strictly increasing timestamps (for `ReadUndo`).
- Candidate generation is frozen per event; real-time ANN graph mutations or embedding updates fall outside the current theorem.
- Access logs, delta logs, and checkpoints remain sensitive operational state and must be disposed of safely (for example, SQLite `secure_delete=1` and avoiding lingering audit tables).
- Unfiltered single-read displacement on random queries is rare (`~1%-2.5%`); risk concentrates in multi-read conversation deletions and tight embedding cones.

## Related Work

- *Is Agent Memory a Database?* ([arXiv:2605.26252](https://arxiv.org/pdf/2605.26252)) anticipates retrieval-induced salience effects after deletion.
- *Forgetting Without Restarting* ([arXiv:2609.04875](https://arxiv.org/pdf/2609.04875)) formalizes black-box replay for stateful agents.
- *Forget Me Now* ([Schelter et al., 2023](https://staff.fnwi.uva.nl/m.derijke/wp-content/papercite-data/pdf/schelter-2023-forget.pdf)) updates affected top-$k$ neighborhoods in recommendation systems.
- *Losing Track of Sources* ([arXiv:2612.28144](https://arxiv.org/pdf/2612.28144)) studies claim survival after source revocation.
