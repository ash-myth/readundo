# ReadUndo: Exact History Deletion in Adaptive Persistent-Memory Retrieval Systems

**Draft type:** Applied ML Systems paper draft (grounded strictly in executed artifacts in this repository).  
**Primary research question:** *How can persistent-memory retrieval systems support exact conversation deletion efficiently without rebuilding their entire memory history, and when does selective repair beat linear scanning?*

## Abstract

Adaptive agent memory systems reinforce documents upon retrieval, updating access counts (e.g., frequency bonuses) or timestamps (e.g., LangChain's `TimeWeightedVectorStoreRetriever`). When a user deletes a prior conversation, removing the raw records leaves behind indirect ranking drift: untouched documents miss promotions they would have earned in the counterfactual history. We present **ReadUndoStore**, a transactional SQLite (`WAL`, `synchronous=FULL`) persistent-memory engine that supports exact contiguous and non-contiguous conversation deletion across three adaptive reinforcement policies (`freq_cap`, `freq_uncapped`, and overwrite-reset `recency_exp`) using sparse per-tenant state and an inverted B-tree jump index (`watch` + `winners`) with min-heap dirty propagation.

Across **1,760** exact SQLite delete-and-search trials (**1,680** on real Python API documentation with dense `BAAI/bge-small-en-v1.5` embeddings, TF-IDF, and `BEIR SciFact`, plus **80** real non-contiguous session deletions across 10 strictly isolated `LoCoMo` conversations), all four repair paths achieved **0** exactness mismatches. At `T=8,192` reads under capped frequency (`freq_cap_h1`), `selective_jump` finishes delete plus next search in **4.19 ms** on disk `WAL FULL` (**1.93 ms** in-memory), achieving **32.3x** speedup over full replay (**61.2x** in-memory) and **8.0x** over sparse linear `selective_scan` (**13.2x** in-memory) while avoiding **94.8%** of suffix row reads (`99.4%` of reranks skipped). Equally important, our experiments expose three practical boundaries: (1) policy choice drives visible impact far more than catalog sparsity: under `recency_exp` on dense API docs (`T=2,048`, `n=64`), oracle local restore leaves `49/64` states corrupted with **`1,931` held-out set changes and `255` gold hit flips** (vs `13` set changes and `1` hit flip for `freq_cap_h1`); (2) wide posting fan-out (`freq_uncapped` / `recency_exp` scattered 8-turn deletes) and short histories (`LoCoMo`, `T~140`) flip `selective_jump` slower than linear `selective_scan`, motivating an adaptive hybrid controller; and (3) `watch`+`winners` indexes add `+0.163 ms` commit overhead on normal writes (`+1.1%` of an end-to-end GPU+`FAISS` query) and increase settled disk usage from `28.5` to `211.8 KB/tenant` (50 tenants x 500 reads). All `48/48` rollback tests and `12,927` concurrent `WAL` reader queries passed with `0` errors, and binary byte scans confirm `PRAGMA secure_delete=ON` removes deleted canary bytes from disk (`1 -> 0` hits) while `OFF` leaves them intact despite `0` remaining SQL rows.

---

## 1. Introduction and Practical Motivation

Production agent memory frameworks increasingly treat retrieval as a state-mutating operation rather than a read-only query. LangChain's `TimeWeightedVectorStoreRetriever` overwrites `last_accessed_at` on every retrieved item; Mem0 applies search-time decay using access timestamps and reinforcement touches; local-first RAG stacks persist relational ledgers and vectors inside SQLite (`sqlite-vec`). When a user asks to delete a private conversation under retention controls or GDPR Article 17, deleting plaintext rows fails to restore the counterfactual retrieval state. Even an idealized **oracle local fix** that restores exact post-deletion counts or timestamps for every document directly touched by the deleted turns leaves other documents displaced whenever a later ordinary query promoted the wrong winner.

Recent 2026 literature recognizes this tension from adjacent angles. *Is Agent Memory a Database?* (`arXiv:2605.26252`) argues that record-level CRUD fails for evolving memory state trajectories. *Forgetting Without Restarting* (`arXiv:2609.04875`) introduces provenance-guided selective replay for derived *execution artifacts* (summaries, tool plans, KV caches), treating the retriever externally. *Bemula* (`arXiv:2610.18052`) benchmarks plaintext unlearning in LLM agents and finds widespread failure across memory backends. *Forget Me Now* (Schelter et al., 2023) studies incremental neighborhood repair in recommender systems. None evaluates **transactional, exact retrieval-state repair inside an ACID persistent store** across dense embeddings, non-contiguous multi-session deletions, write amplification, concurrency, and binary erasure.

Our work builds directly on an initial single-client TF-IDF SQLite pilot (`ReadUndo-SQLite-Pilot.zip`, 2,710 API docs, Linux `ext4`/`tmpfs`, 800 requests per storage run) and earlier theoretical bounds in `PROOFS.md`, shifting the paper's center to systems design and empirical engineering trade-offs.

---

## 2. System Design: `ReadUndoStore`

`systems/readundo_store.py` implements a multi-tenant SQLite store (`journal_mode=WAL`, `synchronous=FULL`, `PRAGMA busy_timeout=5000`, configurable `PRAGMA secure_delete=ON|OFF`) supporting arbitrary non-contiguous deletion sets $D = \{t_1, \dots, t_m\}$.

### 2.1 Sparse Schema (No Dense Blobs, No Corpus-Wide Bitmasks)

Prior prototype designs stored a dense `4N`-byte `int32` BLOB per tenant and tracked dirty documents with a corpus-indexed Python integer bitmask (`1 << doc_id`), coupling memory and write size to total catalog size $N$ (`390.6 KB/tenant` at `N=100,000` even if a user touched 50 documents). `ReadUndoStore` stores only accessed state:

- `log(u, t, q, ts, w0, w1, w2, w3)` (`PRIMARY KEY (u, t) WITHOUT ROWID`): retained retrieval history and ordered top-4 winners.
- `doc_state(u, doc_id, cnt, last_t, last_ts)` (`PRIMARY KEY (u, doc_id) WITHOUT ROWID`): sparse current counts and overwrite-reset timestamps for docs actually retrieved by tenant `u`.
- `watch(u, doc_id, t)` (`PRIMARY KEY (u, doc_id, t) WITHOUT ROWID`, optional): inverted index mapping each *viable* candidate document to events where it could reach the top-$k$. For bounded policies with max bonus $C$ (`freq_cap`, `recency_exp`), only candidates satisfying $v_{\text{base}} + C \ge v_k$ are indexed (`20.15` vs `32.00` candidates/event on dense API docs). For unbounded `freq_uncapped`, all `32` shortlist candidates are watched.
- `winners(u, doc_id, t, ts)` (`PRIMARY KEY (u, doc_id, t) WITHOUT ROWID`, optional): covering index supporting point-in-time historical counts and predecessor timestamp lookups without scanning `log`.

### 2.2 Four Repair Strategies

All four modes execute inside a single `BEGIN IMMEDIATE ... COMMIT` transaction and roll back completely on exception:

1. **`full`**: reads all tenant rows from `t = 0`, replays forward, rewrites changed rows and `doc_state`.
2. **`suffix`**: recovers prefix counts right before `min(D)` by undoing deleted and suffix winners from `doc_state` (for `recency_exp`, reads prefix rows to recover exact `last_t`), then reranks every retained event after `min(D)`.
3. **`selective_scan`**: sparse generalization of linear selective scanning. Tracks a Python `set` of dirty doc IDs (no bitmasks) and reuses stored winners whenever a row's viable candidate set is disjoint from `dirty`.
4. **`selective_jump` (`ReadUndo-Skip`)**: B-tree event-driven repair that performs **zero SQL reads of untouched suffix rows**. It seeds a min-heap with $D$, pops event timestamps in strictly ascending order, and queries `watch(u, doc_id, t)` once per dirty-interval change via a `pushed_from[doc_id]` upper-bound guard so every posting is fetched at most once.

**Truncation-safe plateau counting (exactness detail).** For capped frequency bonuses (`min(w log(1+c), C)` saturating at $h$), naively querying `SELECT COUNT(*) ... LIMIT h` corrupts counterfactual counts whenever $\delta_d = c_{\mathrm{cf}}(t)[d] - c_{\mathrm{old}}(t)[d] < 0$. `ReadUndoStore` instead uses:
$$L = h + \max(0, -\delta_d).$$
If $c_{\mathrm{old}} \ge L$, then both $c_{\mathrm{old}} \ge h$ and $c_{\mathrm{old}} + \delta_d \ge h$, so both saturate identically at $h$; if $c_{\mathrm{old}} < L$, the `LIMIT L` query returns the exact true count $c_{\mathrm{old}}$, making $c_{\mathrm{old}} + \delta_d$ exact.

**Policy generality.** For `recency_exp`, `selective_jump` stores `dirty_prev[doc] = (cf_last_t, cf_last_ts)` only for docs whose counterfactual last access differs from `winners`'s pre-deletion predecessor, removing entries automatically ("healing") the moment both paths retrieve the same document at event `t`.

**Erasure hygiene.** Because `watch` encodes candidate doc IDs for deleted queries, `_delete_log_watch_winners` explicitly deletes exact PKs from `log`, `winners`, and `watch` inside the same transaction.

---

## 3. Supporting Theoretical Context

Full proofs live in `PROOFS.md` and serve as supporting correctness and lower-bound guarantees for the practical engine:

- **Why local repair fails (Theorems 9, 11, 12; Corollary 2):** Even identical original winner sets and final counts (`(100000, 0, 100000)`) after a single adjacent swap (`0.03466` constant margin) can diverge from `0` to `99,999` changed reads upon deleting event `0`. Cumulative-frequency updates obey exact $\Delta\ell_1 = 2(m - r) \ge 0$.
- **Why history state must be retained (Theorem 10):** Any deterministic exact system lacking trace access must retain $\Omega(T)$ bits of history-dependent information in the worst case, even for $3$ documents and $3$ fixed unit queries.
- **When in-memory indexes win vs `RawRows` (Theorems 1-8, 14-16):** `FreqUndo-Budget` bounds worst-case latency (`740x` faster than `RawRows` on `T=99,996` adversarial interleaved streams), while simple `RawRows` wins on typical real streams up to `T=100,000` (`133.4 ms` build, `1.58 us` lookup). Precomputed `CapIndex` (`results/phase11_cap_index_fair.json`, `40,000` omissions, `0` mismatches) breaks even against `RawRows` after `4,709-7,178` lookups and reduces peak RAM up to `13.8x` vs `Forward` (note: `Forward` lookup timing was not measured in that file).

---

## 4. Experimental Evaluation

### 4.1 Environment and Corpora

- **Hardware/OS:** Windows, Python `3.10.11`, SQLite `3.40.1`, local `NVIDIA GeForce RTX 3050 Laptop GPU` (4 GB VRAM). Note: disk `WAL synchronous=FULL` timings reflect Windows NTFS flush behavior and are not directly interchangeable with Linux `ext4` timings in the original pilot.
- **API documentation corpus (`2,679` real docs):** Extracted from installed `numpy 2.2.6` (`613`), `scipy 1.15.3` (`1,177`), `scikit-learn 1.7.2` (`523`), and `pandas 2.3.3` (`366`). First docstring paragraph forms the query; remaining text forms the document. On static top-4 retrieval: TF-IDF achieves `Hit@1=0.3856`, `Hit@4=0.6338` (`1` zero query); dense **`BAAI/bge-small-en-v1.5`** achieves **`Hit@1=0.5252`, `Hit@4=0.7641`**.
- **Reference bridge (original TF-IDF pilot):** `2,710` API docs on Linux `ext4` / `tmpfs` (Python `3.12.16`, SQLite `3.55.0`, `800` requests/storage run): `ext4` `T=2,048` P50 `32.36` (`full`) / `20.90` (`suffix`) / `14.15 ms` (`selective`); `tmpfs` `22.18` / `12.25` / `3.92 ms`; `385/800` corrupted states (`99/400` `m=1`, `286/400` `m=8`), `2/800` next-search diffs, `106/102,400` held-out set changes, `8/102,400` hit changes (`120` rollbacks passed per run).
- **Real retrieval benchmarks:** `BEIR SciFact` (`5,183` docs, cached `bge-small-en-v1.5`) and all `10` strictly isolated `LoCoMo` conversations (`1,977` evidence-linked QAs with real parsed hourly timestamps, `Hit@4=0.380-0.534`).

### 4.2 Scaling Curve (`T=256..8,192`, `freq_cap_h1`, `0` Mismatches)

Source: `systems/results/exp1_repair_matrix.json` (`n=20` paired delete+search requests per cell, `m=1`, uniform).

| Corpus | Mode | `full` P50 ms | `suffix` P50 ms | `selective_scan` P50 ms | `selective_jump` P50 ms | `full / jump` | `scan / jump` | Rows avoided | Reranks skipped |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `api_bge` (`T=8,192`) | Disk `WAL FULL` | 135.26 | 103.67 | 33.54 | **4.19** | **32.3x** | **8.0x** | 94.8% | 99.4% |
| `api_bge` (`T=8,192`) | `:memory:` | 117.81 | 76.74 | 25.33 | **1.93** | **61.2x** | **13.2x** | 94.8% | 99.4% |
| `scifact_bge` (`T=8,192`) | Disk `WAL FULL` | 120.89 | 92.63 | 30.27 | **5.24** | **23.1x** | **5.8x** | 96.7% | 99.9% |
| `scifact_bge` (`T=8,192`) | `:memory:` | 109.40 | 66.14 | 19.84 | **2.74** | **39.9x** | **7.2x** | 96.7% | 99.9% |

Across all `1,680` trials in Experiment 1 (`1,280` main matrix + `400` scaling), **`selective_jump`, `selective_scan`, `suffix`, and `full` agreed identically (`0` mismatches)**. On the `1,280` main matrix trials (`163,840` dependent probe checks), oracle local restore left **`782/1,280` (`61.1%`) corrupted states**, **`262/1,280` (`20.5%`) deletions altering >=1 probe set**, **`19/1,280` (`1.5%`) immediate next-search flips**, **`2,553` set diffs**, and **`311` gold hit flips (`129` gains, `182` losses)**.

### 4.3 Policy Sensitivity and Why Visible Impact Explodes Under Recency

Source: `systems/results/exp1_repair_matrix.json` (`api_bge`, `T=2,048`, disk `WAL FULL`, `single` + `scattered8` combined).

| Policy | Rule | Avg watch | `n` | `full` ms | `suffix` ms | `scan` ms | `jump` ms | Avoided | State err | Set diffs | Hit flips |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `freq_cap_h1` | `min(0.10 log(1+c), 0.04)` | 20.15 | 96 | 34.90 | 31.43 | 15.83 | **6.93** | 86.9% | 52/96 | 13 | 1 |
| `freq_cap_h7` | `min(0.02 log(1+c), 0.04)` | 20.15 | 96 | 36.11 | 32.80 | 19.17 | **13.61** | 86.5% | 62/96 | 3 | 0 |
| `freq_uncapped` | `0.10 log(1+c)` | 32.00 | 64 | 45.62 | 40.37 | **24.31** | 89.29 | 71.2% | 49/64 | 188 | 22 |
| `recency_exp` | `0.20 * 0.99^age` | 32.00 | 64 | 45.10 | 42.19 | **30.65** | 55.21 | 58.4% | 49/64 | **1,931** | **255** |

Two sharp systems findings emerge:

1. **Astra's capped TF-IDF pilot understated real user-visible impact on uncapped/recency policies.** On `topic` bursts (`scattered8`, `n=16`), `recency_exp` alone caused `16/16` corrupted states, `582` set changes, and `71` gold hit flips (even `single` deletions caused `147` set changes and `15` hit flips).
2. **Wide posting fan-out reverses the winner.** For `freq_uncapped` (`scattered8`, `topic`), `selective_jump` slows to `124.34 ms` vs `30.15 ms` for `selective_scan` because every dirty document carries `32` watch postings and triggers per-candidate SQLite seeks. Capping reinforcement (`freq_cap_h1`) trims viable candidates from `32.00` to `20.15` (`-37%`), keeping `selective_jump` **`2.3x` faster** than `selective_scan` overall at `T=2,048` and **`8.0x` faster** at `T=8,192`.

### 4.4 Real `LoCoMo` Non-Contiguous Session Deletions (Honest Negative Latency Result)

Source: `systems/results/exp2_locomo_real.json` (`10` isolated conversations, `40` session deletions per policy, `34/40` non-contiguous turn sets, `0` mismatches).

| Policy | `n` | Non-contig | `full` P50 ms | `scan` P50 ms | `jump` P50 ms | Avg edits | State err | Set diffs | Hit flips |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `recency_exp` (real hours) | 40 | 34 | 4.07 | 4.09 | 12.95 | 14.0 | 34/40 | 75/1,996 | 4 |
| `freq_cap_h1` | 40 | 34 | 3.51 | 3.56 | 7.51 | 26.6 | 37/40 | 159/1,996 | 13 |

On short real conversations (`~100-190` QAs) where deleting a full session triggers `14.0-26.6` cascading edits, Python-loop B-tree seeks cost more than scanning the entire `log` sequentially. This directly motivates a **hybrid dispatcher**: use `selective_jump` for long histories with small deletion sets and bounded watch lists; fall back to `selective_scan` on short histories (`T < 512`) or wide fan-out cascades.

### 4.5 End-to-End Cost, Write Amplification, Footprint, Concurrency, and Erasure

Source: `systems/results/exp3_endtoend_and_cost.json` and `systems/results/exp4_durability_erasure.json`.

- **End-to-end live search (`2,679` dense `384`-d API docs):**
  - Query embedding (`BAAI/bge-small-en-v1.5`): **`15.16 ms` P50** (RTX 3050 GPU), **`24.36 ms` P50** (CPU).
  - Top-32 candidate retrieval: **`FAISS IndexFlatIP` `0.118 ms`**, `NumPy` dot `0.130 ms`, **`sqlite-vec` `6.022 ms`**.
  - SQLite commit (`freq_cap_h1`, `WAL FULL`): `0.647 ms` (`no_idx`) vs `0.810 ms` (`jump_idx`), i.e., **`+0.163 ms` write overhead** (`+1.1%` of a GPU+`FAISS` query). For `freq_uncapped`: `0.728` -> `1.039 ms` (`+0.311 ms`).
- **Multi-tenant storage (`50` tenants x `500` reads, post-`wal_checkpoint(TRUNCATE)`):**
  - `no_idx` (sparse `doc_state` + `log`): `23.0-31.0 KB/tenant`.
  - `jump_idx` (`watch` + `winners`): **`211.8 KB/tenant`** (`freq_cap_h1`), `214.7 KB/tenant` (`freq_cap_h7`), `293.7 KB/tenant` (`freq_uncapped`), `297.5 KB/tenant` (`recency_exp`). Capping saves `28-29%` disk space over uncapped/recency indexes. A dense `int32` BLOB occupies `10.5 KB/tenant` at `N=2,679` but balloons to `390.6 KB/tenant` at `N=100,000` regardless of tenant activity.
- **Durability & `WAL` concurrency:** **`48/48`** intentional pre-commit rollback tests passed (4 policies x 4 modes x 3 deletion shapes). Across `4` unthrottled concurrent reader threads running **`12,927` queries** during `25` live `selective_jump` deletions: **`0` SQLite errors, `0` torn reads**, reader `P50=1.03 ms / P95=1.38 ms / P99=1.64 ms`, writer `P50=60.35 ms` (contention against 4 tight loops), and exact final state agreement with full replay.
- **On-disk binary canary audit (`turn_text` payload deleted + `wal_checkpoint(TRUNCATE)`):**
  - `secure_delete=OFF`: `before=1`, **`after_db_hits=1`**, `after_wal_hits=0`, residual SQL rows `0`.
  - `secure_delete=ON`: `before=1`, **`after_db_hits=0`**, `after_wal_hits=0`, residual `log`/`watch`/`winners` rows `0`.
  - `secure_delete=ON + VACUUM`: `before=1`, **`after_db_hits=0`**, `after_wal_hits=0`, residual SQL rows `0`.

### 4.6 Downstream LLM Answer Impact

- **Displaced dense API queries (`systems/results/exp5_api_llm.json`, local `Qwen/Qwen2.5-1.5B-Instruct`, fp16, greedy, counterbalanced):** `0/6` identical-context control diffs; across `12` selected displaced queries (`9` hit flips), **`9/12` answer diffs, `3/12` abstention flips, and `6/12` target-API mention flips** (5 losses, 1 gain going from oracle local fix to exact replay). Concrete cases: `hermline` flips from naming `hermline` to `"Insufficient evidence."`; `linkage_tree` flips from `"Insufficient evidence."` to recommending `linkage_tree`; `GraphicalLasso` shifts from grounded `GraphicalLasso` to unretrieved deprecated `GraphLassoCV`.
- **Three-family Kaggle dual-T4 evaluation (committed Phase 11, `results/phase11_llm_out/phase11_llm_out/phase11_llm_summary.json`, `432` generations):** `Qwen2.5-7B-Instruct`, `Mistral-7B-Instruct-v0.3`, and `Phi-3.5-mini-instruct` (**3.8B parameters**), all with **`0/12` identical-context control diffs**. On quality-preserving capped `LoCoMo` (`c1`, `n=15`): `7/15`, `8/15`, and `11/15` behavioral diffs (`1-2` abstention flips/model). On `phase9_gold_13` (`c2`, `n=13`): `2/13`, `10/13`, `9/13`. On `unfiltered_random_capped` (`c3`, `n=32`): `0/32`, `2/32`, `2/32`. **Overlap disclosure:** `('locomo_conv8', 'What kind of writing does Sam do to relax and cope with his health issues?')` (`q28`) appears in both `c1` and `c3` and is not counted as independent evidence. Manual correctness audit identifies `3` evidence-backed correctness/support flips (`c2 q649`, `c2 q306`, `c1 conv3 q135`), `3` abstention-vs-guess/qualifier flips, and `8` paraphrase/both-abstained wording diffs.

---

## 5. Practitioner Decision Matrix

| Regime | Choose | Reason |
|---|---|---|
| Long history (`T >= 1,024`), bounded bonus (`freq_cap`), small/single delete | `selective_jump` | `5.8x-61.2x` faster than full replay, `5.8x-13.2x` faster than linear scan; `+0.163 ms` write cost |
| Short history (`T < 512`, e.g., `LoCoMo` convs) or wide fan-out (`uncapped`/`recency` multi-turn) | `selective_scan` | Avoids B-tree posting fan-out and Python seek loops; zero extra index disk usage (`23-31 KB/tenant`) |
| Contiguous large bulk deletions / very low delete rate | `suffix` / `full` | Zero maintenance overhead on normal writes |
| Offline/in-memory fixed-shortlist analytics | `RawRows` / `CapIndex` | `RawRows` wins typical workloads up to `T=100k`; `CapIndex` wins past `4.7k-7.2k` lookups |
| Any privacy-sensitive SQLite deployment | `PRAGMA secure_delete=ON` + `wal_checkpoint(TRUNCATE)` | Overwrites freed B-tree pages (DB hits `1 -> 0`) and explicitly purges `watch`/`winners` |

---

## 6. Limitations and Threats to Validity

- **Frozen candidate shortlists:** Repair assumes fixed top-`32` static candidates per logged query. Live corpus inserts, deletions of *documents* (vs *reads*), embedding model swaps, or mutable HNSW/IVF ANN graphs lie outside exactness guarantees.
- **Generated vs organic search logs:** API documentation experiments use docstring first-paragraphs as queries and source-API identity as a proxy label on generated uniform/topic schedules; `LoCoMo` experiments use real multi-session conversations and real timestamps but replay evidence-linked QAs chronologically.
- **Dependent probes:** Held-out probe comparisons reuse the same probe pool within each history and should not be treated as independent trials.
- **Storage engine & OS:** Benchmarks ran single-machine on Windows NTFS; absolute `fsync` latencies differ on Linux `ext4` (reference pilot reported separately). `selective_jump` currently issues per-candidate Python SQLite queries; batching `winners` lookups in SQL or C would further lower `LoCoMo` and `scattered8` latency.
- **Operational trace sensitivity:** Exact unlearning requires keeping access logs (`log`, `winners`, `watch`), which are themselves sensitive state until deleted with `secure_delete=ON` and checkpointed.
- **No answer-level overclaiming:** Exact history fidelity guarantees *matching the counterfactual history*, not higher proxy Hit@k on every individual query.

---

## 7. Reproducibility

- Core engine & unit tests: `systems/readundo_store.py`, `systems/test_readundo_store.py` (`748` chained steps, `2,992` mode executions, `0` mismatches).
- Corpus builder & benchmarks: `systems/build_corpora.py`, `systems/bench_systems.py`, `systems/eval_api_llm.py`.
- Raw artifacts: `systems/results/exp1_repair_matrix.json`, `exp2_locomo_real.json`, `exp3_endtoend_and_cost.json`, `exp4_durability_erasure.json`, `exp5_api_llm.json`, `displaced_api_examples.json`.
- Offline interactive workbench (no remote requests): `systems/build_dashboard.py` -> `ReadUndo-Dashboard.html`.
- Earlier Phase 1-11 proofs & datasets: `PROOFS.md`, `docs/RESULTS.md`, `results/`.
