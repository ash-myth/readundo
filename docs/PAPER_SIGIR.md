# ReadUndo: Repairing Adaptive Retrieval Histories After a Deletion

**Target venue:** SIGIR / CIKM (applied retrieval systems).  
**Code and artifacts:** `systems/readundo_store.py`, `systems/verify_audit.py`, `systems/bench_systems.py`, `systems/bench_hybrid_and_mixed.py`, `systems/eval_api_llm.py`, `systems/results/*.json`, `ReadUndo-Dashboard.html`.

## Abstract

Some retrievers update a document's access count or last-access timestamp each time they return it. Deleting a prior search can therefore change which documents later searches would have retrieved, leaving indirect metadata and ranking drift even if every directly touched document is corrected. We study how to repair this state transactionally in a persistent SQLite store while keeping remaining queries, timestamps, and candidate shortlists fixed. **ReadUndoStore** implements full replay, suffix replay, a sparse sequential selective scan, and an indexed repair path backed by covering B-tree `watch` (potential replacements) and `winners` (historical wins) indexes with a min-heap over event IDs.

Across **1,760** verified policy and workload trials (**1,280** main matrix, **400** scaling, and **80** `LoCoMo` session-deletion trials), all repair paths matched full replay with **0** mismatches. In the main `1,280` trials (`163,840` dependent probe comparisons), an oracle that corrected only directly touched documents left different metadata in **`782`** cases (`61.1%`), changed at least one held-out top-4 set in **`262`** (`20.5%`), and changed the immediate next result in **`19`** (`1.48%`). On an `8,192`-read dense API benchmark (`BAAI/bge-small-en-v1.5`, capped one-win counts), indexed repair reduced median delete-plus-next-search time from **`33.54 ms`** (scan) and **`135.26 ms`** (full replay) to **`4.19 ms`** on disk `WAL FULL` (**`8.00x`** vs scan, **`32.26x`** vs full; **`1.93 ms`** in-memory, **`13.15x`** vs scan, **`61.18x`** vs full). Conversely, on short `LoCoMo` histories (`~100-190` reads) and wide-fan-out scattered deletions under uncapped counts or recency, indexed repair was slower than linear scanning because B-tree winner lookups exploded (`22,104-22,545` seeks/delete vs `1,509` for capped `h=1`). A dispatch-time hybrid router fit strictly on disjoint train seeds and conversations reduced held-out total latency **`1.36x`** vs always-scan and **`1.45x`** vs always-indexed, cutting P95 tail latency to **`31.55 ms`** (vs **`38.57 ms`** scan and **`95.14 ms`** indexed). Finally, empirical mixed read-plus-delete streams show that index maintenance dominates total wall-clock time on read-heavy workloads (`W=20-500` writes/delete) while cutting interactive deletion latency from **`19.03-34.38 ms`** to **`2.83-3.22 ms`** at `T=8,192`, clarifying that storing dependency indexes is a deletion-SLA and disk-footprint trade-off rather than a free speedup.

---

## 1. What a Deletion Should Restore

Consider a stateful documentation search assistant whose retriever boosts frequently or recently accessed APIs. A user deletes eight prior searches. The store deletes the log rows and corrects counters on every document those searches returned. Yet a ninth search can now surface a different fourth result; that replacement would have earned a counter increment of its own, propagating drift much later.

In a separate baseline Linux TF-IDF SQLite pilot (`2,710` API docs, `ext4`/`tmpfs`, `800` requests per storage run), deleting eight reads changed `14` subsequent ordered rankings. Both oracle local repair and exact replay hit `78/128` held-out queries, yet traded places on a Gumbel distribution query (`scipy.stats.gumbel_r`) and a nearest-neighbor interpolator (`NearestNDInterpolator`), showing that aggregate hit counts can mask which requests succeed.

We formalize a concrete deletion contract. A tenant supplies a set of read event IDs $D$. The reference execution starts from the same initial state, omits $D$, and processes every retained query at its original timestamp and order with fixed candidate lists. The store must match this reference in (a) ordered top-$k$ results for every retained read, (b) final sparse retrieval metadata, and (c) the result of a subsequent live search. Removing underlying source documents, regenerating user prompts, or retracting prior model outputs requires separate mechanisms.

We investigate three practical questions:
1. How often does correcting only directly touched documents leave stale metadata or altered rankings?
2. When can a persistent store avoid scanning later reads, and when does scanning win?
3. What storage, write-amplification, and mixed-stream costs does dependency indexing impose?

---

## 2. Prior Approaches

Historical what-if queries reconstruct database state under modifications to past update histories; Campbell, Arab, and Glavic [1] use program and data slicing to avoid redundant reenactment. In recommendation, Schelter, Ariannezhad, and de Rijke [2] maintain exact top-$k$ neighborhood indexes under user deletion (`caboose`). In agent memory, Orogat and Mansour [3] frame retrieval as a state-mutating operator and note derived salience as a deletion hazard; ChronoMem (Su et al. [4]) provides whole-memory version rollback; Yao et al. [5] perform provenance-guided replay across derived agent execution artifacts; Yu, Wang et al. [6] build typed memory-to-action provenance graphs for rollback repair; and Bemula (Xie et al. [7]) evaluates whether memory systems honor user deletion requests.

ReadUndo targets a narrower, complementary layer: **transactional repair of the ranked retrieval state itself under fixed queries, timestamps, and candidate lists**. Unlike whole-snapshot rollback, it preserves retained future searches after a deletion; unlike winner-only provenance, its `watch` index records *potential replacements* that never appeared in the original output.

---

## 3. Store Design and Repair Paths

### 3.1 Sparse Schema and Policies

`systems/readundo_store.py` partitions all tables by tenant (`u`) under SQLite `journal_mode=WAL`, `synchronous=FULL`, `PRAGMA busy_timeout=5000`, and configurable `PRAGMA secure_delete=ON|OFF`:

- `log(u, t, q, ts, w0, w1, w2, w3)` (`PRIMARY KEY (u, t) WITHOUT ROWID`): retained history and ordered top-4 winners.
- `doc_state(u, doc_id, cnt, last_t, last_ts)` (`PRIMARY KEY (u, doc_id) WITHOUT ROWID`): sparse metadata for documents actually retrieved by tenant `u` (replacing dense `4N`-byte BLOBs and corpus-wide Python bitmasks).
- `watch(u, doc_id, t)` (`PRIMARY KEY (u, doc_id, t) WITHOUT ROWID`, optional): maps each *viable* candidate document to events where it could reach top-$k$.
- `winners(u, doc_id, t, ts)` (`PRIMARY KEY (u, doc_id, t) WITHOUT ROWID`, optional): covering index for prefix count and predecessor timestamp queries.

Each event fixes 32 static candidates and their cosine scores, adding one deterministic bonus (ties favor lower `doc_id`):

| Policy | Bonus | Effect of a win | Avg watched candidates (API dense) |
|---|---|---|---:|
| `freq_cap_h1` | `min(0.10 log(1+c), 0.04)` | Increment raw count `c`; plateaus at `h=1` | `20.15` |
| `freq_cap_h7` | `min(0.02 log(1+c), 0.04)` | Increment raw count `c`; plateaus at `h=7` | `20.15` |
| `freq_uncapped` | `0.10 log(1+c)` | Increment raw count `c` | `32.00` |
| `recency_exp` | `0.20 * 0.99^age` | Overwrite `last_t`, `last_ts` | `32.00` |

For any nonnegative bonus bounded by $C$, any candidate with $v_{\text{base}} + C < v_4$ cannot enter the top four; equality cases stay in `watch` to preserve deterministic tie ordering.

### 3.2 Repair Algorithms and Exactness Invariant

All four repair modes execute inside a single `BEGIN IMMEDIATE ... COMMIT` transaction and roll back on exception:

- **`full`**: reads all tenant rows from `t=0`, replays forward, updates `log` and `doc_state`.
- **`suffix`**: recovers pre-`min(D)` state (undoing deleted and suffix counts from `doc_state`; reading prefix rows for `recency_exp`), then reranks every retained event after `min(D)`.
- **`selective_scan`**: tracks a sparse Python `set` of dirty document IDs and reuses stored winners whenever a row's viable candidate set is disjoint from `dirty`.
- **`selective_jump` (indexed repair)**: seeds a min-heap with $D$, pops event IDs in strictly ascending order, and queries `watch(u, doc_id, t)` once per dirty interval using a `pushed_from[doc_id]` upper bound so each posting is fetched at most once. Zero SQL reads occur on untouched suffix rows in `log`. Auxiliary mutations (`log`, `winners`, `watch`, `doc_state`) are buffered and applied **only after the heap drains**, so all lookups inside the loop read the clean pre-repair `winners` snapshot without double-applying deltas.

For capped bonuses, naive `LIMIT h` truncates the original count before applying a negative delta $\delta_d < 0$. `ReadUndoStore` instead queries up to $L = h + \max(0, -\delta_d)$ inside a subquery (since SQLite applies an outer `LIMIT` to the final single aggregate row [8]):

```sql
SELECT COUNT(*) FROM (
  SELECT 1 FROM winners WHERE u=? AND doc_id=? AND t<? LIMIT ?
);
```

Verified directly on SQLite `3.40.1` (`systems/verify_audit.py`): with `10` qualifying rows, outer `LIMIT 3` returns **`10`**, whereas subquery `LIMIT 3` returns **`3`**. On `h=1, delta=-2` with original counts `2`, `3`, and `10`, ranking effective counts are `0`, `1`, and `1`, persistent pre-query raw counts are `0`, `1`, and `8`, and final raw counts are `1`, `2`, and `9` (all matching clean rebuilds across all four tables).

Additional timeline invariants verified by `systems/verify_audit.py` (`48/48` randomized 4-table rebuild checks across `log`, `doc_state`, `watch`, and `winners`, plus targeted fixtures): rank-only swap `(0,1,2,3) -> (1,0,2,3)` with identical set membership, recency divergence that heals and recurs under tied timestamps, multiple deletions of the same document, and confirming deleted events are never reranked as retained.

Supporting theoretical bounds (overwrite-reset indexing, tight worst-case posting checks, $\ell_1$ noncontraction, $\Omega(T)$-bit history lower bound, and `RawRows`/`CapIndex` comparisons) are documented separately in `PROOFS.md`.

---

## 4. Evaluation

### 4.1 Environment, Corpora, and Timing Boundaries

- **Environment:** Windows NTFS, Python `3.10.11`, SQLite `3.40.1`, `NVIDIA GeForce RTX 3050 Laptop GPU` (4 GB VRAM). Disk runs use `WAL` and `synchronous=FULL`; in-memory runs (`:memory:`) are reported separately.
- **API documentation corpus (`2,679` real docs):** Extracted from installed `numpy 2.2.6` (`613`), `scipy 1.15.3` (`1,177`), `sklearn 1.7.2` (`523`), and `pandas 2.3.3` (`366`). Static top-4 proxy Hit@4 is `0.6338` (TF-IDF, `1` zero query) vs `0.7641` (`BAAI/bge-small-en-v1.5`).
- **Additional workloads:** `BEIR SciFact` (`5,183` docs, `bge-small-en-v1.5`) and `10` strictly isolated `LoCoMo` conversations (`1,977` evidence-linked QAs with parsed hourly timestamps, `Hit@4=0.380-0.534`).
- **Timing boundaries:** In `systems/bench_systems.py`, `pair_ms` spans `BEGIN IMMEDIATE` delete through the end of the next committed `search()` (two SQLite commits, excluding query embedding, vector search, seeding, and probe checks). All four algorithms ran on the **same `use_jump_index=True` schema** for fair algorithmic comparison. Separate deployment comparisons against a true scan-only (`use_jump_index=False`) store are reported in Section 4.6. Live embedding (`15.16 ms` GPU) is never folded into `4.19 ms` repair times.
- **Trial counts (`1,760` total, `0` mismatches):** `1,280` main matrix trials (`5` distinct seeds `[1001, 1002, 1003, 2001, 2002]`, `128` probes/trial) + `400` scaling trials (`2` seeds `[3001, 3002]`, `64` probes/trial) + `80` `LoCoMo` policy trials (`40` unique `(conv, session)` pairs across `2` policies).

### 4.2 How Often Does Local Repair Fail?

Oracle local repair sets exact post-deletion metadata for every document directly touched by deleted reads and leaves untouched documents unchanged (`1,280` main matrix trials, `163,840` dependent repeated probe comparisons):

| Outcome | Observations | Rate |
|---|---:|---:|
| Different final metadata state | `782 / 1,280` requests | `61.1%` |
| At least one held-out top-4 set difference | `262 / 1,280` requests | `20.5%` |
| Different immediate next ordered result | `19 / 1,280` requests | `1.48%` |
| Different held-out top-4 set | `2,553 / 163,840` comparisons | `1.56%` |
| Different held-out Hit@4 (`129` gains, `182` losses, oracle -> exact) | `311 / 163,840` comparisons | `0.19%` |

*(Rows answer distinct questions and are not nested stages of a single funnel. The baseline Linux TF-IDF pilot recorded `385/800` state errors [`99/400` `m=1`, `286/400` `m=8`], `2/800` next-search diffs, `106/102,400` set diffs, and `8/102,400` hit flips.)*

### 4.3 Full Scaling Curve (`T=256..8,192`, `freq_cap_h1`, `n=20`/row, unrounded ratios)

Source: `systems/results/exp1_repair_matrix.json`, recomputed via `systems/verify_audit.py` (`m=1`, uniform).

| Corpus | Mode | `T` | Full P50 | Suffix P50 | Scan P50 (P95) | Indexed P50 (P95) | Full/Idx | Scan/Idx | `Idx < Scan` | Postings | Seeks |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `api_bge` | Disk WAL | 256 | 12.61 | 11.98 | 10.24 (13.62) | 7.19 (10.32) | 1.75x | 1.42x | 19/20 | 10.6 | 70.6 |
| `api_bge` | Disk WAL | 1,024 | 20.32 | 15.60 | 10.26 (13.03) | 2.37 (5.97) | 8.58x | 4.33x | 20/20 | 43.8 | 199.7 |
| `api_bge` | Disk WAL | 2,048 | 37.15 | 27.32 | 13.18 (22.43) | 2.80 (15.21) | 13.29x | 4.71x | 18/20 | 85.7 | 233.1 |
| `api_bge` | Disk WAL | 4,096 | 121.73 | 46.82 | 23.01 (49.35) | 3.28 (14.78) | 37.08x | 7.01x | 19/20 | 339.1 | 1,055.2 |
| `api_bge` | Disk WAL | 8,192 | 135.26 | 103.67 | 33.54 (112.64) | **4.19 (29.89)** | **32.26x** | **8.00x** | 20/20 | 434.1 | 940.9 |
| `api_bge` | `:memory:` | 8,192 | 117.81 | 76.74 | 25.33 (42.44) | **1.93 (13.22)** | **61.18x** | **13.15x** | 19/20 | 434.1 | 940.9 |
| `scifact_bge` | Disk WAL | 8,192 | 120.89 | 92.63 | 30.27 (69.02) | **5.24 (11.29)** | **23.05x** | **5.77x** | 19/20 | 254.2 | 304.3 |
| `scifact_bge` | `:memory:` | 8,192 | 109.40 | 66.14 | 19.84 (33.66) | **2.74 (7.84)** | **39.91x** | **7.24x** | 20/20 | 254.2 | 304.3 |

On `api_bge` disk at `T=8,192`, indexed repair avoided `94.8%` of suffix `log` row reads and skipped `99.4%` of rerankings (`96.7%` / `99.9%` on `SciFact`).

### 4.4 Comparable Policy Breakdown (`api_bge`, `T=2,048`, Disk WAL, separated by shape)

Notice that capped policies used seeds `[1001, 1002, 1003]` (`n=48`, `6,144` probes) while uncapped/recency used seeds `[2001, 2002]` (`n=32`, `4,096` probes).

| Shape | Policy | `n` | Probes | Scan P50 | Indexed P50 | `Idx < Scan` | Postings | Seeks | Set diffs (%) | Hit flips (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `single` | `freq_cap_h1` | 48 | 6,144 | 11.14 | **2.42** | 46/48 | 58.1 | 114.0 | 0 (0.00%) | 0 (0.00%) |
| `single` | `freq_cap_h7` | 48 | 6,144 | 11.69 | **3.74** | 47/48 | 64.6 | 483.9 | 1 (0.02%) | 0 (0.00%) |
| `single` | `freq_uncapped` | 32 | 4,096 | **12.37** | 16.77 | 10/32 | 181.5 | 3,740.0 | 8 (0.20%) | 1 (0.02%) |
| `single` | `recency_exp` | 32 | 4,096 | 19.23 | **7.29** | 24/32 | 425.3 | 3,301.8 | 385 (9.40%) | 45 (1.10%) |
| `scattered8` | `freq_cap_h1` | 48 | 6,144 | 20.59 | **14.21** | 37/48 | 541.4 | 1,508.6 | 13 (0.21%) | 1 (0.02%) |
| `scattered8` | `freq_cap_h7` | 48 | 6,144 | **22.54** | 28.69 | 17/48 | 560.4 | 3,917.3 | 2 (0.03%) | 0 (0.00%) |
| `scattered8` | `freq_uncapped` | 32 | 4,096 | **32.64** | 126.73 | 0/32 | 1,394.7 | 22,104.0 | 180 (4.39%) | 21 (0.51%) |
| `scattered8` | `recency_exp` | 32 | 4,096 | **46.58** | 153.30 | 2/32 | 3,294.8 | 22,545.2 | **1,546 (37.74%)** | **210 (5.13%)** |

Winner-lookup seeks explain the reversal directly: under `scattered8`, `freq_uncapped` and `recency_exp` trigger `22,104` and `22,545` SQLite seeks per deletion versus `1,509` for `freq_cap_h1`.

### 4.5 Session Deletion in Isolated `LoCoMo` Conversations

Across `10` isolated conversations (`40` unique `(conv, session)` pairs, `34` non-contiguous; repeated across `2` policies = **`80` policy trials, `68` non-contiguous**), membership assigns a QA read event to every session in `qa.ev_sessions`. Example: `conv-26 session 1` removes positions `[0, 1, 2, 3, 27, 77, 86, 90, 115]`, retaining intervening `t=4` (`ev_sessions=[2]`, `ts_hr=468055.850`) between removed `t=3` (`467648.500`) and `t=27` (`468845.317`). **Source conversation turns remain searchable**; this experiment measures read-history metadata repair, not deletion of source text.

| Policy | Trials | Non-contig | Full P50 | Scan P50 | Indexed P50 | State err | Set diffs | Hit flips |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `recency_exp` (real hours) | 40 | 34 | **4.07 ms** | 4.09 ms | 12.95 ms | 34/40 | 75/1,996 | 4/1,996 |
| `freq_cap_h1` | 40 | 34 | **3.51 ms** | 3.56 ms | 7.51 ms | 37/40 | 159/1,996 | 13/1,996 |

Full replay wins on short histories (`~100-190` reads) with large cascades (`avg_edits=14.0-26.6`), beating scan by `0.02-0.05 ms` and indexed repair by `2.1x-3.2x`. Notably, `freq_cap_h1` produced *more* changed probe sets than `recency_exp` here, reversing the API ordering: policy sensitivity is workload-dependent.

### 4.6 Held-Out Hybrid Router, Live Fallback, and Empirical Mixed-Stream Break-Even

Source: `systems/results/exp6_hybrid_and_breakeven.json`.

**Held-out dispatch-time router.** Entire independent seeds (`{1001, 1002, 2001, 3001}` + `LoCoMo` `conv-26..44`, `n=980`) formed the train split; disjoint seeds (`{1003, 2002, 3002}` + `conv-47..50`, `n=580`) formed the held-out test split. Using only dispatch-time information (`suffix_span`, `m`, `policy`), the rule learned strictly on train (`min_suffix_span=128`, `freq_cap_h1 max_m=8`, `allow h7 m=1=True`, `allow recency m=1=False`) achieved on held-out test:

| Split | `n` | Picked Jump | Always-Scan Total | Always-Jump Total | Hybrid Total | Hybrid vs Scan | Hybrid vs Jump | P95 (Scan / Jump / Hybrid) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Held-out (all) | 580 | 257/580 | 8,128.7 ms | 8,651.2 ms | **5,975.0 ms** | **1.36x** | **1.45x** | 38.57 / 95.14 / **31.55 ms** |

**Live mid-repair fallback (`seek_budget=1,500`, charging BOTH discarded heap work and fallback scan, `0` mismatches, `T=2,048` `scattered8`):** `freq_cap_h1` (`2/8` fell back): `scan 17.40` / `jump 10.05` / **`fallback 10.41 ms`**; `freq_uncapped` (`8/8`): `24.53` / `128.50` / **`31.50 ms`** (`4.1x` faster than always-jump); `recency_exp` (`8/8`): `33.54` / `131.67` / **`44.79 ms`** (`2.9x` faster than always-jump).

**Empirical mixed-stream break-even (`no_idx + scan` vs `jump_idx + jump`, identical streams on separate SQLite files, `WAL FULL`, `freq_cap_h1`):**

| `T_start` | `W` writes/del | `no_idx` Total (del P50, KiB) | `jump_idx` Total (del P50, KiB) | Faster total |
|---:|---:|---|---|---|
| 2,048 | 20 | **98.1 ms** (9.86 ms, 100.0 KiB) | 99.4 ms (2.12 ms, 788.0 KiB) | `no_idx` |
| 2,048 | 500 | **946.1 ms** (10.37 ms, 156.0 KiB) | 1,497.1 ms (1.34 ms, 1,476.0 KiB) | `no_idx` |
| 8,192 | 20 | **137.0 ms** (14.88 ms, 284.0 KiB) | 139.1 ms (2.89 ms, 2,972.0 KiB) | `no_idx` (tie) |
| 8,192 | 100 | **263.9 ms** (19.03 ms, 292.0 KiB) | 308.9 ms (2.83 ms, 3,040.0 KiB) | `no_idx` |
| 8,192 | 250 | **515.4 ms** (33.14 ms, 304.0 KiB) | 698.3 ms (3.22 ms, 3,196.0 KiB) | `no_idx` |
| 8,192 | 500 | **792.9 ms** (34.38 ms, 328.0 KiB) | 1,420.8 ms (6.35 ms, 3,456.0 KiB) | `no_idx` |

This corrects naive additive break-even estimates (which would suggest `~180` writes/delete from isolated `500`-read commits and `8,192`-read deletions): in actual mixed `8,192`-read streams, maintaining `watch`+`winners` costs more total stream time across all tested `W >= 20` and uses **`10.5x` more disk** (`284 -> 2,972 KiB`), while cutting interactive **deletion latency** by **`5.1x-10.3x`**.

### 4.7 Separate Query Pipeline Costs, Storage (`KiB`), Concurrency, and Scoped File Checks

- **Pipeline stages (`2,679` dense 384-d API docs; reported separately, not summed as a measured p50):** query embedding (`bge-small-en-v1.5`) `15.161 ms` GPU / `24.356 ms` CPU; top-32 retrieval `0.118 ms` (`FAISS IndexFlatIP`), `0.130 ms` (`NumPy`), `6.022 ms` (`sqlite-vec`); `500`-read SQLite commit `0.647 ms` (`no_idx`) vs `0.810 ms` (`jump_idx`, `h=1`), `0.728` vs `1.039 ms` (`uncapped`).
- **Settled footprint (`50` tenants x `500` reads, post-checkpoint, binary `KiB = bytes / 1024`):** `no_idx` `28.48 KiB/tenant` (`h=1`), `31.04` (`h=7`), `23.04` (`uncapped`), `26.48` (`recency`); `jump_idx` **`211.84 KiB/tenant`** (`h=1`, `7.44x`), `214.72` (`h=7`), `293.68` (`uncapped`), `297.52` (`recency`).
- **Concurrency & rollback:** `48/48` injected pre-commit failures rolled back across all 4 policies x 4 modes x 3 shapes. A `4`-thread stress run (`12,927` queries during `25` live deletes, **two separate `SELECT`s without `BEGIN`**) reported `0` errors (`P50=1.03 ms`, `P95=1.38 ms`, writer `P50=60.35 ms`). A follow-up **explicit `BEGIN` read-snapshot check** verifying exact `SUM(log) == doc_state` inside one snapshot passed **`117/117`** full-log checks with `0` errors (`P50=83.43 ms`, `P95=95.59 ms`). Power-loss recovery was not tested.
- **Scoped binary canary scan:** `PRAGMA wal_checkpoint(TRUNCATE)` returned `(0, 0, 0)` for both `secure_delete=OFF` and `ON` (`wal_bytes=0`). With `OFF`, the deleted canary remained once in the DB file (`0` residual SQL rows). With `ON`, no canary bytes remained in the inspected DB or WAL files (`0` residual `log`, `watch`, or `winners` rows). Per SQLite documentation [9], this checks only one marker in those files and does not establish physical erasure across shadow tables, snapshots, backups, or derived caches.

### 4.8 Downstream Behavior

- **Displaced dense API queries (`systems/results/exp5_api_llm.json`, `Qwen/Qwen2.5-1.5B-Instruct`, fp16, greedy, counterbalanced):** `0/6` identical-context control diffs; across `12` selected displaced queries (`9` hit flips), `9/12` answer diffs, `3/12` abstention flips, and `6/12` target-API mention flips (`5` losses, `1` gain oracle->exact), e.g., `hermline` flipping to `"Insufficient evidence."`, `linkage_tree` flipping from `"Insufficient evidence."` to recommending `linkage_tree`, and `GraphicalLasso` falling back to unretrieved `GraphLassoCV`.
- **Three-family Kaggle dual-T4 study (`results/phase11_llm_out/phase11_llm_out/phase11_llm_summary.json`, `432` generations):** `Qwen2.5-7B-Instruct`, `Mistral-7B-Instruct-v0.3`, and `Phi-3.5-mini-instruct` (**3.8B**), all `0/12` on identical-context controls. Selected capped `LoCoMo` (`c1`, `n=15`): `7/15`, `8/15`, `11/15` diffs; `phase9_gold_13` (`c2`, `n=13`): `2/13`, `10/13`, `9/13`; random capped (`c3`, `n=32`): `0/32`, `2/32`, `2/32`. One question (`locomo_conv8 q28`) overlaps between `c1` and `c3` and is not counted as independent evidence. Target mention and output-string differences measure behavioral divergence rather than factual correctness.

---

## 5. Deployment Implications and Limitations

Decide **whether to maintain dependency indexes** separately from **how to execute a single deletion**:

- **Short histories (`LoCoMo`, `T~100-190`) or read-heavy batch workloads:** keep a scan-only store (`no_idx`, `28.5 KiB/tenant` at 500 reads) and run replay or `selective_scan`.
- **Long histories (`T>=2,048`) with strict deletion SLAs and bounded reinforcement:** maintain `watch`+`winners` (`10.5x` disk at `T=8,192`) and route each deletion via a dispatch-time hybrid (with optional `seek_budget` fallback) so `freq_cap_h1` single/small deletes run in `2-4 ms` while wide cascades fall back cleanly to `selective_scan`.

Key limitations: frozen top-32 candidate lists (no live corpus insertions, document deletions, or mutable ANN graphs); single-machine Windows NTFS timings (not directly comparable to Linux `ext4`); dependent repeated probes; proxy API-origin relevance; read-history deletion leaves source `LoCoMo` turns searchable; and keeping replay/watch metadata retains sensitive operational state requiring `secure_delete=ON` and checkpointing.

---

## References

1. Felix S. Campbell, Bahareh Sadat Arab, and Boris Glavic. [Efficient Answering of Historical What-if Queries](https://arxiv.org/abs/2203.12860). arXiv:2203.12860, 2022.
2. Sebastian Schelter, Mozhdeh Ariannezhad, and Maarten de Rijke. [Forget Me Now: Fast and Exact Unlearning in Neighborhood-based Recommendation](https://doi.org/10.1145/3539618.3591989). ACM SIGIR, 2023.
3. Abdelghny Orogat and Essam Mansour. [Is Agent Memory a Database? Rethinking Data Foundations for Long-Term AI Agent Memory](https://arxiv.org/abs/2605.26252). arXiv:2605.26252, 2026.
4. Yongye Su, Wujiang Xu, Chaoji Zuo, and Elisa Bertino. [ChronoMem: Version Control and Semantic Rollback for Large Language Model Agent Memory](https://arxiv.org/abs/2607.27773). arXiv:2607.27773, 2026.
5. Chao Yao, Yangbo Wei, Zhen Huang, et al. [Forgetting Without Restarting: Execution-State Unlearning for Stateful LLM Agents](https://arxiv.org/abs/2609.04875). arXiv:2609.04875, 2026.
6. Caili Yu, Yiqi Wang, Jiaqi Zhang, Yiqun Duan, Mingkai Zheng, Zhangkai Wu, Kaize Shi, and Taotao Cai. [From Faulty Memories to Corrected Actions: Dependency-Guided Rollback Repair for Memory-Augmented Agents](https://arxiv.org/abs/2608.10502). arXiv:2608.10502, 2026.
7. Bofan Xie, Chaokun Wang, Guanchen Ge, Songyao Wang, Fang Niu, Hang Zhang, and Wei Wang. [Can Agents Forget When Asked? A Benchmark for Memory Unlearning in LLM Agents](https://arxiv.org/abs/2610.18052). arXiv:2610.18052, 2026.
8. SQLite. [SELECT and the LIMIT Clause](https://www.sqlite.org/lang_select.html#limitoffset).
9. SQLite. [PRAGMA secure_delete](https://www.sqlite.org/pragma.html#pragma_secure_delete).
