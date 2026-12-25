# ReadUndo: Repairing Adaptive Retrieval Histories After a Deletion

**Target venue:** SIGIR 2027 (full paper, anonymous ACM `sigconf`, 9 pages excluding references and generative AI disclosure).

## Abstract

Retrievers that update access counts or timestamps can retain indirect effects of a deleted search. We study how to restore the ordered results and retrieval metadata that replay would produce after omitting selected reads, with fixed queries, timestamps, and candidate lists. **ReadUndoStore** records both prior winners and candidates that could replace them. Its SQLite implementation supports sequential and indexed repair within one transaction. The repair paths agreed with replay across **1,760** reported trials. In **1,280** main trials, correcting only directly touched documents left different metadata in **61.1%** of requests, while the immediate next ranking differed in **1.48%**. On a disk-backed API workload with `8,192` reads and capped frequency reinforcement, indexing reduced median deletion plus the next cached-candidate search from **`33.54` to `4.19 ms`** relative to a selective scan. Scanning was faster on short conversational histories. In eight mixed-workload configurations (`T=2,048` and `T=8,192`, `W=20-500` writes per deletion), maintaining the index reduced median deletion time (`14.88-34.38 ms` without indexes vs `2.83-6.35 ms` with indexes at `T=8,192`) but increased total elapsed time and storage. These results distinguish the latency of an individual deletion from the cost of supporting it over a workload.

---

## 1. What a Deletion Should Restore

Consider a search assistant that ranks API documentation and reinforces returned documents. Suppose a short trace starts with read $t_0$ returning `{A, C, D, E}` (boosting `A`), followed by read $t_1$ where `A` beats a previously unreturned loser `B` by a margin smaller than `A`'s reinforcement bonus, and finally read $t_2$ where `B` competes closely with `F`. If the user deletes $t_0$, restoring only the counts of documents touched by $t_0$ fixes `A` after $t_1$, yet misses that `B` would have displaced `A` at $t_1$, earned a win, and displaced `F` at $t_2$. A former loser that never appeared in the original output becomes the carrier of indirect drift.

In a separate baseline Linux TF-IDF SQLite pilot (`2,710` API docs, `ext4`/`tmpfs`, `800` requests per storage run), deleting eight reads changed `14` subsequent ordered rankings. Both oracle local repair and exact replay hit `78/128` held-out queries, yet traded places on a Gumbel distribution query (`scipy.stats.gumbel_r`) and a nearest-neighbor interpolator (`NearestNDInterpolator`), showing that aggregate hit counts can mask which requests succeed.

We study a specific deletion contract. A tenant supplies a set of read event IDs $D$. The reference execution starts from the same initial state, omits $D$, and processes every retained query at its original timestamp and order with fixed candidate lists. We seek the same ordered results for retained reads, the same retrieval metadata, and the same next live search result. Removing source documents themselves, regenerating future user prompts, or retracting previous outputs requires separate mechanisms.

We ask three practical questions:
1. How often does correcting only directly touched documents fail?
2. When can the store avoid scanning later reads, and when does scanning win?
3. What storage and write overhead does maintaining dependency indexes impose over a workload?

---

## 2. Prior Approaches

Historical what-if queries reconstruct a database under modifications to its update history. Campbell, Arab, and Glavic [1] use program and data slicing to avoid unnecessary work in that reconstruction. In recommendation, Schelter, Ariannezhad, and de Rijke [2] maintain exact top-$k$ neighborhood updates after user removal (`caboose`). In agent memory, Orogat and Mansour [3] describe retrieval as a state update and identify derived salience as a deletion concern. ChronoMem (Su et al. [4]) supports rollback to earlier memory snapshots. Yao et al. [5] study provenance-guided replay across derived agent execution artifacts, Yu et al. [6] build typed memory-to-action provenance graphs for rollback repair, and Bemula (Xie et al. [7]) evaluates whether agent memory honors deletion requests.

ReadUndo focuses on the ranked retrieval step itself with fixed queries, timestamps, and candidate lists. Its `watch` index records candidates that could become winners, including candidates that never appeared in the original output. This narrow scope lets us evaluate the cost of transactionally repairing counts, timestamps, and retained rankings against a replay reference.

---

## 3. Store and Repair Paths

### 3.1 State and Ranking

`systems/readundo_store.py` partitions tables by tenant (`u`) under SQLite `WAL` (`synchronous=FULL`, `PRAGMA busy_timeout=5000`, configurable `PRAGMA secure_delete=ON|OFF`). The `log` table stores event ID, query reference, timestamp, and four ordered winners; sparse `doc_state` stores raw counts and last-access timestamps only for retrieved documents (replacing dense `4N`-byte BLOBs and corpus-wide bitmasks). Two optional covering B-tree indexes support historical lookup: `watch(u, doc_id, t)` maps each viable document to events where it could enter top-$k$, and `winners(u, doc_id, t, ts)` records when each document actually won.

Each event fixes 32 static candidates and their cosine scores, adding one deterministic bonus (ties favor lower `doc_id`):

| Policy | Bonus | Effect of a win | Avg watched candidates |
|---|---|---|---:|
| `freq_cap_h1` | `min(0.10 log(1+c), 0.04)` | Increment raw count `c`; saturates at `h=1` | `20.15` |
| `freq_cap_h7` | `min(0.02 log(1+c), 0.04)` | Increment raw count `c`; saturates at `h=7` | `20.15` |
| `freq_uncapped` | `0.10 log(1+c)` | Increment raw count `c` | `32.00` |
| `recency_exp` | `0.20 * 0.99^age` | Overwrite `last_t`, `last_ts` | `32.00` |

For any nonnegative bonus bounded by $C$, candidates with $v_{\text{base}} + C < v_4$ cannot enter the top four; equality cases remain in `watch` to preserve tie order. Uncapped frequency watches all 32 candidates.

### 3.2 Repair Algorithms and Exactness

All four paths execute inside one `BEGIN IMMEDIATE ... COMMIT` transaction and roll back on failure:

- **`full`**: replays the complete log from `t=0`.
- **`suffix`**: recovers pre-`min(D)` state and reranks every retained event after `min(D)`.
- **`selective_scan`**: tracks a sparse `set` of dirty document IDs and reuses stored winners when no viable candidate is affected.
- **`selective_jump` (indexed repair)**: seeds a min-heap with $D$, pops event IDs strictly ascending, fetches `watch` postings once per dirty interval via an upper-bound guard, and evaluates viable candidates against the clean pre-repair `winners` snapshot (deferring all table mutations until the heap drains). The indexed path can avoid scanning the entire suffix, though a visited row may still need no edit, and posting reads, winner lookups, log rows examined, and writes are distinct work counters.

For capped bonuses saturating at $h$, limiting the inner `winners` subquery to $L = h + \max(0, -\delta_d)$ avoids truncating the original count before subtracting a negative counterfactual delta $\delta_d$ while keeping persistent raw counts exact (SQLite applies an outer `LIMIT` only to the single aggregate result row [8]). Full subquery verification fixtures (`orig=2, 3, 10`, `delta=-2`, SQLite `3.40.1`, and `48/48` four-table rebuild equality checks) are included in the reproducibility artifact (`systems/verify_audit.py`). Supporting formal bounds are documented in `PROOFS.md`.

---

## 4. Evaluation

### 4.1 Environment, Corpora, and Timing Boundaries

The primary environment used Windows NTFS, SQLite `3.40.1`, Python `3.10.11`, and an RTX 3050 Laptop GPU (`4 GB` VRAM). Disk experiments used `WAL` and `synchronous=FULL`; in-memory runs (`:memory:`) are reported separately. The API catalog contains `2,679` docstrings extracted from `numpy 2.2.6`, `scipy 1.15.3`, `sklearn 1.7.2`, and `pandas 2.3.3` (static proxy `Hit@4`: `0.6338` TF-IDF, `0.7641` `BAAI/bge-small-en-v1.5`). Additional workloads use `5,183` `SciFact` documents and ten isolated `LoCoMo` conversations (`1,977` evidence-linked QAs with parsed hourly timestamps).

The `1,760` reported trials comprise `1,280` main matrix trials (`5` distinct seeds, `128` probes/trial), `400` scaling trials (`2` seeds, `64` probes/trial), and `80` `LoCoMo` policy trials (`40` unique `(conv, session)` pairs across two policies). All paths agreed with replay (`0` mismatches). `pair_ms` spans `BEGIN IMMEDIATE` delete through the end of the next cached-candidate `search()` commit, excluding query embedding, vector retrieval, seeding, and probe checks. All four algorithms ran on the same `use_jump_index=True` schema for common-index comparison; deployment comparisons against a scan-only (`use_jump_index=False`) store appear in Section 4.6.

**Note on `SciFact` scaling relevance fields:** all `200` `SciFact` scaling rows encode `dense_hits=0` and `exact_hits=0` because the self-origin identity test used for API docstrings (`doc_id == query_id`) does not apply to BEIR `SciFact` (whose relevance lives in external qrels). Relevance is therefore unavailable for those rows, and we use `SciFact` scaling strictly for latency measurement.

### 4.2 How Often Does Local Repair Fail?

Oracle local repair sets exact post-deletion metadata for every document touched directly by deleted reads and leaves all other documents unchanged (`1,280` main matrix trials, `163,840` dependent probe comparisons):

| Outcome | Observations | Rate |
|---|---:|---:|
| Different final state | `782 / 1,280` requests | `61.1%` |
| At least one held-out top-4 set difference | `262 / 1,280` requests | `20.5%` |
| Different immediate next ordered result | `19 / 1,280` requests | `1.48%` |
| Different held-out top-4 set | `2,553 / 163,840` comparisons | `1.56%` |
| Different held-out Hit@4 (`129` gains, `182` losses, oracle -> exact) | `311 / 163,840` comparisons | `0.19%` |

### 4.3 Scaling Curve (`freq_cap_h1`, `m=1`, uniform, `n=20`/row, unrounded ratios)

| Corpus | Mode | `T` | Full P50 | Suffix P50 | Scan P50 (P95) | Indexed P50 (P95) | Full/Idx | Scan/Idx | `Idx < Scan` | Postings | Seeks |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `api_bge` | Disk WAL | 256 | 12.61 | 11.98 | 10.24 (13.62) | 7.19 (10.32) | 1.75x | 1.42x | 19/20 | 10.6 | 70.6 |
| `api_bge` | Disk WAL | 1,024 | 20.32 | 15.60 | 10.26 (13.03) | 2.37 (5.97) | 8.58x | 4.33x | 20/20 | 43.8 | 199.7 |
| `api_bge` | Disk WAL | 2,048 | 37.15 | 27.32 | 13.18 (22.43) | 2.80 (15.21) | 13.29x | 4.71x | 18/20 | 85.7 | 233.1 |
| `api_bge` | Disk WAL | 4,096 | 121.73 | 46.82 | 23.01 (49.35) | 3.28 (14.78) | 37.08x | 7.01x | 19/20 | 339.1 | 1,055.2 |
| `api_bge` | Disk WAL | 8,192 | 135.26 | 103.67 | 33.54 (112.64) | **4.19 (29.89)** | **32.26x** | **8.00x** | 20/20 | 434.1 | 940.9 |
| `api_bge` | `:memory:` | 8,192 | 117.81 | 76.74 | 25.33 (42.44) | **1.93 (13.22)** | **61.18x** | **13.15x** | 19/20 | 434.1 | 940.9 |
| `scifact_bge` (latency only) | Disk WAL | 8,192 | 120.89 | 92.63 | 30.27 (69.02) | **5.24 (11.29)** | **23.05x** | **5.77x** | 19/20 | 254.2 | 304.3 |
| `scifact_bge` (latency only) | `:memory:` | 8,192 | 109.40 | 66.14 | 19.84 (33.66) | **2.74 (7.84)** | **39.91x** | **7.24x** | 20/20 | 254.2 | 304.3 |

At `T=8,192` on `api_bge` disk, indexed repair avoided `94.8%` of suffix `log` row reads and skipped `99.4%` of rerankings (`96.7%` / `99.9%` on `SciFact`).

### 4.4 Policy Comparison and Absolute Quality (`api_bge`, `T=2,048`, Disk WAL)

Capped policies used seeds `[1001, 1002, 1003]` (`n=48` per shape), while uncapped and recency used `[2001, 2002]` (`n=32` per shape). Combined absolute proxy `Hit@4` (static -> counterfactual) across `single` + `scattered8`: **`freq_cap_h1`** `78.91% -> 66.66%` (`12,288` probes), **`freq_cap_h7`** `78.91% -> 68.30%` (`12,288`), **`freq_uncapped`** `75.78% -> 13.26%` (`8,192`), **`recency_exp`** `75.78% -> 48.27%` (`8,192`). High displacement alone does not reflect whether the configuration maintains strong absolute relevance.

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

### 4.5 Session Deletion in Isolated `LoCoMo` Conversations

Across `10` isolated conversations (`40` unique `(conv, session)` pairs, `34` non-contiguous; repeated across two policies = `80` policy trials, `68` non-contiguous), membership assigns a QA read event to every session in `qa.ev_sessions` (e.g., `conv-26 session 1` removes `[0, 1, 2, 3, 27, 77, 86, 90, 115]`, retaining `t=4` in session 2). **Source conversation turns remain searchable**; this experiment evaluates read-history metadata repair only.

| Policy | Trials | Non-contig | Full P50 | Suffix P50 | Scan P50 | Indexed P50 | State err | Set diffs | Hit flips |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `recency_exp` | 40 | 34 | 4.07 ms | **3.98 ms** | 4.09 ms | 12.95 ms | 34/40 | 75/1,996 | 4/1,996 |
| `freq_cap_h1` | 40 | 34 | **3.51 ms** | 3.59 ms | 3.56 ms | 7.51 ms | 37/40 | 159/1,996 | 13/1,996 |

Sequential methods are within `0.02-0.05 ms` of one another and substantially faster than indexed repair on these short histories (`~100-190` reads).

### 4.6 Routing Comparison and Mixed Workload Costs

**Offline routing comparison (`systems/readundo_router_audit.py`).** Using paired timings from the `1,560` disk observations (`1,280` main, `200` disk scaling, `80` `LoCoMo`; excluding `200` in-memory scaling rows), we assigned entire seeds and conversations to training (`980`) or evaluation (`580`). Routing estimates exclude dispatcher overhead. The original hybrid selects indexed repair for sufficiently long spans (`>=128`; using `hist_len` as the dispatch feature on `LoCoMo`) under `freq_cap_h1` with `m <= 8` or `freq_cap_h7` with `m=1`, and scans otherwise. We also evaluated an exploratory, post-hoc **policy-only baseline**: on training rows only, sum scan and indexed times per policy and pick the cheaper path for all evaluation rows under that policy (selecting indexed repair for both capped policies and scanning for uncapped frequency and recency).

| Rule | Indexed requests | Total ms | Median ms | P95 ms |
|---|---:|---:|---:|---:|
| Always scan | 0 | 8,128.67 | 9.54 | 38.57 |
| Always index | 580 | 8,651.24 | 4.23 | 95.14 |
| Original hybrid | 257 | 5,975.01 | 5.30 | 31.55 |
| Policy-only (exploratory) | 500 | **5,303.57** | **4.21** | **31.54** |

The simpler policy-only rule achieved **`11.24%`** lower aggregate latency than the hybrid with effectively equal P95, disagreeing on `243` requests and choosing the faster measured path on `204` of them. Per held-out source (`main n=448`: scan `5,883.33`, indexed `7,510.51`, hybrid `4,955.82`, policy-only `4,305.71`; `scale n=100`: `2,114.80`, `796.07`, `862.78`, `796.07`; `locomo n=32`: `130.54`, `344.66`, `156.42`, `201.79`), the policy-only rule won on both larger components while losing to scan/hybrid on short `LoCoMo` histories. Because evaluation spans three held-out trace seeds and four conversations with repeated observations, this comparison is descriptive rather than a universal deployment rule.

**Separate live fallback timing (`seek_budget=1,500`, `T=2,048` `scattered8`, `n=8`/policy, `0` mismatches):** charging both discarded heap work and the fallback scan, `freq_cap_h1` (`2/8` fell back) had median `10.41 ms` vs `10.05` indexed / `17.40` scan; `freq_uncapped` (`8/8`) `31.50` vs `128.50` / `24.53`; `recency_exp` (`8/8`) `44.79` vs `131.67` / `33.54`. The fallback never beat the better fixed path's median; its role is limiting tail jumps when the wrong path is selected.

**Mixed workload costs (`no_idx + scan` vs `jump_idx + jump`, separate SQLite files, `WAL FULL`, `freq_cap_h1`, `4` cycles at `T=2,048`, `3` cycles at `T=8,192`):**

| `T_start` | `W` writes/del | `no_idx` Total (del P50, KiB) | `jump_idx` Total (del P50, KiB) | Del ratio | Total diff (`idx - no_idx`) |
|---:|---:|---|---|---:|---:|
| 2,048 | 20 | 98.12 ms (9.86 ms, 100.0) | 99.43 ms (2.12 ms, 788.0) | 4.65x | +1.31 ms |
| 2,048 | 100 | 253.60 ms (11.00 ms, 108.0) | 305.90 ms (1.72 ms, 912.0) | 6.40x | +52.30 ms |
| 2,048 | 250 | 502.00 ms (8.68 ms, 128.0) | 671.70 ms (0.77 ms, 1,116.0) | 11.27x | +169.70 ms |
| 2,048 | 500 | 946.10 ms (10.37 ms, 156.0) | 1,497.10 ms (1.34 ms, 1,476.0) | 7.74x | +551.00 ms |
| 8,192 | 20 | 137.02 ms (14.88 ms, 284.0) | 139.06 ms (2.89 ms, 2,972.0) | 5.15x | +2.04 ms |
| 8,192 | 100 | 263.93 ms (19.03 ms, 292.0) | 308.86 ms (2.83 ms, 3,040.0) | 6.72x | +44.93 ms |
| 8,192 | 250 | 515.38 ms (33.14 ms, 304.0) | 698.31 ms (3.22 ms, 3,196.0) | 10.29x | +182.93 ms |
| 8,192 | 500 | 792.88 ms (34.38 ms, 328.0) | 1,420.84 ms (6.35 ms, 3,456.0) | 5.41x | +627.96 ms |

No total-time crossover was observed across tested cells; at `W=20`, `T=8,192` the total elapsed difference was just `2.04 ms`. Given only three cycles per cell at `T=8,192` (four at `2,048`), these results are descriptive and do not establish statistical separation or a guaranteed SLA.

### 4.7 Separate Pipeline Stages, Storage, Transaction Checks, and Downstream Behavior

- **Pipeline stages (`2,679` dense 384-d API docs, reported separately):** query embedding (`bge-small-en-v1.5`) `15.161 ms` GPU / `24.356 ms` CPU; top-32 retrieval `0.118 ms` (`FAISS IndexFlatIP`), `0.130 ms` (`NumPy`), `6.022 ms` (`sqlite-vec`); `500`-read commit `0.647` vs `0.810 ms` (`h=1`), `0.728` vs `1.039 ms` (`uncapped`).
- **Settled footprint (`50` tenants x `500` reads, binary `KiB = bytes / 1024`):** `no_idx` `28.48 KiB/tenant` (`h=1`) vs `jump_idx` `211.84 KiB/tenant` (`7.44x`), `293.68` (`uncapped`), `297.52` (`recency`).
- **Transaction and file checks:** `48/48` pre-commit failure injections rolled back. Four concurrent reader threads ran `12,927` reader operations (two separate `SELECT`s without `BEGIN`) during `25` live deletions with `0` SQLite errors (`P50=1.03 ms`, `P95=1.38 ms`, writer `P50=60.35 ms`). Separately, **`117/117`** explicit `BEGIN` single-snapshot checks verified exact `SUM(log) == doc_state` (`0` errors, `P50=83.43 ms`, `P95=95.59 ms`). Power-loss recovery was not tested. After `PRAGMA wal_checkpoint(TRUNCATE)` returning `(0, 0, 0)`, the canary marker remained once in the DB file with `secure_delete=OFF` and was absent from inspected DB and WAL files with `ON` (`0` residual `log`/`watch`/`winners` rows). Per SQLite documentation [9], this checks one marker in those files only and does not establish physical erasure across shadow storage, snapshots, backups, or derived caches.
- **Downstream behavior:** on `12` selected displaced dense API queries (`9` hit flips), `Qwen2.5-1.5B-Instruct` changed `9/12` outputs, `3` abstentions, and `6` target-API mentions (`0/6` identical-context controls). In a separate three-family Kaggle dual-T4 study (`432` generations; `Qwen2.5-7B-Instruct`, `Mistral-7B-Instruct-v0.3`, `Phi-3.5-mini-instruct` [`3.8B`]; `0/12` controls on all three), outputs differed on `7/15`, `8/15`, `11/15` selected capped `LoCoMo` pairs and `0/32`, `2/32`, `2/32` random pairs (`locomo_conv8 q28` overlaps both cohorts and is not counted independently). Output-string differences measure behavioral divergence, not factual error rates.

---

## 5. Deployment Implications and Limitations

Maintaining a dependency index and choosing a repair path per deletion are separate decisions. On short conversational traces (`LoCoMo`), sequential replay outperforms indexing; on long histories with bounded reinforcement, indexing substantially reduces individual deletion latency at higher storage and write cost; on wide-fan-out policies, a simple policy-level choice outperformed a more complex span-based router on held-out totals. All findings reflect one SQLite implementation on Windows NTFS with frozen top-32 candidate lists, proxy relevance labels, dependent repeated probes, and retained replay metadata that remains sensitive until scrubbed.

---

## References

1. Felix S. Campbell, Bahareh Sadat Arab, and Boris Glavic. [Efficient Answering of Historical What-if Queries](https://arxiv.org/abs/2203.12860). arXiv:2203.12860, 2022.
2. Sebastian Schelter, Mozhdeh Ariannezhad, and Maarten de Rijke. [Forget Me Now: Fast and Exact Unlearning in Neighborhood-based Recommendation](https://doi.org/10.1145/3539618.3591989). ACM SIGIR, 2023.
3. Abdelghny Orogat and Essam Mansour. [Is Agent Memory a Database? Rethinking Data Foundations for Long-Term AI Agent Memory](https://arxiv.org/abs/2605.26252). arXiv:2605.26252, 2026.
4. Yongye Su, Wujiang Xu, Chaoji Zuo, and Elisa Bertino. [ChronoMem: Version Control and Semantic Rollback for Large Language Model Agent Memory](https://arxiv.org/abs/2607.27773). arXiv:2607.27773, 2026.
5. Chao Yao, Yangbo Wei, Zhen Huang, et al. [Forgetting Without Restarting: Execution-State Unlearning for Stateful LLM Agents](https://arxiv.org/abs/2609.04875). arXiv:2609.04875, 2026.
6. Caili Yu, Yiqi Wang, Jiaqi Zhang, Yiqun Duan, Mingkai Zheng, Zhangkai Wu, Kaize Shi, and Taotao Cai. [From Faulty Memories to Corrected Actions: Dependency-Guided Rollback Repair for Memory-Augmented Agents](https://arxiv.org/abs/2608.10502v1). arXiv:2608.10502v1, 2026. *(Note: version consulted is v1, listing Yu first; v2 lists Wang first.)*
7. Bofan Xie, Chaokun Wang, Guanchen Ge, Songyao Wang, Fang Niu, Hang Zhang, and Wei Wang. [Can Agents Forget When Asked? A Benchmark for Memory Unlearning in LLM Agents](https://arxiv.org/abs/2610.18052). arXiv:2610.18052, 2026.
8. SQLite. [SELECT and the LIMIT Clause](https://www.sqlite.org/lang_select.html#limitoffset).
9. SQLite. [PRAGMA secure_delete](https://www.sqlite.org/pragma.html#pragma_secure_delete).

---

## Generative AI Disclosure (required by SIGIR 2027, excluded from 9-page limit)

We used OpenAI ChatGPT to help develop the research questions, algorithm and proof drafts, experimental designs, SQLite pilot, analysis scripts, figures or interactive materials, and manuscript text. [Name each additional tool and describe its actual role in the implementation, experiments, analysis, literature search, and writing.] [State which checks the authors themselves performed and how they verified the results.]
