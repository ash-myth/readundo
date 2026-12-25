# ReadUndo: Real-Embedding Results (Priorities 1-5)

Updated: 2026-12-24. Priorities 1-7 and the Phase 2/3 addenda ran locally on an RTX 3050 (zero Kaggle quota); Priority 8 (multi-family 3.8B-7B LLM evaluation) ran on Kaggle dual-T4 (`1,152s`). All retrieval benchmarks use real human-query IR/conversational datasets (`BEIR SciFact`, `BEIR NFCorpus`, `LoCoMo`, `LongMemEval`) and real dense embeddings.

## Headline Go/No-Go Check (`src/eval_real_embeddings.py` -> `results/beir_gate_results.json`)
- **Pure dense `BAAI/bge-small-en-v1.5` quality (reconciled):**
  - Full query set (`src/eval_real_embeddings.py` startup print): `SciFact` (`300` queries) `Hit@4=0.750` (`Recall@4=0.735`, `nDCG@4=0.673`); `NFCorpus` (`323` queries) **`Hit@4=0.625`** (`nDCG@4=0.381`).
  - Sampled `16`-stream probe subset (`w_rec=0.0` in `beir_gate_results.json`, `16` held-out probe queries): `SciFact` `Hit@4=0.750` (`12/16`, `nDCG@4=0.633`); `NFCorpus` **`Hit@4=0.562`** (`9/16`, `nDCG@4=0.332`).
- **Exactness:** **`0 / 12,096` mismatches** against full brute-force replay across both corpora and all 6 recency weights.
- **Ghost displacement survives at strong realistic IR quality (`1,008` removals per row):**
  - `SciFact w_rec=0.10`: `Hit@4=0.688` | oracle wrong final state **`337/1,008` (`33%`)**, wrong top-4 set `5`.
  - `SciFact w_rec=0.25`: `Hit@4=0.442` | oracle wrong state **`536/1,008` (`53%`)**, wrong top-4 set `23`, wrong top-1 `6`.
  - `NFCorpus w_rec=0.10`: `Hit@4=0.498` | oracle wrong state **`450/1,008` (`45%`)**, wrong top-4 set `9`, wrong top-1 `8`, gold `Hit@4` flips **`4`**.
  - `NFCorpus w_rec=0.25`: `Hit@4=0.433` | oracle wrong state **`611/1,008` (`61%`)**, wrong top-4 set `37`, wrong top-1 `39`, gold `Hit@4` flips **`4`**.
- **Bonus finding:** LangChain's default `w_rec=1.0` destroys dense retrieval (`SciFact Hit@4`: `0.750 -> 0.071`; `NFCorpus`: `0.562 -> 0.188`).

## Priority 1 & 2: Long Histories (`T=1,000-5,000`) & Full Cost (`src/bench_scale_and_cost.py` -> `results/scale_cost_results.json`)
- **Exactness:** **`0 / 480` mismatches** across `SciFact` and `NFCorpus`, `T in {1000, 2500, 5000}`, `zipf` and `bursty` query workloads (`w_rec=0.15`).
- **RAM (`sparse checkpoints C=250 + delta log + ReadUndo index` vs full snapshots):**
  - `SciFact T=5,000`: **`207.32 MB -> 1.18 MB` (`175x` smaller)**.
  - `NFCorpus T=5,000`: **`145.32 MB -> 0.93 MB` (`156x` smaller)**.
- **Index build overhead:** **`31-40 us/read`**.
- **Median (`p50`) deletion latency at `T=5,000` (note: earlier `round(x, 2)` rounded sub-`5 us` zero-replay skips to `0.00 ms`; higher-precision microsecond timings are measured in `src/bench_real_vectordb.py`):**
  - `SciFact bursty`: `77.33 ms -> <0.005 ms` (`33/40 = 82.5%` zero-replay skips, steps `2,400 -> 315`, `7.6x`).
  - `NFCorpus bursty`: `91.22 ms -> <0.005 ms` (`24/40 = 60%` skips, steps `2,418 -> 863`, `2.8x`).
  - `NFCorpus zipf`: `92.38 ms -> 5.01 ms` (steps `2,418 -> 829`, `2.9x`).
  - `SciFact zipf`: `83.19 ms -> 34.31 ms` (steps `2,400 -> 1,164`, `2.1x`).
- **Honest amortized cost per 1,000 reads (`T=5,000`, deletion rate `f`):**
  - On `SciFact bursty`, the **zero-index `ondemand` check** (`24.0 ms` at `f=0.1%`, `240.1 ms` at `1%`, `1,200.7 ms` at `5%`) **beat** prebuilt `readundo` (`56.3`, `283.4`, `1,292.6 ms`) because it pays zero upfront build cost.
  - Prebuilt `readundo` wins `p50` latency and wins total amortized cost at higher deletion frequency (`NFCorpus zipf f=10%`: `6,212.8 ms` vs `6,226.3 ms` `ondemand`, `8,509.8 ms` `full`).
  - `p95` tail in our Python prototype is slower than vectorized NumPy `full_replay` because `rank_with_dirty` uses a Python dict loop; vectorizing the dirty override is the next systems fix.

## Priority 3: Multi-Read / Conversation Deletion (`src/eval_multi_read.py` & `src/eval_multi_read_v2.py`)
- **v1 (`results/multi_read_results.json`, `n=20/cell`):** **`0 / 400` mismatches** across `m in {1, 2, 4, 8, 16}` (contiguous and scattered), `SciFact` and `NFCorpus`. `NFCorpus contiguous`: `ora_state_wrong` `5/20 -> 20/20 (100%)`, `ora_set_wrong` `2/20 -> 15/20 (75%)`.
- **v2 (`results/multi_read_v2_results.json`, `n=50/cell`, `80` cells, `4,000` trials):** **`0 / 4,000` mismatches** across `SciFact`/`NFCorpus`, `langchain_tw`/`generative_agents` (`w_imp=0.15`), `w_rec in {0.10, 0.20}`, contiguous & scattered, `m in {1, 2, 4, 8, 16}`, using a hybrid scan + vectorized NumPy early-stop replay:
  - `contiguous m=1`: `1.80x-2.48x` wall-clock (`2.75x-3.55x` steps), max `ora_state` `18/50`, max `ora_set` `5/50`.
  - `contiguous m=2`: `1.02x-1.40x` wall-clock (`1.53x-1.96x` steps), max `ora_state` `32/50`, max `ora_set` `6/50`.
  - `contiguous m=4`: **crossover** `0.74x-0.93x` wall-clock (`1.08x-1.41x` steps), max `ora_state` `49/50`, max `ora_set` `9/50`.
  - `contiguous m=8`: `0.68x-0.76x` wall-clock (`1.01x-1.10x` steps), max `ora_state` `50/50`, max `ora_set` `17/50`.
  - `contiguous m=16`: `0.64x-0.75x` wall-clock (`1.00x-1.02x` steps), max `ora_state` `50/50`, max `ora_set` `23/50`.
  - `scattered m=1..16`: beats or matches full replay everywhere (`m=1`: `1.77x-2.32x`; `m=4`: `1.11x-1.31x`; `m=8`: `1.14x-1.37x`; `m=16`: `1.00x-1.23x`), max `ora_state` `50/50`, max `ora_set` `21/50`.
- **Crossover policy:** use `multi_hybrid` for `m=1-2` contiguous and scattered deletions; switch directly to vectorized replay for contiguous `m>=4`.

## Priority 4: 3 Embeddings x 3 Memory Architectures (`src/eval_architectures_and_embeddings.py` -> `results/arch_emb_results.json`)
- **Exactness:** **`0 / 12,096` mismatches** on both overwrite-reset architectures (`langchain_tw` and `generative_agents` with static importance) across `bge-small-en-v1.5`, `multilingual-e5-small`, and `all-MiniLM-L6-v2` on both corpora.
- **Embedding geometry controls both risk and speedup (`langchain_tw`, `NFCorpus`):**
  - `multilingual-e5-small` (tighter cone): `ora_state=610/1008`, **`ora_set=64/1008`**, step speedup `1.74x`.
  - `bge-small-en-v1.5`: `ora_state=524/1008`, **`ora_set=39/1008`**, step speedup `2.27x`.
  - `all-MiniLM-L6-v2` (wider cone): `ora_state=283/1008`, `ora_set=2/1008`, step speedup **`5.27x`** (`9.39x` on `SciFact`).
- **Exact theoretical boundary (`frequency_log1p`, `sim + 0.1*log1p(count)`):** suffers the same ghost displacement (`134-585/1,008` wrong states, up to `46` wrong sets) and breaks naive overwrite-reset indexing in **all 6/6** configs (`184/6,048` silently missed flips: `44, 25, 9, 50, 29, 27`), proving overwrite-reset semantics are required for the `O(Tk)` theorem.

## Priority 4b: `FreqUndo` Exact Algorithm for Frequency-Based Memory (`src/eval_freq_undo.py` -> `results/frequndo_results.json`)
- **Formal guarantee:** `PROOFS.md` Theorem 2 (vulnerable winner set $V_t = \{w \in W_t : K_t^\downarrow(w) < K_t(\ell_0; \sigma_t)\}$ + inverted posting lists with amortized $O(Tk)$ **cleanup**) and Proposition 2b (**worst-case $\Theta(T^2)$ candidate checks**, verified exactly as $r^2+r-1$ on `src/eval_frequndo_worstcase.py`: `T=9->11`, `T=30->109`, `T=120->1,639`, `T=300->10,099`, `T=600->40,199`).
- **Exactness:** **`11,040 / 11,040` randomized sparse tied stress checks** (`0` mismatches) + **`7,620 / 7,620` real BEIR removals** (`0` mismatches across all 6 corpus x embedding cells, `T=128`, `w_freq=0.10`, `1,270` removals/cell).
- **Amortized posting-list efficiency:** despite `84.3%-95.2%` of events having a non-empty vulnerable set, average candidate checks per event stayed **`0.22-0.59`**, warmed build time **`22.22-27.89 us/read`** (`83.14 us/read` cold first cell):
  - `SciFact bge-small-en-v1.5`: `skip=46.1%`, `chk/ev=0.55`, steps **`2.19x`**, wall-clock **`2.28x`**.
  - `SciFact multilingual-e5-small`: `skip=41.6%`, `chk/ev=0.59`, steps **`1.74x`**, wall-clock **`1.77x`**.
  - `SciFact all-MiniLM-L6-v2`: `skip=78.0%`, `chk/ev=0.22`, steps **`6.20x`**, wall-clock **`6.10x`**.
  - `NFCorpus bge-small-en-v1.5`: `skip=43.0%`, `chk/ev=0.57`, steps **`1.94x`**, wall-clock **`1.97x`**.
  - `NFCorpus multilingual-e5-small`: `skip=43.0%`, `chk/ev=0.58`, steps **`1.74x`**, wall-clock **`1.78x`**.
  - `NFCorpus all-MiniLM-L6-v2`: `skip=62.8%`, `chk/ev=0.38`, steps **`3.55x`**, wall-clock **`3.67x`**.

## Priority 4c: Sequential Live Deletions (`src/eval_sequential_deletions.py` & `src/eval_sequential_fast.py`)
- `R=20` sequential deletions on `T=800`, `5` seeds per config (`400` deletions total per script), where every deletion operates on the live trace left by all prior deletions.
- **Exactness:** **`0 / 400` mismatches** in both scripts, and **`0 / 20` index drift** vs brute-force rebuild at the end of every seed in `src/eval_sequential_fast.py`.
- **Oracle failure compounds:** oracle local restore was wrong after `R=20` deletions in **`20 / 20` (`100%`)** seeds (`5/5` in every config).
- **Zero-replay skips stay high:** `44/100` (`nfcorpus zipf`), `54/100` (`scifact zipf`), `59/100` (`nfcorpus bursty`), `65/100` (`scifact bursty`).
- **Honest systems trade-off (`results/sequential_fast_results.json`, fair `d+1..T-1` timing for `full`):**
  - Full index rebuild (`results/sequential_results.json`): `41.88-62.18 ms/del` (dominates latency; note `full` in that earlier script included `0..d` replay inside `tf0`, fixed in `sequential_fast_results.json`).
  - Incremental shortlist/witness patch (`results/sequential_fast_results.json`): cuts patch time to `5.27-9.14 ms/del` (refreshing `147.0-278.8 / 800` events/del), total `8.27-13.97 ms/del`.
  - **Zero-index `ondemand` wins every config:**
    - `scifact zipf`: `od=3.72 ms` vs `full=5.00 ms` vs `inc=9.80 ms` (steps `159.5` vs `414.4` vs `157.7`).
    - `scifact bursty`: `od=2.99 ms` vs `full=4.84 ms` vs `inc=8.27 ms` (steps `120.5` vs `414.4` vs `118.6`).
    - `nfcorpus zipf`: `od=4.66 ms` vs `full=4.70 ms` vs `inc=13.97 ms` (steps `232.8` vs `412.6` vs `230.8`).
    - `nfcorpus bursty`: `od=3.22 ms` vs `full=4.83 ms` vs `inc=10.63 ms` (steps `159.4` vs `412.6` vs `157.6`).
  - Takeaway: prebuilt `ReadUndo` indexing shines on one-shot/read-heavy deletion queries (`O(1)` lookup, `0.00 ms` `p50`), while back-to-back sequential deletions favor zero-index `ondemand` (only `1.8-2.0` extra rerank steps per deletion, zero maintenance cost).

## Priority 5: Downstream LLM Answer Flips (`src/eval_downstream_llm.py` & `src/eval_downstream_llm_v2.py`)
- **v1 (`results/downstream_llm_results.json`, `30` pairs, `14` unique queries, `Qwen2.5-1.5B-Instruct`):** `8/14` exact diffs, `5/14` `Jaccard < 0.5`, `1` gold `Hit@4` flip.
- **v2 (`results/downstream_llm_v2_results.json`, `56` strictly unique **selected ghost-displaced** queries, `SciFact` + `NFCorpus`, `bge-small-en-v1.5` + `multilingual-e5-small`, `m=1` & `m=8`, `Qwen2.5-1.5B-Instruct`, `readundo_exact_match_rate=1.0`):**
  - **Conditional on displacement (`n=56`; NOT an overall/unfiltered failure rate):** **`16/56` (`28.6%`) exact diffs**, **`13/56` (`23.2%`) `Jaccard < 0.5`**, mean `Jaccard=0.774`, **`4/56` gold `Hit@4` flips** (`1` `1->0`, `3` `0->1`; all 4 in `m=8`), **`8/56` (`14.3%`) `"Insufficient evidence."` flips** (`2` `0->1`, `6` `1->0`), **`3/56` answers with displaced-context novel tokens**, **`2/56` answers losing clean-context tokens**.
  - *(Note: extra tokens from displaced public corpus documents are termed **displaced-context novel tokens**, not "privacy leakage", because no private/deleted user secret disclosure is established on public BEIR documents.)*
  - **By `m`:** `m=1` (`n=24`): `6` exact, `6` `Jaccard<0.5`, `4` insuff flips, `0` hit flips, `1` novel-token case. `m=8` (`n=32`): `10` exact, `7` `Jaccard<0.5`, `4` insuff flips, `4` hit flips, `2` novel-token cases, `2` clean losses.
  - **By dataset:** `SciFact` (`n=28`): `5` exact, `4` `Jaccard<0.5`, mean `Jaccard=0.856`, `2` hit flips, `3` insuff flips. `NFCorpus` (`n=28`): `11` exact, `9` `Jaccard<0.5`, mean `Jaccard=0.693`, `2` hit flips, `5` insuff flips.
  - **By embedding:** `bge-small-en-v1.5` (`n=28`): `6` exact, `5` `Jaccard<0.5`, `2` hit flips, `2` insuff flips. `multilingual-e5-small` (`n=28`): `10` exact, `8` `Jaccard<0.5`, `2` hit flips, `6` insuff flips.
  - **Notable `Jaccard=0.0` flips (v2):**
    - `NFCorpus / multilingual-e5-small / m=8` `"EPIC Findings on Lymphoma"` (`Hit@4: 1->0`, `insuff: 0->1`, lost tokens `consumption, dairy, meat, risk`): clean stated no conclusive link; oracle answered `"Insufficient evidence."`
    - `NFCorpus / bge-small-en-v1.5 / m=8` `"Keeping Your Hands Warm With Citrus"` (`Hit@4: 0->1`, novel tokens `cola, glycemic, individuals, niddm, nondiet, response`): clean answered citrus warming; oracle answered about orange juice glycemic response vs nondiet cola.
    - `NFCorpus / multilingual-e5-small / m=1` `"ascorbic acid"` (`insuff: 1->0`, novel tokens `endogenous, formation, humans, inhibit, nitrosodimethylamine, nitrosopiperidine`): clean abstained; oracle asserted nitrosamine inhibition.
    - `NFCorpus / multilingual-e5-small / m=1` `"Is apple cider vinegar good for you?"` (`insuff: 1->0`): clean abstained; oracle warned of esophageal injury/hepatotoxicity.
    - `SciFact / multilingual-e5-small / m=8` `"Ribosomopathies have a low degree of cell and tissue specific pathology."` (`insuff: 0->1`): clean answered general cellular processes; oracle abstained.
  - **Honest interpretation:** ghost displacement causes arbitrary divergence from the exact unlearned world (both `1->0` and `0->1` gold-hit flips, both false abstentions and spurious answers), not a one-sided drop in average accuracy. Unfiltered random queries alongside displaced queries are measured in the multi-family GPU evaluation.

## Priority 6: Real Vector DB Integration & Vectorized `p95` Fix (`src/bench_real_vectordb.py` -> `results/real_vectordb_and_p95_results.json`)
- **Real backend top-100 query latency (`BAAI/bge-small-en-v1.5`):**
  - `SciFact` (`5,183` docs): `FAISS IndexFlatIP` `p50=0.2288ms, p95=0.3753ms` (`build=3.18ms`); `sqlite-vec` `p50=3.7779ms, p95=4.1635ms` (`build=135.1ms`); `Qdrant (:memory:)` `p50=10.1204ms, p95=10.9036ms` (`build=1511.47ms`).
  - `NFCorpus` (`3,633` docs): `FAISS IndexFlatIP` `p50=0.1972ms, p95=0.3277ms` (`build=2.22ms`); `sqlite-vec` `p50=2.4570ms, p95=3.0224ms` (`build=96.9ms`); `Qdrant (:memory:)` `p50=11.7206ms, p95=12.3750ms` (`build=1078.7ms`).
- **Vectorized in-place dirty replay (`0 / 480` mismatches, microsecond precision):**
  - Eliminated the `2x` Python dict-loop `p95` penalty!
  - `SciFact T=5000 bursty`: `p50` `22.5303ms -> 0.0053ms` (`5.3 us`), `p95` `48.2723ms -> 19.8873ms` (`2.43x` faster than `full`), `skip_p50=4.4us`.
  - `SciFact T=5000 zipf`: `p50` `24.7598ms -> 5.5683ms`, `p95` `48.6882ms -> 53.1753ms` (within `9%` of `full`), `skip_p50=4.7us`.
  - `NFCorpus T=5000 bursty`: `p50` `28.4915ms -> 0.0067ms` (`6.7 us`), `p95` `47.0516ms -> 52.5470ms`, `skip_p50=5.4us`.
  - `NFCorpus T=2500 bursty`: `p50` `14.1163ms -> 0.0064ms` (`6.4 us`), `p95` `28.6942ms -> 17.2381ms`, `skip_p50=4.9us`.
  - Note: replaying `~2,400` adaptive reads against live `sqlite-vec` or `Qdrant` without cached candidate pools would cost seconds per deletion versus `4.4-6.1 us` for a `ReadUndo` zero-replay skip.

## Priority 7: Real Multi-Session Conversational Memory (`src/eval_conv_benchmarks.py` -> `results/conv_benchmarks_results.json`)
- **Datasets:** `LoCoMo` (`5,879` turns, `1,534` QAs with `dia_id` evidence, pure dense `Hit@4=0.495`) and `LongMemEval` oracle (`10,864` unique turns, `940` sessions, `500` QAs, pure dense `Hit@4=0.498`).
- **Exactness:** **`0 / 6,056` mismatches** across all 8 rows (unit-step, real parsed multi-month clock timestamps, and `FreqUndo`).
- **`LoCoMo`:**
  - `readundo_unit_w0.10`: `skip=73.8%`, `ora_st=188/756`, `ora_set=4`, `steps=5.37x`, `ms=3.63x`.
  - `readundo_unit_w0.20`: `skip=56.3%`, `ora_st=319/756`, `ora_set=19`, `hdiff=4`, `steps=3.07x`, `ms=2.16x`.
  - `readundo_realclock_w0.20`: `skip=44.0%`, `ora_st=412/756`, `ora_set=18`, `steps=2.21x`, `ms=1.53x`.
  - `frequndo_w0.10`: `skip=59.5%`, `vuln=97.0%`, `chk/ev=0.41`, `steps=3.27x`, `ms=3.25x`.
- **`LongMemEval`:**
  - `readundo_unit_w0.10`: `skip=80.3%`, `ora_st=144/756`, `ora_set=1`, `steps=7.47x`, `ms=4.34x`.
  - `readundo_unit_w0.20`: `skip=68.7%`, `ora_st=233/756`, `ora_set=10`, `steps=4.51x`, `ms=2.73x`.
  - `readundo_realclock_w0.20`: `skip=55.2%`, `ora_st=331/756`, `ora_set=9`, `steps=2.59x`, `ms=1.60x`.
  - `frequndo_w0.10`: `skip=68.8%`, `vuln=96.4%`, `chk/ev=0.32`, `steps=4.42x`, `ms=4.33x`.
- **Unfiltered random single-read displacement base rate (`src/build_kaggle_llm_bundle.py`, `m=1, w_rec=0.20`):** `BEIR` `1/80` (`1.25%`), `LoCoMo+LongMemEval` `0/24` (`0.0%`), combined `1/104` (`0.96%`).

## Priority 8: Multi-Family Downstream LLM Evaluation (Kaggle Dual-T4 -> `results/llm_eval_summary.json`)
- **Runtime:** `1,152s` (`19m 12s`), `0` errors across all 3 ungated model families (`Qwen/Qwen2.5-7B-Instruct`, `mistralai/Mistral-7B-Instruct-v0.3`, `microsoft/Phi-3.5-mini-instruct`). `readundo_exact_match_rate = 1.0`. *(Note: `meta-llama/Llama-3.1-8B-Instruct` is `gated=manual` with no `HF_TOKEN` configured and was not bypassed.)*
- **Cohorts (`171` unique queries total, strictly separating conditional displaced vs unfiltered random):**
  - `beir_displaced` (`n=56`, conditional on displaced top-4 set; `SciFact`+`NFCorpus`, `bge-small`+`e5-small`, `m=1`+`m=8`)
  - `conv_displaced` (`n=11`, conditional on displaced top-4 set; `LoCoMo`+`LongMemEval`)
  - `beir_random_unfiltered` (`n=80`, `m=1, w_rec=0.20`): `2/80` (`2.5%`) non-identical ordered contexts (`1` set-change `disp=1` + `1` rank-order permutation `disp=0` with the same 4 documents reordered).
  - `conv_random_unfiltered` (`n=24`, `m=1, w_rec=0.20`): `0/24` (`0.0%`) non-identical contexts.

| Model | Cohort | n | Non-ident ctx / disp | Exact diff | Jaccard < 0.5 | Mean Jaccard | Gold Hit@4 flips | Abstention flips (`0->1` / `1->0`) | Novel-token cases |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Qwen2.5-1.5B` (local) | `beir_displaced` | 56 | 56 / 56 | 16 (28.6%) | 13 (23.2%) | 0.774 | 4 (`1->0:1, 0->1:3`) | 8 (`2 / 6`) | 3 |
| `Qwen2.5-7B` | `beir_displaced` | 56 | 56 / 56 | 8 (14.3%) | 4 (7.1%) | 0.909 | 4 (`1->0:1, 0->1:3`) | 2 (`0 / 2`) | 2 |
| `Mistral-7B-v0.3` | `beir_displaced` | 56 | 56 / 56 | 39 (69.6%) | 17 (30.4%) | 0.654 | 4 (`1->0:1, 0->1:3`) | 6 (`4 / 2`) | 5 |
| `Phi-3.5-mini` | `beir_displaced` | 56 | 56 / 56 | 42 (75.0%) | 14 (25.0%) | 0.717 | 4 (`1->0:1, 0->1:3`) | 4 (`2 / 2`) | 10 |
| `Qwen2.5-7B` | `conv_displaced` | 11 | 11 / 11 | 1 (9.1%) | 1 (9.1%) | 0.919 | 2 (`0->1:2`) | 0 | 0 |
| `Mistral-7B-v0.3` | `conv_displaced` | 11 | 11 / 11 | 7 (63.6%) | 5 (45.5%) | 0.579 | 2 (`0->1:2`) | 2 (`1 / 1`) | 0 |
| `Phi-3.5-mini` | `conv_displaced` | 11 | 11 / 11 | 6 (54.5%) | 5 (45.5%) | 0.655 | 2 (`0->1:2`) | 1 (`0 / 1`) | 0 |
| `Qwen2.5-7B` | `beir_random_unfiltered` | 80 | 2 / 1 | 0 (0.0%) | 0 | 1.000 | 0 | 0 | 0 |
| `Mistral-7B-v0.3` | `beir_random_unfiltered` | 80 | 2 / 1 | 2 (2.5%) | 1 (1.3%) | 0.989 | 0 | 0 | 0 |
| `Phi-3.5-mini` | `beir_random_unfiltered` | 80 | 2 / 1 | 2 (2.5%) | 0 | 0.997 | 0 | 0 | 0 |
| All 3 Kaggle models | `conv_random_unfiltered` | 24 | 0 / 0 | 0 (0.0%) | 0 | 1.000 | 0 | 0 | 0 |

- **Unanimous 3/3-family real conversational flip (`LoCoMo`, `conv_displaced`):** for `"What did John do to help his community last year in his hometown?"` (`Hit@4: 0->1`), **all three models** (`Qwen2.5-7B` `jac=0.114`, `Mistral-7B-v0.3` `jac=0.278`, `Phi-3.5-mini` `jac=0.105`) answered **5K charity run for veterans** under exact unlearning (`== ReadUndo`) vs **renovating a rundown community center** under oracle local restore.
- **Unfiltered random nuance:** both non-identical rows in `beir_random_unfiltered` (`1` set-change + `1` rank-order permutation) produced wording differences only (`0/80` abstention flips across all 3 models). Single-read displacement is rare on unfiltered random queries (`~1-2.5%`), grows sharply under multi-read conversation deletion (up to `46-75%` wrong top-4 sets at `m=16`), and when it occurs, substantially alters answers and abstentions across model families (especially `Mistral-7B` and `Phi-3.5-mini`, while `Qwen2.5-7B` is notably more concise/consistent with lower wording drift `8/56` vs `39-42/56`).
- **Terminology note:** `"novel-token cases"` count extra content tokens attributable to displaced public corpus/session documents (`displaced-context novel tokens`), not privacy leakage.

---

## Priority 9 (Phase 2 Addendum): Offline `FreqUndo-Reverse` Validation (`src/eval_freq_undo_reverse.py` -> `results/frequndo_reverse_results.json`)

Compares the **actual** forward `FreqUndo` implementation (`src/eval_freq_undo.py:build_freq_undo_index`) against offline `FreqUndo-Reverse` (`dense` and `compact-ID` variants separately) on identical precomputed shortlist rows, verifying both first-change indices **and** reconstructed final counts against independent brute-force replay (`0` mismatches across all **`74,880`** exhaustive/random checks and **`17,073`** real/synthetic brute-force checks). Earlier Phase 1 result files and check totals remain unchanged.

*Provenance:* Core dense-ID reverse scan adapted from the independent addendum preserved verbatim in `docs/FREQUNDO_REVERSE_NOTE.md`; its original synthetic baseline CSV and verification output are preserved in `results/frequndo_reverse_astra_baseline.csv` and `results/frequndo_reverse_astra_verification.txt`.

### 1. Synthetic Block Worst Case (`k=2`, exact `r^2 + r - 1` forward visits)

Repeated timing medians over `7` runs (`5` for `T >= 1,200`). Both index-only and end-to-end (including NumPy shortlist extraction) costs are shown; `peak_kb` measured via `tracemalloc`.

| T | Forward Checks | Fwd Idx (ms) | Rev Dense Idx (ms) | Rev Compact Idx (ms) | Idx Speedup (D / C) | Fwd E2E (ms) | Rev Dense E2E (ms) | E2E Speedup (D) | Peak KB (Fwd / D / C) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 9 | 11 | 0.0549 | 0.0214 | 0.0353 | 2.57x / 1.56x | 0.2591 | 0.2264 | 1.14x | 3.62 / 0.88 / 1.43 |
| 30 | 109 | 0.3337 | 0.0650 | 0.0904 | 5.13x / 3.69x | 1.0306 | 0.9171 | 1.12x | 7.16 / 0.64 / 1.92 |
| 60 | 419 | 1.1523 | 0.1267 | 0.1792 | 9.09x / 6.43x | 2.4010 | 1.4594 | 1.65x | 10.39 / 0.88 / 3.34 |
| 120 | 1,639 | 4.4968 | 0.2464 | 0.3541 | 18.25x / 12.70x | 6.1443 | 2.9743 | 2.07x | 22.79 / 1.34 / 8.86 |
| 300 | 10,099 | 31.9617 | 0.5996 | 0.9284 | 53.31x / 34.43x | 212.6920* | 8.3256 | 25.55x | 38.19 / 3.42 / 27.87 |
| 600 | 40,199 | 129.4262 | 1.2425 | 2.0001 | 104.17x / 64.71x | 99.2446 | 18.8895 | 5.25x | 88.14 / 9.86 / 62.88 |
| 1,200 | 160,399 | 442.2219 | 2.5675 | 4.1308 | 172.24x / 107.05x | 313.3462 | 31.9692 | 9.80x | 149.21 / 20.81 / 254.86 |
| 2,400 | 640,799 | 4531.0309* | 122.4953* | 117.5233* | 36.99x / 38.55x | 2542.0286* | 181.8350* | 13.98x | 367.39 / 41.12 / 638.58 |

*\*Host CPU contention spikes occurred during `T=300` E2E (`fwd` min `32.49 ms`, median `212.69 ms`, max `360.54 ms`) and `T=2,400` (`rev_d` min `5.46 ms`, median `122.50 ms`, max `267.32 ms`; `fwd` min `3421.82 ms`, max `8497.32 ms`). Full min/median/p95/max distributions are stored in `results/frequndo_reverse_results.json`.*

### 2. Real Corpora (`BEIR` x 3 embeddings, `LoCoMo`, `LongMemEval`, `k=4`, `w_freq=0.10`)

| Dataset / Embedding | N | T | chk/ev | Fwd Idx (ms) | Rev D Idx (ms) | Rev C Idx (ms) | Idx Speedup (D / C) | E2E Speedup (D) | Peak KB (Fwd / D / C) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `scifact/bge-small-en-v1.5` | 5,183 | 128 | 0.55 | 0.8224 | 0.6755 | 0.9831 | 1.22x / 0.84x | 1.14x | 84.54 / 140.50 / 77.55 |
| `scifact/multilingual-e5-small` | 5,183 | 128 | 0.59 | 1.1393 | 1.0859 | 1.3622 | 1.05x / 0.84x | 0.98x | 60.59 / 134.00 / 63.34 |
| `scifact/all-MiniLM-L6-v2` | 5,183 | 128 | 0.22 | 0.8226 | 0.8697 | 1.2521 | **0.95x / 0.66x** | **0.90x** | 111.09 / 138.74 / 102.03 |
| `nfcorpus/bge-small-en-v1.5` | 3,633 | 128 | 0.57 | 0.6175 | 0.5154 | 0.6998 | 1.20x / 0.88x | **0.95x** | 72.28 / 100.90 / 68.03 |
| `nfcorpus/multilingual-e5-small` | 3,633 | 128 | 0.58 | 0.5794 | 0.5421 | 0.7268 | 1.07x / 0.80x | 1.21x | 51.17 / 95.53 / 58.27 |
| `nfcorpus/all-MiniLM-L6-v2` | 3,633 | 128 | 0.38 | 0.6876 | 0.5067 | 0.7236 | 1.36x / 0.95x | 1.20x | 103.13 / 103.19 / 79.73 |
| `locomo` (real sessions) | 5,879 | 96 | 0.41 | 0.3910 | 0.4335 | 0.5349 | **0.90x / 0.73x** | **0.76x** | 74.25 / 153.58 / 65.87 |
| `longmemeval` (real sessions) | 10,864 | 96 | 0.32 | 0.4829 | 0.6691 | 0.6541 | **0.72x / 0.74x** | **0.79x** | 79.61 / 270.99 / 70.10 |

### 3. Sparse High-$N$ (`N=100,000`, `N_obs=3,280`, `T=1,000`, `k=4`)

- `forward_idx`: `6.1774 ms`, peak **`504.89 KB`**
- `reverse_dense`: `4.3148 ms`, peak `2,424.37 KB` (allocates `100k`-element arrays)
- `reverse_compact`: `6.1707 ms` (`remap=2.0479 ms`, `scan=2.8404 ms`), peak `886.23 KB` (**`2.74x` lower peak memory than dense**, while paying remapping overhead that matches forward time).

### 4. Real-Corpus `k` Sweep (`T=256`, `bge-small-en-v1.5`, `3` streams/cell)

| Dataset | k | chk/ev | Idx Speedup (D / C) | E2E Speedup (D) | Peak KB (Fwd / D / C) |
|---|---:|---:|---:|---:|---|
| `scifact` | 1 | 0.15 | 1.31x / 1.12x | 1.14x | 53.55 / 130.50 / 62.48 |
| `scifact` | 2 | 0.36 | 1.37x / 0.68x | 1.14x | 80.06 / 140.94 / 83.82 |
| `scifact` | 4 | 0.63 | 1.00x / 0.84x | **0.92x** | 130.14 / 154.27 / 141.01 |
| `scifact` | 8 | 0.75 | **0.94x / 0.67x** | **0.80x** | 197.20 / 222.48 / 385.12 |
| `scifact` | 16 | 0.83 | **0.72x / 0.39x** | **0.78x** | 316.97 / 577.86 / 1094.60 |
| `nfcorpus` | 1 | 0.23 | 1.50x / 1.24x | 1.10x | 39.44 / 92.70 / 47.85 |
| `nfcorpus` | 2 | 0.51 | 1.65x / 1.24x | 1.01x | 67.70 / 99.38 / 72.34 |
| `nfcorpus` | 4 | 0.63 | 1.00x / 0.74x | **0.86x** | 106.51 / 110.79 / 124.89 |
| `nfcorpus` | 8 | 0.74 | 1.12x / 0.68x | 1.03x | 160.52 / 137.92 / 314.67 |
| `nfcorpus` | 16 | 0.82 | 1.05x / 0.65x | **0.81x** | 277.69 / 415.26 / 945.91 |

### Honest Crossover & Limitation Summary

1. **Where `FreqUndo-Reverse` wins clearly:** offline batch indexing on worst-case or high-contention traces (`104x–172x` index-only speedup at `T=600–1,200`, `min_ms` `5.46 ms` vs `3,421.82 ms` at `T=2,400`), and small `k` (`k=1..2`: `1.31x–1.65x` index-only on real BEIR).
2. **Where forward `FreqUndo` wins (negative results preserved):** online/streaming mode (reverse requires a completed trace), low-check real traces (`scifact/all-MiniLM-L6-v2`, `LoCoMo`, `LongMemEval`: `0.72x–0.95x` index-only, `0.76x–0.90x` E2E), and on `SciFact` at larger `k` (`k=8`: `0.94x` idx / `0.80x` E2E; `k=16`: `0.72x` idx / `0.78x` E2E). Larger `k` is dataset-dependent: on `NFCorpus`, `reverse_dense` stayed ahead in index-only time at `k=8` (`1.12x` idx, `1.03x` E2E) and `k=16` (`1.05x` idx, `0.81x` E2E).
3. **Compact-ID space & copy trade-off:** `first_changes_compact` uses $O(Tk^2)$ auxiliary space (corrected from $O(Tk)$). It cuts peak memory `2.7x–3.9x` when $N \gg Tk$ (`LongMemEval`: `270.99 -> 70.10 KB`; `N=100k`: `2,424.37 -> 886.23 KB`), but materializing `compact_trace` inflates peak memory `3x–12x` when $N$ is small or $k$ is large (`BLOCK T=1,200`: `254.86` vs `20.81 KB`; `scifact k=16`: `1,094.60` vs `577.86 KB`) and adds `~33%` remapping overhead.

---

## Priority 10 (Phase 3 Addendum): Controlled 3-Way Benchmark with `FreqUndo-Online` (`src/eval_freq_undo_online.py` -> `results/frequndo_online_results.json`)

Fixes the Phase 2 measurement discrepancy (where `forward_on_rows` rebuilt `old = set(...)` inside the inner loop, making `forward_idx` slower than `build_freq_undo_index` at `T=1,200`). Phase 3 pre-caches `read_docs[d]` once per event, runs `gc.collect()` plus a warmup pass before `7` timed repeats (`5` for `T >= 1,200`), and verifies exactness of all three builders and reconstructed final counts against brute-force replay (`0` mismatches across **`83,044`** exhaustive/random/adversarial checks + **`17,033`** brute-force checks = **`100,077`** checks, kept separate from Phases 1 and 2).

*Provenance:* Core `OnlineFreqUndo` adapted from the independent prototype preserved verbatim in `docs/FREQUNDO_ONLINE_NOTE.md`; original standalone verification output preserved in `results/frequndo_online_astra_results.txt`.

### 1. Synthetic Block Worst Case (`k=2`, controlled GC + pre-cached `forward_idx_fair`)

*Note on ratio columns:* `Fwd / Rev` and `Fwd / Onl` equal `forward_ms / alternative_ms` (`>1.0x` means the alternative is faster; `<1.0x` means forward is faster).

| T | Fwd Checks | Online Visits | Fwd Idx (ms) | Rev Dense (ms) | Online (ms) | Fwd / Rev | Fwd / Onl | Fwd E2E (ms) | Peak KB (Fwd / Rev / Onl) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 9 | 11 | 5 | 0.1099 | 0.0623 | 0.0986 | 1.76x | 1.11x | 0.4936 | 6.32 / 1.75 / 6.98 |
| 30 | 109 | 19 | 0.3805 | 0.0983 | 0.1969 | 3.87x | 1.93x | 1.0350 | 13.35 / 1.52 / 12.16 |
| 60 | 419 | 39 | 0.7052 | 0.1261 | 0.2636 | 5.59x | 2.68x | 1.9981 | 21.87 / 1.75 / 21.52 |
| 120 | 1,639 | 79 | 2.7166 | 0.2833 | 0.5770 | 9.59x | 4.71x | 4.8603 | 45.08 / 2.22 / 40.59 |
| 300 | 10,099 | 199 | 16.3281 | 0.7407 | 1.3054 | 22.04x | 12.51x | 26.6828 | 90.30 / 4.29 / 105.05 |
| 600 | 40,199 | 399 | 61.2287 | 1.1795 | 2.5058 | 51.91x | 24.43x | 67.5880 | 200.71 / 10.74 / 215.16 |
| 1,200 | 160,399 | 799 | 265.4329 | 2.4549 | 4.9073 | 108.12x | 54.09x | 196.4647* | 373.54 / 21.69 / 432.90 |
| 2,400 | 640,799 | 1,599 | 875.7322 | 3.9182 | 7.7812 | **223.50x** | **112.54x** | 875.9010 | 815.21 / 42.00 / 871.01 |

*\*At `T=1,200`, `forward_idx_fair` (`265.43 ms`) exceeded `build_freq_undo_index` (`196.46 ms`) because `forward_idx_fair` used a generator inside `any(...)`. Resolved below using the **identical inline code path** for both boundaries (`results/frequndo_inline_timing_fix.json`):*

| T | Fwd Idx Inline (ms) | Fwd E2E Inline (ms) | E2E >= Idx | Rev Dense (ms) | Online (ms) | Fwd / Rev | Fwd / Onl |
|---:|---:|---:|---|---:|---:|---:|---:|
| 300 | 9.4375 | 12.0713 | True | 0.3978 | 0.7343 | 23.72x | 12.85x |
| 600 | 33.9013 | 40.2757 | True | 0.8148 | 1.3685 | 41.61x | 24.77x |
| 1,200 | 137.0710 | 145.0416 | True | 1.5205 | 2.7017 | **90.15x** | **50.74x** |
| 2,400 | 513.9724 | 541.4108 | True | 3.1359 | 5.2254 | **163.90x** | **98.36x** |

**Single-append spike test (`T=2,000, k=2`):** total visits = `1,999` (amortized `0.9995`/read, bound `6,000`); `append_us p50 = 1.3`, `p95 = 1.8`, **`max = 995.6` (`765.8x` spike over `p50`)**, confirming Theorem 5 bounds cumulative work, not per-append tail latency.

### 2. Controlled Real-Corpus 3-Way Comparison (`k=4`, `w_freq=0.10`)

| Dataset / Embedding | N | T | fchk/ev | ovis/ev | Fwd Idx (ms) | Rev Dense (ms) | Online (ms) | Fwd / Rev | Fwd / Onl | Peak KB (Fwd / Rev / Onl) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `scifact/bge-small-en-v1.5` | 5,183 | 128 | 0.55 | 0.57 | 0.9716 | 1.1046 | 1.9270 | **0.88x** | **0.50x** | 104.75 / 184.66 / 268.62 |
| `scifact/multilingual-e5-small` | 5,183 | 128 | 0.59 | 0.61 | 1.3003 | 1.4895 | 2.6266 | **0.87x** | **0.50x** | 80.17 / 171.07 / 196.24 |
| `scifact/all-MiniLM-L6-v2` | 5,183 | 128 | 0.22 | 0.23 | 1.1830 | 1.2685 | 2.1777 | **0.93x** | **0.54x** | 141.82 / 171.09 / 309.45 |
| `nfcorpus/bge-small-en-v1.5` | 3,633 | 128 | 0.57 | 0.59 | 1.2789 | 1.3683 | 2.5125 | **0.93x** | **0.51x** | 94.89 / 138.19 / 234.38 |
| `nfcorpus/multilingual-e5-small` | 3,633 | 128 | 0.58 | 0.60 | 1.2723 | 1.3657 | 2.5430 | **0.93x** | **0.50x** | 72.10 / 128.25 / 171.50 |
| `nfcorpus/all-MiniLM-L6-v2` | 3,633 | 128 | 0.38 | 0.39 | 1.2850 | 1.2630 | 2.3637 | 1.02x | **0.54x** | 130.53 / 136.87 / 291.57 |
| `locomo` (real sessions) | 5,879 | 96 | 0.41 | 0.45 | 0.9970 | 1.2902 | 2.0339 | **0.77x** | **0.49x** | 95.34 / 190.92 / 238.99 |
| `longmemeval` (real sessions) | 10,864 | 96 | 0.32 | 0.34 | 0.7299 | 0.9951 | 1.4066 | **0.73x** | **0.52x** | 102.38 / 309.37 / 254.49 |

### 3. Controlled Real-Corpus `k` Sweep (`T=256`, `bge-small-en-v1.5`)

| Dataset | k | fchk/ev | ovis/ev | Fwd Idx (ms) | Rev Dense (ms) | Online (ms) | Fwd / Rev | Fwd / Onl | Peak KB (Fwd / Rev / Onl) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `scifact` | 1 | 0.15 | 0.15 | 0.6401 | 0.4715 | 0.7471 | 1.36x | **0.86x** | 114.35 / 142.31 / 194.29 |
| `scifact` | 2 | 0.36 | 0.37 | 0.9519 | 0.7332 | 1.3621 | 1.30x | **0.70x** | 133.95 / 166.32 / 274.43 |
| `scifact` | 4 | 0.63 | 0.67 | 1.5247 | 1.4172 | 2.8060 | 1.08x | **0.54x** | 170.35 / 214.82 / 422.22 |
| `scifact` | 8 | 0.75 | 0.80 | 2.2930 | 2.7647 | 5.4293 | **0.83x** | **0.42x** | 260.41 / 336.34 / 733.75 |
| `scifact` | 16 | 0.83 | 0.88 | 3.4181 | 5.6620 | 11.0901 | **0.60x** | **0.31x** | 364.45 / 691.83 / 1419.03 |
| `nfcorpus` | 1 | 0.23 | 0.23 | 0.6633 | 0.4452 | 0.7571 | 1.49x | **0.88x** | 98.24 / 103.14 / 161.58 |
| `nfcorpus` | 2 | 0.51 | 0.51 | 0.9834 | 0.7151 | 1.2662 | 1.38x | **0.78x** | 113.92 / 119.89 / 214.27 |
| `nfcorpus` | 4 | 0.63 | 0.65 | 1.3952 | 1.3680 | 2.5140 | 1.02x | **0.55x** | 146.97 / 158.92 / 334.89 |
| `nfcorpus` | 8 | 0.74 | 0.76 | 2.3307 | 2.6116 | 4.8975 | **0.89x** | **0.48x** | 231.12 / 251.89 / 601.79 |
| `nfcorpus` | 16 | 0.82 | 0.84 | 3.3196 | 4.9435 | 9.4565 | **0.67x** | **0.35x** | 328.53 / 529.23 / 1155.13 |

### 4. Tightness Validation (Proposition 5b, `src/eval_freq_undo_online_tightness.py` -> `results/frequndo_online_tightness_results.json`)

Two independent $T = r + k + 1$ constructions (`3,565` brute-force first-change comparisons each, **`7,130`** total, `0` mismatches; `tests[:r] == [k*(k-1)+1]*r` and `max(tests) == k*(k-1)+1`):

| k | r | T | Bound `k(k-1)+1` | Linear Tests (Util.) | `0.1*log1p` Tests (Util.) |
|---:|---:|---:|---:|---:|---:|
| 1 | 512 | 514 | 1 | 512 (99.61%) | 513 (99.81%) |
| 2 | 512 | 515 | 3 | 1,538 (99.55%) | 1,537 (99.48%) |
| 4 | 512 | 517 | 13 | 6,672 (99.27%) | 6,657 (99.05%) |
| 8 | 512 | 521 | 57 | 29,360 (98.87%) | 29,185 (98.28%) |
| 16 | 512 | 529 | 241 | 125,088 (98.12%) | 123,393 (96.79%) |

### Key Takeaway (Phase 3)

Once `forward_idx_fair` pre-caches `read_docs[d]`, both corpora cross over consistently between `k=4` and `k=8` (`rev` wins at `k=1..2`, ties near `k=4`, loses at `k=8..16`). `OnlineFreqUndo` closes the theoretical gap cleanly (**online**, tight $\Theta(Tk^2)$ worst-case membership tests, `98.36x` faster than identical-path inline forward on `T=2,400` block worst case), while paying `~2x` Python `OrderedDict` constant overhead and **`2.18x–2.56x`** peak memory vs forward across the 8 `k=4` real-corpus rows (up to `3.89x` at `scifact k=16`), plus possible `O(T)` single-append spikes.

---

## Priority 11 (Phase 4 Addendum): `FreqUndo-Lazy` & Controlled 4-Way Benchmark (`src/eval_freq_undo_4way.py` -> `results/frequndo_4way_results.json`)

Benchmarks all four cumulative-frequency exact indexers on identical precomputed top-$2k$ shortlist rows (`gc.collect()` + warmup + `7` repeats; `5` for `T>=1,200`), keeping all Phases 1-3 result files unchanged. Verification totals: **`684,679`** checks in `src/verify_freq_undo_lazy.py` + **`16,826`** brute-force checks in `src/eval_freq_undo_4way.py` = **`701,505`** checks, `0` mismatches.

*Provenance:* Core `LazyFreqUndo` preserved verbatim from `FreqUndoLazy.zip` (`docs/FREQUNDO_LAZY_NOTE.md`, `results/frequndo_lazy_astra_results.txt`, `results/frequndo_lazy_astra_visits.txt`).

### 1. Synthetic Block Worst Case (`k=2`, `4`-way)

| T | Fwd Idx (ms) | Rev Dense (ms) | Eager (ms) | Lazy Build (ms) | Lazy + 100% Qry (ms) | Fwd/Rev | Fwd/Eager | Fwd/Lazy_b | Peak KB (Fwd / Rev / Eager / Lazy) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 30 | 0.2170 | 0.0783 | 0.1272 | 0.0876 | 0.1200 | 2.77x | 1.71x | 2.48x | 13.00 / 1.91 / 12.34 / 11.69 |
| 120 | 1.8090 | 0.1892 | 0.3523 | 0.2436 | 0.3391 | 9.56x | 5.13x | 7.43x | 42.60 / 2.22 / 40.32 / 37.99 |
| 300 | 9.5665 | 0.4230 | 0.7138 | 0.5655 | 0.8062 | 22.62x | 13.40x | 16.92x | 86.15 / 4.29 / 104.77 / 92.97 |
| 600 | 32.3271 | 0.7961 | 1.2134 | 1.1195 | 1.5432 | 40.61x | 26.64x | 28.88x | 192.89 / 10.74 / 214.86 / 187.70 |
| 1,200 | 135.0154 | 1.5439 | 2.8691 | 2.1538 | 3.0885 | 87.45x | 47.06x | 62.69x | 357.14 / 21.69 / 432.60 / 375.21 |
| 2,400 | 533.1096 | 3.1706 | 5.4366 | 4.4225 | 6.1857 | **168.14x** | **98.06x** | **120.54x** | 782.98 / 42.00 / 870.71 / 748.64 |

### 2. Simultaneous-Flip Spike (`Eager` vs `Lazy`, `k=2`)

| r (changed answers) | Eager `max` (us) | Eager `p50` (us) | Eager `max/p50` | Lazy `max` (us) | Lazy `p50` (us) | Lazy Query `p50` (us) | Peak KB (Eager / Lazy) |
|---:|---:|---:|---:|---:|---:|---:|---|
| 500 | 182.0 | 1.0 | 182.0x | 51.9 | 0.8 | 0.6 | 224.06 / 104.32 |
| 2,000 | 926.4 | 1.3 | 712.6x | 55.0 | 1.0 | 0.6 | 908.21 / 408.59 |
| 10,000 | 3,965.9 | 1.0 | **3,965.9x** | 419.0 | 1.1 | 0.8 | 4,289.21 / 2,033.59 |

*(At `r=100,000` in `src/verify_freq_undo_lazy.py`, `LazyFreqUndo` held `4` pending cells and updated all `100,000` answers by filling `1` shared cell.)*

### 3. Dense $\Theta(Tk^2)$ Space Witness (`2k` docs, `T=400`)

| k | `Tk^2` | Fwd (KB) | Rev (KB) | Eager (KB) | Lazy (KB) | Lazy `B/Tk^2` |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 1,600 | 32.36 | 9.09 | 14.07 | 417.49 | 267.19 |
| 4 | 6,400 | 32.38 | 9.75 | 15.50 | 1,366.50 | 218.64 |
| 8 | 25,600 | 34.00 | 13.47 | 22.19 | 5,001.61 | 200.06 |
| 16 | 102,400 | 36.30 | 26.91 | 42.49 | **19,166.54** | 191.67 |

### 4. Real Corpora (`BEIR` x 3 embeddings, `LoCoMo`, `LongMemEval`, `k=4`)

| Dataset / Embedding | Fwd (ms) | Rev (ms) | Eager (ms) | Lazy Build (ms) | Lazy + 100% Qry (ms) | Peak KB (Fwd / Rev / Eager / Lazy) |
|---|---:|---:|---:|---:|---:|---|
| `scifact/bge-small-en-v1.5` | **0.6916** | 0.9097 | 1.5126 | 1.6455 | 1.8641 | 99.07 / 184.66 / 268.21 / 352.55 |
| `scifact/multilingual-e5-small` | **0.6860** | 0.9025 | 1.5336 | 1.4823 | 1.7481 | 75.28 / 171.07 / 195.83 / 295.36 |
| `scifact/all-MiniLM-L6-v2` | **0.6208** | 0.7824 | 1.2656 | 1.5039 | 1.7388 | 136.06 / 170.95 / 309.03 / 373.72 |
| `nfcorpus/bge-small-en-v1.5` | **0.6806** | 0.7820 | 1.4297 | 1.4409 | 1.6370 | 89.50 / 138.19 / 233.98 / 293.76 |
| `nfcorpus/multilingual-e5-small` | **0.6686** | 0.8077 | 1.4272 | 1.3919 | 1.6217 | 67.43 / 128.30 / 171.26 / 248.19 |
| `nfcorpus/all-MiniLM-L6-v2` | **0.6786** | 0.8263 | 1.3100 | 1.5163 | 1.7494 | 125.14 / 136.87 / 291.17 / 336.01 |
| `locomo` (`N=5,879, T=96`) | **0.5207** | 0.7914 | 1.1625 | 1.4252 | 1.5493 | 89.86 / 190.92 / 238.62 / 306.66 |
| `longmemeval` (`N=10,864, T=96`) | **0.4869** | 0.9119 | 1.1515 | 1.5608 | 1.6616 | 97.38 / 309.37 / 254.20 / 393.69 |

### 5. Real-Corpus `k` Sweep (`T=256`, `bge-small-en-v1.5`)

| Dataset | k | Fwd (ms) | Rev (ms) | Eager (ms) | Lazy Build (ms) | Lazy + 100% Qry (ms) | Peak KB (Fwd / Rev / Eager / Lazy) |
|---|---:|---:|---:|---:|---:|---:|---|
| `scifact` | 1 | 0.5562 | **0.5359** | 0.7454 | 0.7610 | 0.8666 | 106.84 / 142.31 / 193.94 / 161.05 |
| `scifact` | 2 | 0.8180 | **0.7966** | 1.2844 | 1.3126 | 1.5252 | 127.67 / 166.32 / 274.02 / 253.28 |
| `scifact` | 4 | **1.3518** | 1.5425 | 2.7316 | 2.7378 | 3.2120 | 161.88 / 214.82 / 421.79 / 528.95 |
| `scifact` | 8 | **2.4220** | 2.9948 | 5.5600 | 6.6488 | 8.3390 | 253.28 / 336.07 / 733.32 / 1,321.21 |
| `scifact` | 16 | **3.6952** | 6.2695 | 11.4473 | 16.6110 | 22.8026 | 354.02 / 691.83 / 1,418.76 / 3,559.88 |
| `nfcorpus` | 1 | 0.5603 | **0.5225** | 0.7418 | 0.7212 | 0.8276 | 93.02 / 103.42 / 161.23 / 130.77 |
| `nfcorpus` | 2 | 0.8401 | **0.7783** | 1.2292 | 1.1900 | 1.3799 | 109.20 / 119.89 / 213.86 / 207.25 |
| `nfcorpus` | 4 | **1.2693** | 1.4194 | 2.5300 | 2.3606 | 2.9012 | 139.27 / 158.92 / 334.62 / 439.46 |
| `nfcorpus` | 8 | **2.1900** | 2.7062 | 4.8549 | 5.4093 | 6.7590 | 223.57 / 251.89 / 601.35 / 1,050.93 |
| `nfcorpus` | 16 | **3.8334** | 5.2371 | 9.9114 | 13.8083 | 18.0816 | 319.38 / 529.23 / 1,154.48 / 2,834.83 |

### 4-Way Synthesis

- **Practical default on typical real corpora (`k=4..16`):** original forward `FreqUndo` wins **8/8** `k=4` rows and both `k=8, 16` rows in both build time and peak memory.
- **Offline worst-case winner:** `FreqUndo-Reverse` (`168.14x` vs forward at `T=2,400`, `42.00 KB` peak).
- **Online strict per-call SLA winner:** `FreqUndo-Lazy` eliminates the $\Omega(T)$ eager single-append spike (`max=51.9-55.0 us` at `r=500..2,000` vs eager `182.0-926.4 us`, `419.0 us` vs `3,965.9 us` at `r=10,000`, `qry_p50=0.6-0.8 us`; note `max` over all appends can occur away from the flip event, reported separately in Priority 12 below). On the block worst case (`T=2,400`), `Fwd / Lazy_b = 120.54x` (build-only) and `Fwd / Lazy_q100 = 86.18x` (with all `2,400` lookups, before charging forward for its own lookups). On `k=1..2` real rows, `lazy_b < eager` in **`2/4`** rows (`nfcorpus k=1, 2`; also lower on `nfcorpus k=4`). Cost: **`2.69x–4.04x`** memory vs forward at `k=4`, `8.9x–10.1x` at `k=16`, and **`528x–712x`** on the dense $\Theta(Tk^2)$ space witness (`19.2 MB` at `T=400, k=16`).

---

## Priority 12 (Phase 5 Addendum): `FreqUndo-Archive` & Controlled 5-Way Benchmark (`src/eval_freq_undo_5way.py` -> `results/frequndo_5way_results.json`)

Evaluates all five cumulative-frequency exact indexers (`forward`, `reverse_dense`, `online_eager`, `online_lazy`, `online_archive` with default radix $\lceil\sqrt{k}\rceil$, $L \le 2$) on identical precomputed top-$2k$ shortlist rows (`7` repeats), keeping all Phases 1-4 result files unchanged. Verification totals: **`512,604`** full-replay checks (`src/verify_freq_undo_archive.py`) + **`214,944`** direct one-step reranking checks (`src/stress_freq_undo_archive.py`) + **`3,502`** real-corpus brute-force spot checks (`src/eval_freq_undo_5way.py`: `762` BEIR + `190` conversational + `2,550` $k$-sweep) = **`731,050`** checks, `0` mismatches.

*Provenance:* Core `ArchiveFreqUndo` preserved verbatim from `FreqUndoArchive.zip` (`docs/FREQUNDO_ARCHIVE_NOTE.md`, `docs/FREQUNDO_ARCHIVE_PROOF_REVIEW.md`, `results/frequndo_archive_astra_results.txt`, `results/frequndo_archive_astra_stress.txt`, `results/frequndo_archive_astra_bench.txt`).

### 1. Synthetic Reuse & Churn Sweep (`T=400`, linear bonus, `Lazy` vs `Archive`)

| k | Run | `U` | `M` | Mean Reuse | Retired Ptr | Known Resolved | Lazy Peak (KiB) | Archive Peak (KiB) | Lazy/Arch | Lazy Bld (ms) | Arch Bld (ms) | Lazy Lkp (ms) | Arch Lkp (ms) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 399 | 4 | 800 | 200.00 | 49.8% | 49.8% | 417.33 | 269.74 | **1.55x** | 1.2600 | 1.9727 | 0.3492 | 0.3135 |
| 4 | 399 | 8 | 1,600 | 200.00 | 74.5% | 74.5% | 1,365.63 | 475.25 | **2.87x** | 3.8927 | 8.0483 | 0.8964 | 0.4798 |
| 8 | 399 | 16 | 3,200 | 200.00 | 94.5% | 94.5% | 4,998.11 | 559.48 | **8.93x** | 14.8674 | 25.2656 | 4.3018 | 0.8170 |
| 16 | 399 | 32 | 6,400 | 200.00 | 92.3% | 92.3% | 19,152.54 | 1,984.77 | **9.65x** | 51.3169 | 80.2782 | 13.0443 | **2.7219** |
| 16 | 2 | 3,216 | 6,400 | 1.99 | 0.0% | 0.0% | 16,414.23 | 17,899.68 | **0.92x (+9.0%)** | 41.3512 | 48.1363 | 9.2402 | 11.6075 |
| 16 | 8 | 816 | 6,400 | 7.84 | 37.5% | 37.5% | 18,478.30 | 12,162.43 | 1.52x | 52.7751 | 65.6798 | 13.5377 | 8.8854 |
| 16 | 32 | 224 | 6,400 | 28.57 | 74.3% | 74.3% | 18,987.41 | 5,422.82 | 3.50x | 52.2637 | 74.3690 | 13.9795 | 6.2789 |

*(At `k=16, run=399`, `Archive` cuts `lookup_all` by **`4.79x`**, while build time rises from `51.32 ms` to `80.28 ms`. On extreme churn `run=2`, `0.0%` of pointers retire and ring/fold overhead costs `+9.0%` peak memory.)*

### 2. Simultaneous-Flip Event Latency (`flip_event_us` Separated from `max_us`)

| r | Eager `p50` (us) | Eager `flip_event` (us) | Eager `max` (us) | Lazy `p50` (us) | Lazy `flip_event` (us) | Lazy `max` (us) | Lazy `qry_p50` (us) | Arch `p50` (us) | Arch `flip_event` (us) | Arch `max` (us) | Arch `qry_p50` (us) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 500 | 1.3 | 215.9 | 215.9 | 1.2 | **7.9** | 14.9 | 0.9 | 3.2 | **10.7** | 12.8 | 1.1 |
| 2,000 | 1.4 | 1,120.1 | 1,120.1 | 1.3 | **19.0** | 60.2 | 0.9 | 3.2 | **14.1** | 140.8 | 1.0 |
| 10,000 | 1.1 | 3,903.4 | 3,903.4 | 0.9 | **15.1** | 73.1 | 0.8 | 3.2 | **20.2** | 156.1 | 1.1 |

*(The flip event itself stays flat at `7.9-19.0 us` for `Lazy` and `10.7-20.2 us` for `Archive`, vs `3,903.4 us` for `Eager` at `r=10,000`. Separate `max_us` reflects unrelated non-flip overhead spikes, e.g., allocation/GC.)*

### 3. Synthetic Block Worst Case (`k=2`, `5`-way)

| T | Fwd (ms) | Rev (ms) | Eager (ms) | Lazy Bld+Lkp (ms) | Arch Bld+Lkp (ms) | Peak KiB (Fwd / Rev / Eager / Lazy / Arch) |
|---:|---:|---:|---:|---:|---:|---|
| 300 | 10.0709 | 0.2690 | 0.4614 | 0.3502 + 0.1773 | 1.0942 + 0.2363 | 86.55 / 4.69 / 105.17 / 93.38 / 91.95 |
| 600 | 38.3541 | 0.6786 | 1.2850 | 0.9419 + 0.5488 | 2.3456 + 0.6738 | 192.89 / 10.74 / 214.86 / 187.70 / 183.24 |
| 1,200 | 129.7680 | 1.2894 | 2.0643 | 1.5155 + 0.9077 | 3.6878 + 1.2937 | 357.14 / 21.69 / 432.60 / 375.21 / 364.50 |
| 2,400 | 539.1077 | 2.5006 | 4.0550 | 3.0264 + 1.9278 | 7.1780 + 2.4007 | 782.98 / 42.00 / 870.71 / 748.64 / 725.44 |

*(At `T=2,400`: `Fwd/Rev = 215.59x`, `Fwd/Lazy_b = 178.13x` (`108.82x` w/ 100% queries), `Fwd/Eager = 132.95x`, `Fwd/Arch_b = 75.11x` (`56.28x` w/ 100% queries).)*

### 4. Real Corpora (`BEIR` x 3 embeddings `T=128`, `LoCoMo`/`LongMemEval` `T=96`, `k=4`)

| Dataset / Embedding | `avg_U` | `M/U` | Ret% | Known% | Fwd (ms) | Rev (ms) | Eager (ms) | Lazy Bld (ms) | Arch Bld (ms) | Lazy Peak (KiB) | Arch Peak (KiB) | Lazy/Arch |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `scifact/bge-small-en-v1.5` | 311.8 | 1.64 | 8.0% | 24.6% | **0.4533** | 0.5523 | 1.1206 | 0.9916 | 1.8971 | 352.55 | 473.16 | 0.75x |
| `scifact/multilingual-e5-small` | 172.9 | 2.96 | 13.2% | 34.4% | **0.3957** | 0.5039 | 1.1214 | 0.8980 | 1.7174 | 295.36 | 361.27 | 0.82x |
| `scifact/all-MiniLM-L6-v2` | 417.5 | 1.23 | 1.4% | 5.5% | **0.3282** | 0.3725 | 0.7820 | 1.0026 | 1.7366 | 373.72 | 538.47 | 0.69x |
| `nfcorpus/bge-small-en-v1.5` | 251.2 | 2.04 | 11.0% | 32.0% | **0.4228** | 0.4899 | 1.1201 | 1.0580 | 1.9552 | 293.77 | 381.71 | 0.77x |
| `nfcorpus/multilingual-e5-small` | 147.1 | 3.48 | 13.6% | 35.2% | **0.3796** | 0.4169 | 0.9375 | 0.8065 | 1.5398 | 248.05 | 294.24 | 0.84x |
| `nfcorpus/all-MiniLM-L6-v2` | 378.4 | 1.35 | 3.3% | 11.7% | **0.3691** | 0.4113 | 0.8135 | 0.9251 | 1.5736 | 336.01 | 477.34 | 0.70x |
| `locomo` (`N=5,879, T=96`) | 277.2 | 1.39 | 3.8% | 13.5% | **0.3449** | 0.4613 | 0.8430 | 0.8479 | 1.3731 | 306.67 | 433.72 | 0.71x |
| `longmemeval` (`N=10,864, T=96`) | 306.6 | 1.25 | 2.9% | 9.9% | **0.2969** | 0.5437 | 0.9049 | 1.0306 | 1.7664 | 393.70 | 567.17 | 0.69x |

### 5. Real-Corpus `k` Sweep (`T=256`, `bge-small-en-v1.5`)

| Dataset | k | `avg_U` | `M/U` | Ret% | Fwd (ms) | Rev (ms) | Eager (ms) | Lazy Bld (ms) | Arch Bld (ms) | Lazy Peak (KiB) | Arch Peak (KiB) | Lazy/Arch |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `scifact` | 1 | 179.0 | 1.43 | 0.0% | 0.3954 | **0.3209** | 0.5340 | 0.4963 | 0.8551 | 161.05 | 250.41 | 0.64x |
| `scifact` | 2 | 292.0 | 1.75 | 7.0% | 0.4899 | **0.4089** | 0.8012 | 0.7480 | 1.4787 | 253.28 | 370.27 | 0.68x |
| `scifact` | 4 | 445.7 | 2.30 | 12.7% | **0.9853** | 1.0426 | 2.2432 | 1.9214 | 3.5314 | 528.66 | 664.34 | 0.80x |
| `scifact` | 8 | 659.7 | 3.10 | 12.0% | **1.5155** | 1.8121 | 4.2235 | 5.1858 | 7.8220 | 1,321.21 | 1,470.23 | 0.90x |
| `scifact` | 16 | 1,025.3 | 3.99 | 10.0% | **2.6588** | 4.0470 | 10.4043 | 13.7121 | 20.6162 | 3,559.88 | 3,662.46 | 0.97x |
| `nfcorpus` | 1 | 133.0 | 1.92 | 0.0% | 0.3145 | **0.2843** | 0.5304 | 0.4676 | 0.6437 | 130.77 | 198.48 | 0.66x |
| `nfcorpus` | 2 | 206.0 | 2.49 | 8.6% | 0.5189 | **0.4348** | 0.8282 | 0.6356 | 1.1296 | 207.25 | 287.77 | 0.72x |
| `nfcorpus` | 4 | 336.0 | 3.05 | 13.0% | **0.8111** | 0.8220 | 1.6114 | 1.7471 | 3.2616 | 439.46 | 520.95 | 0.84x |
| `nfcorpus` | 8 | 491.3 | 4.17 | 12.5% | **1.4224** | 1.5185 | 4.7266 | 3.5254 | 8.6190 | 1,050.93 | 1,145.52 | 0.92x |
| `nfcorpus` | 16 | 754.7 | 5.43 | 9.6% | **2.6506** | 3.5701 | 8.1400 | 9.4536 | 19.1278 | 2,834.83 | 2,821.12 | **1.00x** |

### 5-Way Synthesis (Honest Negative Results Preserved)

- **High-reuse online SLA + memory winner:** `FreqUndo-Archive` preserves deterministic $O(k^2)$ worst-case `append` and `first(d)` (flip event stays **`10.7-20.2 us`** vs `215.9-3,903.4 us` eager at `r=500..10,000`) while cutting `Lazy` peak memory **`1.55x / 2.87x / 8.93x / 9.65x`** at `k=2/4/8/16` (`19,152.54 -> 1,984.77 KiB` at `k=16`) and `lookup_all` **`4.79x`** (`13.04 -> 2.72 ms`) on the repeated-winner synthetic workload (`U=2k, T=400`).
- **Low-reuse real corpora (negative result):** Across all 8 `k=4` real-corpus rows (`M/U = 1.23-3.48`, median retired pointers `1.4%-13.6%`), `Archive` uses **`18.6%-44.1%` MORE peak memory** than `Lazy` (`Lazy/Arch = 0.69x-0.84x`) and builds **`1.62x-1.91x` slower**. It only breaks even in peak memory at **`M/U = 5.43`** (`nfcorpus T=256, k=16`: `2,834.83 -> 2,821.12 KiB`, `13.71 KiB` saved, `1.0049x`), matching the theorem's $O(Tk + Uk^{3/2})$ regime.
- **Practical default on real corpora (`k=4..16`):** original forward `FreqUndo` still wins **all 8/8** `k=4` rows in build time (`0.297-0.453 ms`) and memory (`67.43-136.06 KiB`), and all `k=4..16` sweep rows.
- **Proof-review corrections applied (Phase 5):** all 6 issues documented in `docs/FREQUNDO_ARCHIVE_PROOF_REVIEW.md` were fixed in `PROOFS.md` and `docs/RESULTS.md` (Prop 2b sentinel & uniform `s(u)`, short-pool & `tau_0` notation, `max(0, c-1)` & 0-based dense IDs, Thm 6 seed/reuse/directory accounting, and the Phase 4 `2/4` `k=1..2` reporting fix + separate `flip_event_us`).

---

## Priority 13 (Phase 6 Addendum): `FreqUndo-Budget` & Controlled 7-Way Real-Corpus Benchmark (`src/eval_freq_undo_7way.py` -> `results/frequndo_7way_results.json`)

Evaluates all seven cumulative-frequency exact indexers (`forward`, `reverse_dense`, `online_eager`, `online_lazy`, `online_archive`, `budget_k` [$B=k$], `budget_k2` [$B=k^2$]) on identical precomputed top-$2k$ shortlist rows (`7` repeats on short/medium streams, `5` on `T>=500`/`T>=1,200`), keeping all Phases 1-5 result files unchanged. Verification totals (corrected per `src/stress_phase6_split.py`): **`512,604`** full-replay checks per endpoint + **`71,648`** reranking stress checks per endpoint (`214,944` spans three budgets: `B=k, 2k, k^2`) = **`584,252` standalone / `589,752` incl. `5,500` real-corpus spot checks per endpoint**; aggregate **`1,245,652`** across both endpoints and all three stress budgets, `0` mismatches.

*Provenance:* Core `BudgetFreqUndo` and `QuadraticTimeFreqUndo` preserved verbatim from `FreqUndoBudget.zip` (`docs/FREQUNDO_BUDGET_NOTE.md`, `results/frequndo_budget_astra_results.txt`, `results/frequndo_budget_astra_stress.txt`, `results/frequndo_budget_astra_bench.txt`).

### 1. Synthetic Churn / Reuse / 15-Rival / Alternating-Rival Sweep (`T=400`, `k in {4, 16}`, peak KiB)

| k | Run | Width | `P` | Ckpt (`B=k` / `B=k^2`) | Term (`uncond`/`k_cond`) | Fwd | Lazy | Archive | Budget `B=k` | Budget `B=k^2` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 2 | 4 | 0 | 0 / 0 | 0 / 796 | 275.4 | 1,205.2 | 1,503.3 | 380.0 | 378.1 |
| 4 | 2 | 3 | 2,388 | 0 / 0 | 0 / 0 | 275.0 | 1,108.7 | 1,408.7 | 403.1 | 402.6 |
| 4 | 399 | 4 | 0 | 0 / 0 | 0 / 1,592 | 33.7 | 1,365.6 | 476.1 | 407.7 | 407.7 |
| 4 | 399 | 3 | 1,600 | 400 / 100 | 0 / 0 | 33.7 | 1,179.1 | 428.4 | 667.4 | 470.6 |
| 4 | 399 | 0 (alt) | 3,184 | 796 / 196 | 0 / 0 | 33.7 | 992.5 | 474.3 | 1,016.6 | 555.9 |
| 16 | 2 | 16 | 0 | 0 / 0 | 0 / 3,184 | 993.3 | 16,414.2 | 17,899.7 | **1,493.4** | **1,493.4** |
| 16 | 2 | 15 | 47,760 | 0 / 0 | 0 / 0 | 993.3 | 16,041.0 | 17,526.5 | **1,490.2** | **1,490.2** |
| 16 | 399 | 16 | 0 | 0 / 0 | 0 / 6,368 | 41.2 | 19,152.5 | 1,984.8 | **1,495.4** | **1,495.4** |
| 16 | 399 | 15 | 6,592 | 400 / 16 | 0 / 0 | 41.2 | 18,406.3 | 1,930.4 | 2,653.1 | **1,573.0** |
| 16 | 399 | 0 (alt) | 50,944 | 3,184 / 192 | 0 / 0 | 41.2 | 13,182.4 | 1,939.6 | 10,785.6 | 2,067.8 |

*(On high churn `k=16, run=2, w=16`, `Budget B=k` uses **`11.99x` less** peak memory than `Archive` and **`10.99x` less** than `Lazy`. On alternating rivals `w=0`, `Budget B=k` hits $\Theta(Tk^2)$ space, scaling linearly with `T` at `k=16`: `T=200 -> 5,361.4 KiB`, `T=400 -> 10,785.6 KiB`, `T=800 -> 21,637.0 KiB` [`ckpt=1,584/3,184/6,384`], while `Budget B=k^2` stays **`5.27x` smaller** at `T=800` [`4,106.9 KiB`, `ckpt=384`] and `Archive` is `3,650.6 KiB`.)*

### 2. Simultaneous-Flip Spike (`5` online variants, `flip_event_us` separate from `max_us`)

| r | Eager `flip` / `max` (us) | Lazy `flip` / `max` (us) | Archive `flip` / `max` (us) | `Budget B=k` `flip` / `max` (us) | `Budget B=k^2` `flip` / `max` (us) |
|---:|---:|---:|---:|---:|---:|
| 500 | 211.1 / 211.1 | 5.8 / 7.7 | 14.4 / 114.4 | **4.4** / 7.7 | **3.2** / 3.6 |
| 2,000 | 764.6 / 764.6 | 7.2 / 9.1 | 17.1 / 98.5 | **4.9** / 10.2 | **3.9** / 8.1 |
| 10,000 | 9,311.2 / 9,311.2 | 14.8 / 131.7 | 19.7 / 69.2 | **7.4** / 17.2 | **5.4** / 14.8 |

*(Both `Budget` endpoints keep `qry_p50_us = 0.6 us` across all three spike sizes.)*

### 3. Block Worst Case (`k=2`, `7`-way)

| T | Fwd (ms) | Rev (ms) | Eager (ms) | Lazy (ms) | Archive (ms) | `Budget B=k` Bld+Lkp (ms) | `Budget B=k^2` Bld+Lkp (ms) | Peak KiB (`Fwd` / `Rev` / `Bk` / `Bk^2`) |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 300 | 9.39 | 0.27 | 0.50 | 0.33 | 1.03 | 0.69 + 0.41 | 0.74 + 0.44 | 86.6 / 4.7 / 108.9 / 101.5 |
| 600 | 32.18 | 0.78 | 1.24 | 0.89 | 2.15 | 1.54 + 0.80 | 1.45 + 1.01 | 192.9 / 10.7 / 218.8 / 204.0 |
| 1,200 | 138.01 | 1.46 | 2.62 | 1.94 | 4.83 | 2.97 + 1.54 | 3.16 + 2.34 | 357.1 / 21.7 / 437.6 / 407.9 |
| 2,400 | 541.59 | 2.72 | 4.34 | 4.34 | 8.75 | 5.50 + 3.22 | 5.24 + 3.70 | 783.0 / 42.0 / 873.5 / 814.1 |

*(At `T=2,400`: `Fwd/Rev = 199.17x`, `Fwd/Lazy = 124.82x`, `Fwd/Eager = 124.68x`, `Fwd/Bk2 = 103.26x`, `Fwd/Bk = 98.48x`, `Fwd/Arch = 61.93x`.)*

### 4. Real Corpora (`BEIR` x 3 embeddings `T=128`, `LoCoMo`/`LongMemEval` `T=96`, `k=4`)

| Dataset / Embedding | `M/U` | `P` med | Ckpt (`k`/`k^2`) | Raw/Qry (`mean`/`max`) | Build ms (`Fwd` / `Rev` / `Bk` / `Bk^2`) | Peak KiB (`Fwd` / `Lazy` / `Arch` / `Bk` / `Bk^2`) |
|---|---:|---:|---:|---:|---|---|
| `scifact/bge-small-en-v1.5` | 1.64 | 81.0 | 3.5 / **0.0** | 0.36 / 3 | 0.445 / 0.527 / 0.458 / **0.425** | 99.1 / 352.6 / 473.2 / 223.1 / 220.7 |
| `scifact/multilingual-e5-small` | 2.96 | 86.0 | 4.0 / **0.0** | 0.43 / 3 | **0.393** / 0.505 / 0.444 / 0.432 | 75.3 / 295.4 / 361.3 / 209.8 / 207.1 |
| `scifact/all-MiniLM-L6-v2` | 1.23 | 39.5 | 0.0 / **0.0** | 0.19 / 3 | **0.339** / 0.384 / 0.389 / 0.385 | 136.1 / 373.7 / 538.5 / 224.2 / 224.1 |
| `nfcorpus/bge-small-en-v1.5` | 2.04 | 89.5 | 4.0 / **0.0** | 0.46 / 3 | 0.441 / 0.469 / 0.392 / **0.384** | 89.5 / 293.8 / 381.7 / 180.6 / 177.0 |
| `nfcorpus/multilingual-e5-small` | 3.48 | 86.5 | 5.5 / **0.0** | 0.46 / 3 | **0.405** / 0.487 / 0.497 / 0.418 | 67.4 / 248.2 / 294.2 / 169.2 / 165.8 |
| `nfcorpus/all-MiniLM-L6-v2` | 1.35 | 54.5 | 2.0 / **0.0** | 0.28 / 4 | 0.422 / 0.415 / 0.359 / **0.357** | 125.1 / 336.0 / 477.1 / 187.2 / 186.2 |
| `locomo` (`N=5,879, T=96`) | 1.39 | 47.0 | 0.5 / **0.0** | 0.29 / 3 | 0.355 / 0.489 / 0.289 / **0.288** | 89.9 / 306.7 / 433.7 / 214.6 / 214.4 |
| `longmemeval` (`N=10,864, T=96`) | 1.25 | 36.0 | 1.0 / **0.0** | 0.21 / 4 | **0.325** / 0.544 / 0.412 / 0.395 | 97.4 / 393.7 / 567.2 / 333.6 / 333.2 |

### 5. Real-Corpus `k` Sweep (`T=256`, `bge-small-en-v1.5`)

| Dataset | k | `M/U` | `P` med | Ckpt (`k`/`k^2`) | Raw/Qry (`mean`/`max`) | Build ms (`Fwd` / `Rev` / `Bk` / `Bk^2`) | Peak KiB (`Fwd` / `Lazy` / `Arch` / `Bk` / `Bk^2`) | Lkp ms (`Arch` / `Bk^2`) |
|---|---:|---:|---:|---:|---:|---|---|---|
| `scifact` | 1 | 1.43 | 0.0 | 0 / 0 | 0.00 / 0 | 0.316 / **0.257** / 0.332 / 0.313 | 106.8 / 161.1 / 250.4 / 201.0 / 201.0 | 0.150 / 0.099 |
| `scifact` | 2 | 1.75 | 21.0 | 2 / 0 | 0.11 / 2 | 0.601 / **0.563** / 0.585 / 0.570 | 127.7 / 253.3 / 370.3 / 227.4 / 226.4 | 0.263 / 0.205 |
| `scifact` | 4 | 2.30 | 211.0 | 12 / 0 | 0.56 / 4 | 1.086 / 0.995 / 1.075 / **0.973** | 161.9 / 529.0 / 664.3 / 312.6 / 300.8 | 0.533 / 0.313 |
| `scifact` | 8 | 3.10 | 869.0 | 25 / 0 | 1.05 / 7 | 1.699 / 2.064 / 1.654 / **1.626** | 253.3 / 1,321.2 / 1,470.2 / 476.7 / 443.9 | 1.160 / 0.651 |
| `scifact` | 16 | 3.99 | 2,979.0 | 20 / 0 | 1.52 / 6 | 3.178 / 5.090 / 2.984 / **2.959** | 354.0 / 3,559.8 / 3,662.5 / **725.4** / **678.5** | 5.041 / **0.905** |
| `nfcorpus` | 1 | 1.92 | 0.0 | 0 / 0 | 0.00 / 0 | 0.406 / **0.271** / 0.410 / 0.313 | 93.0 / 130.8 / 198.5 / 160.7 / 160.7 | 0.166 / 0.115 |
| `nfcorpus` | 2 | 2.49 | 37.0 | 6 / 1 | 0.30 / 2 | 0.613 / 0.524 / 0.462 / **0.443** | 109.2 / 207.2 / 287.8 / 183.2 / 181.2 | 0.220 / 0.187 |
| `nfcorpus` | 4 | 3.05 | 177.0 | 16 / 0 | 0.55 / 3 | 1.015 / 0.951 / 1.030 / **0.910** | 139.3 / 439.5 / 521.0 / 259.6 / 248.6 | 0.450 / 0.347 |
| `nfcorpus` | 8 | 4.17 | 708.0 | 19 / 0 | 1.04 / 4 | **1.433** / 1.963 / 1.461 / **1.433** | 223.6 / 1,050.6 / 1,145.5 / 399.4 / 374.6 | 1.146 / 0.642 |
| `nfcorpus` | 16 | 5.43 | 2,621.0 | 21 / 0 | 1.45 / 7 | **3.161** / 3.958 / 3.179 / 3.315 | 319.4 / 2,834.8 / 2,821.1 / **640.4** / **593.4** | 3.829 / **1.033** |

### 6. Longer-History & Skewed-Reuse Real Probe (`T=1,000, k=4`, `bge-small-en-v1.5`)

| Workload | `M/U` | `fwd_checks` | `P` med | Ckpt (`k`/`k^2`) | Build ms (`Fwd` / `Rev` / `Bk` / `Bk^2`) | Peak KiB (`Fwd` / `Rev` / `Arch` / `Bk` / `Bk^2`) |
|---|---:|---:|---:|---:|---|---|
| `scifact`, uniform replace, `w=0.1` | 9.56 | 536.0 | 407.0 | 29 / **0** | 3.868 / 3.133 / 3.222 / **2.604** | 423.2 / 226.6 / 988.8 / 639.1 / 616.7 |
| `scifact`, Zipf(1.2), `w=0.1` | 14.10 | 177.0 | 122.0 | 8 / **0** | 2.811 / **1.985** / 2.380 / 2.419 | 501.0 / 187.4 / 802.5 / 551.9 / 547.9 |
| `scifact`, Zipf(1.2), `w=0.3` | 20.34 | 191.0 | 109.0 | 5 / **0** | 2.360 / **1.952** / 2.449 / 2.433 | 486.3 / 190.5 / 723.7 / 546.1 / 542.9 |
| `nfcorpus`, uniform replace, `w=0.1` | 13.13 | 556.0 | 314.0 | 31 / **0** | 3.136 / **2.204** / 3.423 / 2.543 | 380.2 / 164.7 / 815.0 / 573.1 / 548.7 |
| `nfcorpus`, Zipf(1.2), `w=0.1` | 17.83 | 263.0 | 160.0 | 8 / **0** | 2.638 / **2.178** / 2.823 / 3.031 | 479.5 / 144.9 / 711.6 / 518.6 / 512.8 |
| `nfcorpus`, Zipf(1.2), `w=0.3` | 25.48 | 185.0 | 122.0 | 6 / **0** | 2.726 / **1.759** / 2.796 / 2.804 | 487.9 / 143.5 / 646.5 / 508.7 / 506.1 |

### 7-Way Synthesis (When Stronger Worst-Case Guarantees Pay Off)

- **Big real-corpus breakthrough:** `FreqUndo-Budget` completely flips the real-corpus story compared to `Lazy` and `Archive`. Across all 8 `k=4` real rows, `Budget B=k^2` triggers **`0.0` checkpoints**, checks only **`0.19-0.46` mean raw labels/query** (`max=3-4`), cuts peak memory **`1.18x-1.80x` below `Lazy`** and **`1.70x-2.56x` below `Archive`**, and matches or beats `Forward` in build time on **`4/8` rows**. At `k=16` (`T=256`), it cuts `Archive` peak memory **`5.40x`** on `SciFact` (`3,662.5 -> 678.5 KiB`) and **`4.75x`** on `NFCorpus` (`2,821.1 -> 593.4 KiB`) and beats `Archive` in `lookup_all` by **`5.57x`** on `SciFact` (`5.041 -> 0.905 ms`).
- **When `Forward` actually loses on real data:** On `T=1,000` uniform/Zipfian real streams (`M/U=9.56-25.48`), `Budget B=k^2` still fires **`0` checkpoints on 6/6 rows**, beats `Forward` in build time on **`3/6` rows** (up to **`1.49x` faster**: `3.868 -> 2.604 ms` on `scifact uniform w=0.1`), and narrows peak memory to **`+3.7%` over `Forward`** on `nfcorpus zipf w=0.3` (`487.9 -> 506.1 KiB`, vs `Archive`'s `+32.5%`).
- **Where `Forward` and `Reverse` still win (honest trade-offs):** `Forward` still uses the least peak memory **among online indexes** on all real rows (`1.04x-3.42x` smaller than `Budget`; the `3.42x` gap on `longmemeval` comes from `O(N)` dense arrays `slots`/`tail`/`mark` at `N=10,864, T=96`), and offline `FreqUndo-Reverse` wins **all 6/6** `T=1,000` rows in memory (`143.5-226.6 KiB`) and `5/6` in build time, plus the `T=2,400` block worst case (`2.72 ms`, `42.0 KiB`, `199.17x` vs `Forward`).
- **Exact worst-case cost of `B=k^2`:** Linear $O(Tk)$ history space comes at a proven tight **`O(k^3)` worst-case lookup** (`Proposition 8b`: `276,640` raw checks at `k=65` vs `6,240` for `B=k`). On `B=k`, `O(k^2)` lookup holds, but alternating disjoint rivals force $\Theta(Tk^2)$ space (`T=200/400/800` at `k=16` -> `5,361/10,786/21,637 KiB`).

---

## Priority 14 (Phase 6b Audit): Checkpoint Ablation (`NoCheckpoint`, `RawRows`), `T=10k-100k`, and Total Cost (`src/eval_phase6_audit.py` -> `results/phase6_audit_results.json`)

Directly tests whether `Budget`'s practical speedups come from **checkpointing** or simply from **deferring work until lookup**, comparing `Forward`, offline `Reverse`, `Budget B=k`, `Budget B=k^2`, `NoCheckpoint` (threshold disabled), and `RawRows` (`O(k)` append, `O(Tk)` history space, `O(Tk)` worst-case lookup, retains `row[k:]` triples) on identical rows and identical sampled omission IDs. Verification: **`584,252`** standalone checks each for `RawRows` and `NoCheckpoint` + **`558`** real-corpus brute-force spot checks + exact 6-way agreement across all `44` cells, `0` mismatches.

*Provenance:* Controls preserved verbatim from `Phase6Audit.zip` (`docs/PHASE6_AUDIT_NOTE.md`, `src/raw_baselines.py`, `results/phase6_audit_astra_*.txt`).

### 1. Synthetic Repeated-Rival Control (`k=2`, Checkpoints Active)

| T | Distinct Ckpt | Build ms (`Bk^2` / `NoCkpt` / `RawRows`) | Mean Lookup us (`Bk^2` / `NoCkpt` / `RawRows`) | Speedup vs `NoCkpt` / `RawRows` | Crossover Queries (`NoCkpt` / `RawRows`) |
|---:|---:|---|---:|---:|---:|
| 128 | 16 | 0.334 / 0.271 / 0.114 | **2.22** / 16.17 / 10.47 | 7.3x / 4.7x | 4.5 / 26.7 |
| 512 | 64 | 1.052 / 0.844 / 0.363 | **1.67** / 44.39 / 26.03 | 26.5x / 15.6x | 4.9 / 28.3 |
| 2,048 | 256 | 5.186 / 3.685 / 1.539 | **2.39** / 171.42 / 122.45 | 71.8x / 51.3x | 8.9 / 30.4 |
| 4,096 | 512 | 9.014 / 7.706 / 2.789 | **2.25** / 340.29 / 227.46 | **151.0x / 101.0x** | 3.9 / 27.6 |

*(On repeated-rival streaks, checkpoints keep lookup flat at `1.67-2.39 us` and reduce `f=1.0` total cost at `T=4,096` from `1,401.55 ms` `NoCkpt` and `934.47 ms` `RawRows` to **`18.24 ms`**.)*

### 2. Real-Corpus Controls (`T=96/128, k=4`, `10` / `8` streams) & Reachable Memory Reversal (`T=256, k=4..16`)

Across the 8 `k=4` real-corpus rows (`BEIR` x 3 embeddings, `LoCoMo`, `LongMemEval`), `Budget B=k^2` opened **`0.0` checkpoints** everywhere (`Budget B=k`: `0.0-6.0`), and **`RawRows` beat `Budget B=k^2` on `8/8` build times, `8/8` lookup latencies (`0.93-1.14 us` vs `1.14-1.33 us`), `8/8` incremental peaks, and `7/8` reachable footprints** (exception: `nfcorpus/multilingual-e5-small`, `197` vs `188 KiB`).

On larger `k` (`T=256`, `bge-small-en-v1.5`), `RawRows`'s retained references to `row[k:]` score triples **reverse the memory ranking** between incremental peak and full reachable object footprint:

| Dataset | k | `Bk^2` Peak / Reachable (KiB) | `RawRows` Peak / Reachable (KiB) | `RawRows / Bk^2` Reachable |
|---|---:|---:|---:|---:|
| `scifact` | 4 | 301 / 344 | **155** / 373 | 1.08x |
| `scifact` | 8 | 444 / 530 | **218** / 751 | 1.42x |
| `scifact` | 16 | 679 / **881** | **320** / 1,507 | **1.71x** |
| `nfcorpus` | 4 | 249 / 286 | **129** / 322 | 1.13x |
| `nfcorpus` | 8 | 375 / 459 | **182** / 681 | 1.48x |
| `nfcorpus` | 16 | 593 / **787** | **270** / 1,373 | **1.74x** |

### 3. Long Real-Corpus Scale (`T=10,000, 50,000, 100,000`, `k=4`, `bge-small-en-v1.5`)

| Dataset | `T` | Sampling | `w` | Ckpt (`k`/`k^2`) | Build ms (`Fwd` / `Rev` / `Bk^2` / `NoCkpt` / `Raw`) | Mean Lkp us (`Bk^2` / `NoCkpt` / `Raw`) | Peak KiB (`Bk^2` / `Raw`) | Reach KiB (`Bk^2` / `Raw`) |
|---|---:|---|---:|---:|---|---|---|---|
| `scifact` | 10,000 | uniform | 0.1 | 51 / **0** | 34.5 / 22.1 / 23.8 / 23.4 / **11.7** | 1.94 / 2.12 / **1.56** | 3,554 / **1,159** | 4,497 / **1,713** |
| `scifact` | 10,000 | Zipf(1.2) | 0.1 | 24 / **0** | 32.7 / 19.4 / 20.7 / 20.6 / **11.8** | 1.71 / 1.66 / **1.26** | 3,498 / **1,093** | 4,418 / **1,406** |
| `scifact` | 10,000 | Zipf(1.2) | 0.3 | 14 / **0** | 30.8 / 19.5 / 22.6 / 24.1 / **13.4** | 1.89 / 1.98 / **1.28** | 3,469 / **1,068** | 4,351 / **1,330** |
| `nfcorpus` | 10,000 | uniform | 0.1 | 33 / **0** | 29.5 / 22.6 / 24.5 / 23.4 / **11.2** | 2.28 / 2.36 / **1.41** | 3,472 / **1,102** | 4,352 / **1,525** |
| `nfcorpus` | 10,000 | Zipf(1.2) | 0.1 | 18 / **0** | 28.8 / 19.4 / 24.6 / 21.3 / **12.9** | 2.02 / 1.85 / **1.34** | 3,444 / **1,065** | 4,238 / **1,348** |
| `scifact` | 50,000 | uniform | 0.1 | 58 / **0** | 186.1 / 105.7 / 111.8 / 109.6 / **60.4** | 2.37 / 2.40 / **1.54** | 16,078 / **4,942** | skipped |
| `scifact` | 50,000 | Zipf(1.2) | 0.1 | 24 / **0** | 126.7 / 86.5 / 109.8 / 104.4 / **63.5** | 1.81 / 1.94 / **1.24** | 16,011 / **4,859** | skipped |
| `nfcorpus` | 50,000 | Zipf(1.2) | 0.1 | 21 / **0** | 146.7 / 93.2 / 110.8 / 118.0 / **61.5** | 1.91 / 2.37 / **1.46** | 15,949 / **4,822** | skipped |
| `scifact` | 100,000 | uniform | 0.1 | 51 / **0** | — / — / 245.8 / 251.8 / **133.4** | 2.67 / 2.32 / **1.58** | 31,691 / **9,609** | skipped |
| `scifact` | 100,000 | Zipf(1.2) | 0.1 | 23 / **0** | — / — / 228.6 / 218.3 / **118.3** | 2.00 / 2.06 / **1.27** | 31,632 / **9,544** | skipped |

### 4. Total Cost by Deletion Frequency (`SciFact`, uniform replace, `w=0.10`, ms)

| `T` | Method | `f=0.001` | `f=0.01` | `f=0.05` | `f=0.25` | `f=1.0` |
|---:|---|---:|---:|---:|---:|---:|
| 10,000 | `RawRows` (online) | **11.7** | **11.9** | **12.5** | **15.6** | 27.3 |
| 10,000 | `Reverse` (offline) | 22.1 | 22.1 | 22.1 | 22.1 | **22.1** |
| 10,000 | `Budget B=k^2` (online) | 23.8 | 24.0 | 24.7 | 28.6 | 43.2 |
| 10,000 | `Forward` (online) | 34.5 | 34.5 | 34.5 | 34.5 | 34.5 |
| 50,000 | `RawRows` (online) | **60.5** | **61.2** | **64.2** | **79.6** | 137.2 |
| 50,000 | `Reverse` (offline) | 105.7 | 105.7 | 105.7 | 105.7 | **105.7** |
| 50,000 | `Budget B=k^2` (online) | 111.9 | 113.0 | 117.7 | 141.4 | 230.2 |
| 50,000 | `Forward` (online) | 186.1 | 186.1 | 186.1 | 186.1 | 186.1 |
| 100,000 | `RawRows` (online) | **133.6** | **135.0** | **141.3** | **173.0** | **291.6** |
| 100,000 | `Budget B=k^2` (online) | 246.0 | 248.4 | 259.1 | 312.6 | 513.1 |

### 5. Checkpoint Activation Sweep (`T=10,000`, `Q=16..300`, `w_freq=0.10..3.00`)

Across all `12` high-repetition/high-weight real-corpus cells, **`Budget B=k^2` opened `0` checkpoints on `12/12` cells**, and `Budget B=k` opened `0` checkpoints on all `10/10` `Q=16` cells (`P = 4..350`, only `2` on `Q=64 w=1.0` and `14` on `Q=300 w=1.0`). At `SciFact k=16, Q=16, w=1.00`, `RawRows` used **`1,939 KiB`** peak (**`8.16x` smaller than `Forward`'s `15,824 KiB`**) and **`1,976 KiB`** reachable (**`7.53x` smaller than `Budget`'s `14,874 KiB`**). Overall, across all **`40` real-corpus cells** in this suite (`T=96..100,000`), `Budget B=k^2` opened **`0` checkpoints on `39/40` cells** (`1` on `nfcorpus T=256, k=2`).

### Bottom Line for the Paper

- **Deferred evaluation, not checkpointing, explains `Budget`'s real-corpus speedups:** `Budget B=k^2` and `NoCheckpoint` are practically indistinguishable on real corpora (`39/40` zero-checkpoint cells).
- **Simple online baseline wins typical real corpora:** `RawRows` beats every other online index in build time, lookup latency, and total cost for `f=0.001..1.0` through `T=100,000` (with offline `Reverse` winning `f=1.0` at `T=10k-50k`). On `k=4..16` with `T=256`, `RawRows`'s retained `row[k:]` triples inflate its reachable footprint `1.08x-1.74x` above `Budget`.
- **Worst-case guarantees earn their cost under adversarial/repeated-rival streaks:** Checkpoints flatten `Budget`'s lookup from `340.29 us` (`NoCheckpoint`) and `227.46 us` (`RawRows`) to **`2.25 us`** (`151.0x` / `101.0x` faster at `T=4,096`), crossing over in `4-30` queries.

---

## Priority 15 (Phase 7): Order Sensitivity, $\Omega(T)$-Bit Lower Bound, and Real-Corpus Order Experiments (`src/order_effect*.py`, `src/eval_real_order_sensitivity.py`)

*Provenance:* Synthetic theorems and constructions preserved from `OrderEffect.zip` (`docs/ORDER_EFFECT_PROOF.md`, `docs/ORDER_EFFECT_NOTE.md`, `results/order_effect_astra_*.txt`), independently audited (typo `(2j,2j,j) -> (2j,3j,j)` fixed and full `u`-flip suffix spread bound verified) and reproduced locally (`0` mismatches).

### 1. Synthetic Identical-State Order Effect (`T=99,996, r=14,285, k=2`, fixed unit cosine vectors, `0.1*log1p(c)`)

Both histories share the exact same 3 documents, 3 fixed unit cosine queries, query histogram, original per-query winners, prefix through omitted read `d=42,856`, and original final counts **`(57141, 85711, 57140)`**.

| Metric | Interleaved (`g=1`) | Grouped (`g=14,285`) |
|---|---:|---:|
| Conditional events / forced events | 14,285 / 0 | 1 / 0 |
| `Budget` checkpoints (`k=2, B=4`) | 3,571 | 0 |
| Changed winner sets after deleting `d=42,856` | **14,284** | **0** |
| Exact final counts | `(42856, 99995, 57139)` | `(57140, 85711, 57139)` |
| Oracle local repair (`w, y` only) | `(42856, 85711, 57139)` (short on `x` by `14,284`) | `(57140, 85711, 57139)` (err `0`) |
| Held-out probe `D` top-2 (exact / local) | `yx` / `yw` | `yw` / `yw` |
| Local `dose.py` lookup (`Budget` / `NoCkpt` / `RawRows`) | **`2.198 us`** / `1,631.262 us` / `1,626.532 us` | `1.326 us` / `1.559 us` / **`1.255 us`** |

*(At `r=14,285`, the strict score perturbation tolerance is `±5.83e-7`; float32 and float64 both yield `0` non-strict gaps across all probes. Across `32` shuffles of `r=1,024`, median checkpoints drop from `256` to `0.0` [max `1`]. Exhaustive Theorem 10 check verified all $2^1+\dots+2^8 = 510$ histories through `m=8` bits, `T=113`.)*

### 2. Real-Corpus Order Sensitivity (`results/real_order_sensitivity_results.json`, Untouched Original Cosine Scores)

Fixed real-query multisets (`A`: random `Q=64, R=8, T=512` on BEIR; `Q=48, R=8, T=384` on LoCoMo/LongMemEval; `B`: naturally close queries selected by pure-cosine margin `<= 0.015`, `Q=32, R=16, T=512`, no score tuning). Dynamic rankings recomputed after every reordering across `grouped` (`G`), `interleaved` (`I`), and `20` random shuffles.

- **Summary across all `28` real-corpus cells:**
  - `I conditional > G conditional`: **`28 / 28`** cells!
  - `Budget B=k` checkpoints `> 0`: **`0 / 28` Grouped**, **`27 / 28` Interleaved** (up to `31`).
  - `Budget B=k^2` checkpoints `> 0`: **`0 / 28` Grouped**, **`12 / 28` Interleaved** (up to `11` on `B_scifact_margin015 k=2 w=0.30` and `10` on `B_locomo_margin015 k=2 w=0.30`).
  - Exact final-count collisions across permutations: **`0 / 28`** (L1 distances `32` to `864`) — real embeddings naturally shift final counts alongside deletion cascades.

| Cell | k | `w` | Cond (`G` / `I` / Shuf med) | Ckpt `B=k` (`G`/`I`) | Ckpt `B=k^2` (`G`/`I`) | Mean Changed (`G`/`I`, max `I`) | Oracle Local L1 (`G`/`I`) | I Lkp us (`Bk^2`/`Raw`) |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| `A_scifact` | 2 | 0.1 | 2 / 68 / 27.5 | 0 / 13 | 0 / **3** | 0.25 / 4.19 (108) | 0.25 / 6.75 | 0.66 / 0.74 |
| `A_scifact` | 4 | 0.3 | 10 / 194 / 80.0 | 0 / 28 | 0 / 0 | 1.75 / 10.41 (220) | 1.75 / 18.28 | 1.15 / 1.27 |
| `A_nfcorpus` | 2 | 0.1 | 2 / 34 / 34.0 | 0 / 3 | 0 / 0 | 0.50 / 4.09 (117) | 0.50 / 6.19 | **0.72** / 1.51 |
| `A_nfcorpus` | 4 | 0.1 | 5 / 89 / 78.5 | 0 / 6 | 0 / 0 | 0.00 / **18.22** (**391**) | 0.00 / **36.38** | 1.30 / 1.22 |
| `A_nfcorpus` | 4 | 0.3 | 10 / 60 / 70.0 | 0 / 6 | 0 / 0 | 2.00 / **18.25** (**394**) | 2.50 / **41.47** | 1.13 / 0.90 |
| `A_locomo` | 4 | 0.3 | 7 / 102 / 50.0 | 0 / 5 | 0 / 0 | 1.00 / 1.97 (21) | 1.00 / 2.88 | **1.08** / 2.67 |
| `B_scifact_margin015` | 2 | 0.3 | 0 / 88 / 14.0 | 0 / **31** | 0 / **11** | 0.00 / 2.31 (47) | 0.00 / 2.31 | 0.72 / 0.61 |
| `B_nfcorpus_margin015` | 4 | 0.3 | 5 / 151 / 38.0 | 0 / **29** | 0 / 1 | 4.00 / 4.03 (47) | 4.50 / 4.88 | 1.19 / 1.02 |
| `B_locomo_margin015` | 2 | 0.3 | 1 / 64 / 11.0 | 0 / **24** | 0 / **10** | 0.00 / 2.09 (31) | 0.00 / 3.06 | 0.58 / 0.55 |
| `B_locomo_margin015` | 4 | 0.3 | 1 / 72 / 33.0 | 0 / 12 | 0 / 0 | 0.50 / 4.62 (77) | 0.50 / 9.00 | 0.91 / 0.77 |
| `B_longmemeval_margin015` | 4 | 0.3 | 0 / 35 / 30.0 | 0 / 6 | 0 / 0 | 0.00 / 4.00 (79) | 0.00 / 8.38 | 1.02 / 1.02 |

*(Note: `Budget B=k^2` checkpoints turned ON naturally on `12/28` interleaved real-embedding cells — vs `0/28` grouped — and `Budget` outperformed `RawRows` by `2.10x` on `A_nfcorpus k=2` and `2.47x` on `A_locomo k=4 w=0.30`. Meanwhile, the extreme `740x` latency gap remains specific to sustained matched-margin synthetic cycles.)*

*(Note: `Budget B=k^2` checkpoints turned ON naturally on `12/28` interleaved real-embedding cells — vs `0/28` grouped — and `Budget` outperformed `RawRows` by `2.10x` on `A_nfcorpus k=2` and `2.47x` on `A_locomo k=4 w=0.30`. Meanwhile, the extreme `740x` latency gap remains specific to sustained matched-margin synthetic cycles.)*

---

## Priority 16 (Phase 8): Single Adjacent Swap (`0.03466` Constant Margin), $\ell_1$ Noncontraction & Real-Corpus Identical-State Collisions (`src/balanced_swap.py`, `src/verify_swap_audit.py`, `src/eval_real_swap_audit.py`)

*Provenance:* Theorems 11-12, Corollary 2, Proposition 13, and standalone verification preserved from `SwapAudit.zip` (`docs/SWAP_AUDIT_PROOF.md`, `docs/SWAP_AUDIT_NOTE.md`, `results/swap_audit_astra_*.txt`), independently audited (all proofs airtight; noted $\ell_1$ change is always a nonnegative even integer) and reproduced locally (`0` mismatches).

### 1. Synthetic Two-Query Single-Swap Construction (`T=100,000, k=2, f(c)=0.1*log1p(c)`)

`Left = B A B S` vs `Right = B B A S` (one adjacent swap at indices `1, 2`; **constant cutoff margin `v = 0.05 ln 2 = 0.034657` independent of `T`**; survived all `64` corners of `±0.017` perturbations at `T=100`):

- Both clean runs: identical original winner sets (`{x, z}` throughout), identical count trajectories, final counts **`(100000, 0, 100000)`**, `0` `Budget` checkpoints.
- Deleting index `0`: **`Left`** flips all **`99,999`** retained reads (`(0, 99999, 99999)`; oracle local repair `(0, 0, 99999)`, wrong by `99,999` on untouched `y`; held-out probe `B` disagrees); **`Right`** changes **`0`** reads (`(99999, 0, 99999)`).
- Verification: **`144,342`** $\ell_1$ noncontraction checks, **`176,418`** two-event equivalences, **`16,500`** full swap/omission replays (`15,504` matched, `447` witnesses), and **`13,920`** directed pair checks (`5,606` replayed hits), **`0` mismatches**.

### 2. Priority 1: Exact Identical-State Adjacent-Swap Collisions on Existing Real Schedules (`results/real_swap_audit_results.json`)

Scanned **full untouched `[Q, N]` float64 cosine matrices** (`BAAI/bge-small-en-v1.5`, no top-2k truncation, zero score edits) across `76` real schedules (`without_replacement`, Phase 7 `A` random multisets, Phase 7 `B` natural `margin <= 0.015` multisets). Every witness is **guaranteed** by **Theorem 12 + Corollary 2** to yield identical original final counts and strictly distinct deleted final counts.

- **Headline:** **`782` exact identical-state witnesses across `326` distinct `(schedule, d)` pairs and `42 / 76` real schedules** (`485,366` eligible `(d, t)` triples searched, `483,634` clean-matched; including `2 / 2` `grouped` and `7 / 8` `without_replacement`, `0` mismatches on full-replay verification of the immediate-gap-selected witness per cell).

| Existing Schedule (Real, Unmodified) | k | `w` | Witnesses | `d` Hit / Sampled | Replayed `immediate_gap -> final_gap` |
|---|---:|---:|---:|---:|---|
| `scifact_wor` (zero query repetition) | 4 | 0.10 | 13 | 4 / 48 | `d=51, t=60`: `2 -> 4` |
| `nfcorpus_wor` (zero query repetition) | 4 | 0.10 | 23 | 14 / 48 | `d=95, t=98`: `2 -> 2` |
| `locomo_wor` (zero query repetition) | 4 | 0.10 | **71** | **29 / 48** | `d=23, t=26`: `4 -> 466` |
| `locomo_wor` (zero query repetition) | 4 | 0.30 | 4 | 2 / 48 | `d=2, t=8`: `4 -> 496` |
| `longmemeval_wor` (zero query repetition) | 4 | 0.10 | 21 | 7 / 48 | `d=51, t=53`: `2 -> 26` |
| `A_scifact_interleaved` | 2 | 0.10 | 7 | 1 / 32 | `d=14, t=43`: `4 -> 874` |
| `A_longmemeval_grouped` | 4 | 0.10 | 1 | 1 / 32 | `d=4, t=7`: `4 -> 832` |
| `A_longmemeval_interleaved` | 4 | 0.10 | 55 | 19 / 32 | `d=29, t=45`: `4 -> 494` |
| `B_nfcorpus_m015_shuffle0` | 4 | 0.10 | 4 | 1 / 32 | `d=6, t=10`: `2 -> 988` |
| `B_locomo_m015_shuffle0` | 4 | 0.30 | 2 | 2 / 32 | `d=14, t=16`: `4 -> 990` |
| `B_locomo_m015_interleaved` | 2 | 0.30 | 1 | 1 / 32 | `d=14, t=15`: `2 -> 992` |

*(For `B_locomo_m015_interleaved` with `T=512, k=2, d=14, t=15`, the initial post-swap gap of `2` is amplified **`496x`** to `992` against the sharp family-wide ceiling $2 + 2 + 494 \cdot 4 = 1,980$ [`src/check_phase8_bound.py`, `docs/PHASE8_REVIEW.md`], and mathematically guarantees **at least `248` of the `495` subsequent reads** returned different winner sets [actually **`495/495`** in Priority 17]. Also note `locomo_wor`'s `29/48 = 60.4%` is an existence rate across searched adjacent swaps, not the probability that a random swap diverges.)*

### 3. Priority 2: Directed & Mutual Query-Pair Search on Full Unmodified `[Q, N]` Matrices (**`16 / 16` Positive**)

*(Generated schedules using unmodified real cosine scores, distinct from observed user histories. Totals below are **pair-by-configuration** sums overlapping across weights: `w=0.10` has `11,540` strict / `1,719` mutual; `w=0.30` has `597,631` strict / `127,150` mutual; combined `609,171` strict / `128,869` mutual. Best directed and best mutual examples are separated below because `13/16` cells select different pairs. Probe `B` is a **repeated** probe, not a held-out query.)*

| Dataset | k | `w` | Strict Directed Hits | Mutual Pairs | Best Directed (`margin` / `L1_1000` / `probe B`) | Best Mutual (`margin` / `L1_1000` / `probe B`) |
|---|---:|---:|---:|---:|---|---|
| `scifact` | 2 | 0.10 | 262 | **34** | `0.02776` / `1,996` / `True` | `0.01108` / `1,998` / `True` |
| `scifact` | 2 | 0.30 | 29,298 | **7,198** | `0.05012` / `3,992` / `True` | `0.03436` / `3,996` / `True` |
| `scifact` | 4 | 0.10 | 128 | **36** | `0.00880` / `5,992` / `True` | `0.00731` / `1,998` / `True` |
| `scifact` | 4 | 0.30 | 23,252 | **4,823** | `0.02253` / `7,990` / `True` | `0.01734` / `7,992` / `True` |
| `nfcorpus` | 2 | 0.10 | 1,172 | **60** | `0.02485` / `1,998` / `True` | `0.02485` / `1,998` / `True` |
| `nfcorpus` | 2 | 0.30 | 64,133 | **21,454** | `0.04868` / `3,994` / `True` | **`0.04503`** / `3,996` / `True` |
| `nfcorpus` | 4 | 0.10 | 371 | **26** | `0.01117` / `3,996` / `True` | `0.01117` / `3,996` / `True` |
| `nfcorpus` | 4 | 0.30 | 56,104 | **16,455** | `0.04400` / `7,992` / `True` | `0.02628` / `7,992` / `True` |
| `locomo` | 2 | 0.10 | 5,924 | **892** | `0.03143` / `1,998` / `True` | `0.02755` / `1,998` / `True` |
| `locomo` | 2 | 0.30 | 231,885 | **43,471** | `0.06134` / `3,996` / `True` | `0.04485` / `1,998` / `True` |
| `locomo` | 4 | 0.10 | 2,851 | **517** | `0.01979` / `1,996` / `True` | `0.01680` / `1,998` / `True` |
| `locomo` | 4 | 0.30 | 142,349 | **25,450** | `0.02977` / `7,990` / `True` | `0.02901` / `3,996` / `True` |
| `longmemeval` | 2 | 0.10 | 574 | **98** | `0.02398` / `3,996` / `True` | `0.02157` / `3,996` / `True` |
| `longmemeval` | 2 | 0.30 | 31,825 | **5,508** | `0.06330` / `3,994` / `True` | **`0.04996`** / `3,996` / `True` |
| `longmemeval` | 4 | 0.10 | 258 | **56** | `0.01241` / `3,992` / `True` | `0.01090` / `1,998` / `True` |
| `longmemeval` | 4 | 0.30 | 18,785 | **2,791** | `0.03351` / `7,988` / `True` | `0.02111` / `7,992` / `True` |

*(Every single best mutual pair attains the exact Proposition 13 formula $L_1 = 2p(T-1)$ at `T=1,000`: `1,998` for $p=1$, `3,996` for $p=2$, `7,992` for $p=4$.)*

---

## Priority 17 (Phase 9): Downstream Cascades, Genuinely Unseen Queries, Per-Conversation Isolation & Local LLM Check (`src/eval_phase9_downstream.py` -> `results/phase9_downstream_results.json`)

### 1. Real Exact Identical-State Swap Witnesses: Trajectories & Genuinely Unseen Queries

Full counterfactual replay of both deleted histories (`H_orig - {d}` vs `H_swap(t) - {d}`), checking **every query in the corpus that never appeared in the schedule** (`unseen_q`):

| Witness (`dataset`, `k`, `w`) | `gap` (init -> final) | Amp. | Changed / Remaining (LB) | `L1` at `+10 / +50 / +100 / +250` | Unseen Diff (`%`) | Gold `Hit@k` (`orig` -> `swap`, Flips) |
|---|---:|---:|---:|---|---:|---|
| `B_locomo_m015_interleaved` (`k=2, w=0.30`) | `2 -> 992` | **496.0x** | **495 / 495** (`248`) | `22 / 102 / 202 / 502` | **1,502 / 1,502** (`100%`) | `0.0007 -> 0.0020` (`2` flips) |
| `B_locomo_m015_shuffle0` (`k=4, w=0.30`) | `4 -> 990` | 247.5x | 493 / 494 (`124`) | `22 / 102 / 202 / 502` | **1,502 / 1,502** (`100%`) | `0.0020 -> 0.0020` (`0`) |
| `B_nfcorpus_m015_shuffle0` (`k=4, w=0.10`) | `2 -> 988` | **494.0x** | **493 / 500** (`124`) | `12 / 88 / 188 / 488` | **291 / 291** (`100%`) | `0.0550 -> 0.0515` (**`9` flips**) |
| `A_scifact_interleaved` (`k=2, w=0.10`) | `4 -> 874` | 218.5x | 436 / 467 (`218`) | `6 / 48 / 144 / 440` | **236 / 236** (`100%`) | `0.0042 -> 0.0042` (`0`) |
| `A_longmemeval_grouped` (`k=4, w=0.10`) | `4 -> 832` | 208.0x | **375 / 375** (`104`) | `38 / 118 / 218 / 582` | **452 / 452** (`100%`) | `0.0022 -> 0.0022` (`2` flips) |
| `locomo_wor` (`k=4, w=0.10`, zero rep.) | `4 -> 466` | **116.5x** | 213 / 228 (`58`) | `10 / 76 / 180 / -` | **1,278 / 1,278** (`100%`) | `0.0000 -> 0.0000` (`0`) |
| `longmemeval_wor` (`k=4, w=0.10`, zero rep.) | `2 -> 26` | 13.0x | 12 / 201 (`3`) | `8 / 22 / 26 / -` | `0 / 244` (`0%`) | `0.0 -> 0.0` (`0`) |
| `scifact_wor` (`k=4, w=0.10`, zero rep.) | `2 -> 4` | 2.0x | 1 / 194 (`1`) | `2 / 4 / 4 / -` | `0 / 44` (`0%`) | `0.0 -> 0.0` (`0`) |
| `nfcorpus_wor` (`k=4, w=0.10`, zero rep.) | `2 -> 2` | 1.0x | 0 / 156 (`0`) | `2 / 2 / 2 / -` | `0 / 67` (`0%`) | `0.0 -> 0.0` (`0`) |

*Mechanistic caveat (critical):* Notice the low absolute `Hit@k` (`0.000–0.055`) at `T=256–512` under uncapped cumulative `w * log1p(c)`. Because popular documents quickly accumulate large counts (`bonus >> cosine margin`), **one early adjacent swap redirects which document captures the runaway feedback loop** (`2 -> 12 -> 88 -> 188 -> 488 -> 988`), flipping `100%` of genuinely unseen queries onto a different runaway winner. Small-gap `wor` witnesses (`2 -> 2, 4, 26`) stay localized (`0` unseen flips).

*(Confirmed exact Phase 9 gold `Hit@k` transition breakdown from `results/phase9_downstream_results.json`: **`13` flips = `7` gains + `6` losses** — `B_locomo_m015_interleaved`: `1 -> 3` [`2` gains, `0` losses]; `B_nfcorpus_m015_shuffle0`: `16 -> 15` [`4` gains, `5` losses]; `A_longmemeval_grouped`: `1 -> 1` [`1` gain, `1` loss]; all other six witnesses `0`. The 36-query local LLM sample missed all 13.)*

### 2. Strict Per-Conversation Memory Isolation (`LoCoMo`, All `10 / 10` Conversations Positive)

Zero cross-conversation pooling (`without_replacement`, `80%` schedule / `20%` genuinely unseen queries, `sample=32` deletions/conv, `w=0.10`):
- **`k=4, w=0.10`:** **`10 / 10` conversations** have exact identical-state adjacent-swap witnesses (**`376` total**, `12–114` per conv) and mutual unmodified pairs (**`531` total**, `28–125` per conv; `2,860` strict directed hits). **`5 / 10` conversations** (`conv=0, 1, 7, 8, 9`) show unseen-query flips; in **`conv=7`** (`681` docs, `191` qs), one swap amplifies **`gap = 4 -> 248`** and flips **`37 / 39` (`94.9%`)** genuinely unseen queries.
- **`k=2, w=0.10`:** **`10 / 10` conversations** positive (**`383` total witnesses**, **`894` mutual pairs**).

### 3. Local Downstream LLM Check (`Qwen/Qwen2.5-1.5B-Instruct`, `36` Genuinely Unseen Displaced Queries)

Greedy decoding (`do_sample=False, max_new_tokens=64`), conditional on genuinely unseen queries whose top-`k` set differed between `H_orig - {d}` and `H_swap(t) - {d}`:
- **Total:** **`5 / 36` (`13.9%`)** exact answer diffs, **`2 / 36` (`5.6%`)** abstention flips (`locomo`: `2/18` diffs, `1` abstain flip; `nfcorpus`: `2/6` diffs, `1` abstain flip; `longmemeval`: `1/6` diff; `scifact`: `0/6`).
- *Limitations:* `hit_flips=0` inside the `36`-query sample (the `2` `locomo` and `9` `nfcorpus` gold-evidence flips occurred past the first `8` unseen queries capped before sorting); small 1.5B model with partial CPU offload under `device_map="auto"`. Multi-family 7B evaluation on Kaggle remains a clean follow-up.

---

## Priority 18 (Phase 10): Bounded Frequency Bonuses, High-Quality Real Cascades & `CapIndex` (`src/eval_phase10_capped.py` -> `results/phase10_capped_results.json`)

*Provenance:* Theorems 14-16 and standalone verification preserved verbatim from `Phase9Review.zip` (`docs/PHASE10_PROPOSITIONS.md`, `docs/PHASE10_NOTE.md`, `results/phase10_astra_*.txt`), independently audited (all proofs airtight) and reproduced locally (`41,472` exhaustive, `13,997` random, `12` tightness, `1,172` decoded schedules, `17,496` bounded perturbations, and `T=100,000` capped `98%` Hit@2 demos, `0` mismatches).

### 1. Quality-Certificate Curve (`f(c) = min(w * log1p(c), C)`, `k=4`, Frozen Unseen Probes)

| Dataset (`T` / probes / `dense Hit@4`) | `w=0.02, C=0.04 (h=7)` (`L` / `Hit` / `U`) | `w=0.10, C=0.04 (h=1)` (`L` / `Hit` / `U`) | `w=0.10, C=0.12 (h=3)` (`L` / `Hit` / `U`) | `w=0.10, C=inf` (`L` / `Hit` / `U`) |
|---|---|---|---|---|
| `scifact` (`240` / `60` / **`0.667`**) | `0.467` / **`0.617`** / `0.917` | `0.467` / **`0.583`** / `0.917` | `0.117` / `0.467` / `1.000` | `0.000` / **`0.000`** / `1.000` |
| `nfcorpus` (`258` / `65` / **`0.554`**) | `0.354` / **`0.569`** / `0.785` | `0.354` / **`0.554`** / `0.785` | `0.061` / `0.369` / `0.969` | `0.000` / **`0.000`** / `1.000` |
| `locomo_c0` (`121` / `31` / **`0.548`**) | `0.161` / **`0.484`** / `0.774` | `0.161` / **`0.452`** / `0.774` | `0.032` / `0.290` / `0.935` | `0.000` / **`0.065`** / `1.000` |
| `locomo_c7` (`152` / `39` / **`0.410`**) | `0.256` / **`0.410`** / `0.641` | `0.256` / **`0.410`** / `0.641` | `0.051` / `0.205` / `0.974` | `0.000` / **`0.000`** / `1.000` |

*(Under the proposed 95% lower-bound rule `L >= 0.95 * dense`, only `C=0.01` on `locomo_c0` and `locomo_c7` passed; `scifact` and `nfcorpus` fell back to `0`.)*

### 2. Unfiltered Ordinary Deletion Prevalence (NO Swap Search, `64` Uniformly Sampled Deletions)

| Dataset | `w=0.02, C=0.04 (h=7)` (`sat_ub` / `actual` / `mean_chg` / `max`) | `w=0.10, C=0.04 (h=1)` (`sat_ub` / `actual` / `mean_chg` / `max`) | `w=0.10, C=inf` (`actual` / `mean_chg` / `max`) |
|---|---|---|---|
| `scifact` | `100.0%` / **`31.2%`** (`20/64`) / `0.72` / `9` | `86.7%` / **`46.9%`** (`30/64`) / `1.39` / `15` | `7.8%` (`5/64`) / `9.91` / `231` |
| `nfcorpus` | `100.0%` / **`48.4%`** (`31/64`) / `1.03` / `7` | `79.1%` / **`43.8%`** (`28/64`) / `1.66` / `28` | `29.7%` (`19/64`) / `4.11` / `203` |
| `locomo_c0` | `100.0%` / **`50.0%`** (`32/64`) / `1.62` / `15` | `62.0%` / **`42.2%`** (`27/64`) / `1.84` / `16` | `32.8%` (`21/64`) / `11.00` / `113` |
| `locomo_c7` | `100.0%` / **`43.8%`** (`28/64`) / `1.36` / `9` | `57.9%` / **`32.8%`** (`21/64`) / `1.22` / `17` | `23.4%` (`15/64`) / `9.12` / `147` |

*(Counterintuitive finding on these **short histories**, `T=121-258`: ordinary deletion changes are **more frequent** under capped policies [`31.2%-50.0%`] than uncapped [`7.8%-32.8%`], while cascades stay much shorter [`mean_chg = 0.72-1.84`, `max = 7-28` vs `113-231`]. At **`T=10,000`** [Section 4 below], capped sensitivity drops to **`1.41%-5.26%`** of reads as most documents saturate. The causal explanation for the higher short-history frequency remains a hypothesis requiring controlled verification.)*

### 3. Quality-Preserving Capped Identical-State Swaps (`10` Isolated `LoCoMo` Conversations + `SciFact`/`NFCorpus`)

| Policy (`k=4`) | Eligible / Clean-Matched | Witnesses | Isolated `LoCoMo` Wit | Isolated `LoCoMo` Unseen Flip | Frozen Probes Changed | Gold `gain` / `loss` |
|---|---:|---:|---:|---:|---:|---:|
| `w=0.02, C=0.04 (h=7)` | `29,043 / 28,306` | `46` | **`8 / 10`** | **`2 / 10`** | `5 / 307` | `0 / 0` |
| `w=0.10, C=0.04 (h=1)` | `29,043 / 28,580` | `20` | **`10 / 10`** | **`4 / 10`** | `10 / 311` | `0 / 0` |
| `w=0.10, C=inf` | `29,043 / 28,335` | `426` | `10 / 10` | `8 / 10` | `106 / 436` | `0 / 0` |

- **Strongest high-quality real examples:**
  - `locomo_conv8` (`w=0.10, C=0.04, h=1`): **`dense = 17/31 (54.8%)`**, **both exact deleted sides retain `17/31 (54.8%)`**, `raw_gap = 2 -> 50`, `clipped_bonus_l1 = 0.280`, **`6 / 31` (`19.4%`)** genuinely unseen probes changed!
  - `locomo_conv2` (`w=0.02, C=0.04, h=7`): `dense = 14/31`, **both deleted sides `13/31`**, `raw_gap = 2 -> 38`, `clipped_bonus_l1 = 0.203`, **`4 / 31` (`12.9%`)** unseen probes changed!
- **Negative result (preserved):** Binary gold `Hit@4` flips were **`0`** across all three policies on these 12 immediate-gap-selected single witnesses. Also, several `h=1` witnesses (`conv0, 2, 4, 5, 6`) had `raw_gap = 2-4` with **`clipped_bonus_l1 = 0.000`** (identical saturated score vectors).

### 4. `CapIndex` vs `RawRows` (`T=10,000, k=4`, Diverse Uniform Stream, `0` Mismatches)

| Dataset (`w`, `h`) | `M` (`M/T`) | Visits (Bound) | Sensitive Omits (`% of T`) | Lookup us (`Cap` / `Raw`) | Peak KiB (`Cap` / `Raw`) | Build ms (`Cap` / `Raw`) |
|---|---:|---:|---:|---:|---:|---:|
| `scifact` (`0.10`, `h=1`) | `638` (`0.06`) | `248` (`5,183`) | **`141` (`1.41%`)** | **`0.226`** / `1.998` (**`8.84x`**) | **`487`** / `1,098` (**`2.25x`**) | `480.4` / **`70.8`** |
| `scifact` (`0.02`, `h=7`) | `5,270` (`0.53`) | `722` (`145,124`) | **`407` (`4.07%`)** | **`0.225`** / `2.233` (**`9.92x`**) | `1,115` / `1,099` | `477.3` / **`70.7`** |
| `nfcorpus` (`0.10`, `h=1`) | `575` (`0.06`) | `286` (`3,633`) | **`166` (`1.66%`)** | **`0.695`** / `2.232` (**`3.21x`**) | **`337`** / `1,063` (**`3.15x`**) | `417.7` / **`75.6`** |
| `nfcorpus` (`0.02`, `h=7`) | `4,745` (`0.47`) | `939` (`101,724`) | **`526` (`5.26%`)** | **`0.273`** / `2.397` (**`8.78x`**) | **`986`** / `1,103` (**`1.12x`**) | `464.7` / **`96.2`** |

*(Reference `CapIndex.append` re-sorts the Python dict on every call, so its build overhead requires roughly **`173,000-231,000` lookups** to break even against `RawRows` at `T=10,000`. Do not claim overall speed superiority from the dict-sorting prototype; see Phase 11's fair precomputed-row benchmark below.)*

---

## Priority 19 (Phase 11): Fair Precomputed `CapIndex` Benchmark & Three-Family Kaggle LLM Evaluation

### 1. Fair `CapIndex` vs `RawRows` vs `Forward` (`T=10,000, k=4`, Identical Precomputed Top-$2k$ Tuple Rows, `0` Mismatches)

Eliminates the dict re-sorting overhead of the reference prototype (`src/bench_cap_index_fair.py` -> `results/phase11_cap_index_fair.json`). All three algorithms pass `10,000/10,000` exact first-change agreement per row (`40,000` total omissions checked).

| Dataset (`w`, `h`) | `M` (`M/T`) | Visits (Bound) | Sensitive Omits | Build ms (`Cap` / `Raw` / `Fwd`) | Lookup us (`Cap` / `Raw`) | Peak KiB (`Cap` / `Raw` / `Fwd`) | Break-Even vs `RawRows` |
|---|---:|---:|---:|---|---|---|---:|
| `scifact` (`0.10`, `h=1`) | `638` (`0.06`) | `248` (`5,183`) | `141` (`1.41%`) | `17.1` / `12.2` / `27.1` | **`0.130`** / `1.177` (**`9.05x`**) | **`482`** / `1,096` / `5,096` | **`4,709` lookups** |
| `scifact` (`0.02`, `h=7`) | `5,270` (`0.53`) | `722` (`145,124`) | `407` (`4.07%`) | `20.1` / `12.5` / `27.2` | **`0.139`** / `1.236` (**`8.89x`**) | `1,149` / `1,122` / `5,034` | **`6,937` lookups** |
| `nfcorpus` (`0.10`, `h=1`) | `575` (`0.06`) | `286` (`3,633`) | `166` (`1.66%`) | `18.4` / `12.3` / `27.0` | **`0.138`** / `1.147` (**`8.31x`**) | **`368`** / `1,085` / `5,077` | **`6,036` lookups** |
| `nfcorpus` (`0.02`, `h=7`) | `4,745` (`0.47`) | `939` (`101,724`) | `526` (`5.26%`) | `20.2` / `12.2` / `27.3` | **`0.142`** / `1.251` (**`8.81x`**) | **`1,015`** / `1,132` / `4,969` | **`7,178` lookups** |

*(Removing dict re-sorting cuts break-even vs `RawRows` by `~32x-36x`, from `173k-231k` down to **`4,709-7,178` lookups**; `CapIndexPrecomputed` beats `Forward` immediately on **build time** [`17.1-20.2 ms` vs `27.0-27.3 ms`] and **peak RAM** [up to **`13.8x` smaller** at `h=1`]. `Forward` lookup timing was not measured in this benchmark, so no lookup speedup claim is made against `Forward`.)*

### 2. Three-Family Kaggle LLM Evaluation (`ashmitchatterjee/readundo-phase-11-multi-family-llm-eval` -> `results/phase11_llm_out/phase11_llm_out/phase11_llm_summary.json`)

Evaluated three ungated model families on Kaggle dual-T4 (`fp16`, greedy `do_sample=False`, explicit EOS stop tokens `<|im_end|>`, `<|end|>`, `<|eot_id|>`, counterbalanced `A/B` display order) across four strictly labeled cohorts (`72` paired queries = `144` generations/model; `Phi-3.5-mini` has **3.8B** parameters):

| Model Family | `capped_quality_preserving` (`n=15`) (`diffs` / `abs` / `f1 A->B`) | `phase9_gold_13` (`n=13`) (`diffs` / `abs` / `f1 A->B`) | `unfiltered_random_capped` (`n=32`, `2` ctx diffs) (`diffs` / `abs`) | `identical_control` (`n=12`) (`diffs` / `abs`) |
|---|---|---|---|---|
| `Qwen/Qwen2.5-7B-Instruct` | **`7/15` (`46.7%`)** / `2` / `0.142 -> 0.107` | `2/13` / **`2`** / `0.000 -> 0.063` | `0/32` / `0` | **`0/12` / `0`** |
| `mistralai/Mistral-7B-Instruct-v0.3` | **`8/15` (`53.3%`)** / `1` / `0.158 -> 0.160` | **`10/13` (`76.9%`)** / `1` / `0.060 -> 0.114` | `2/32` / **`1`** | **`0/12` / `0`** |
| `microsoft/Phi-3.5-mini-instruct` | **`11/15` (`73.3%`)** / `1` / `0.150 -> 0.149` | **`9/13` (`69.2%`)** / `1` / `0.062 -> 0.052` | `2/32` / `0` | **`0/12` / `0`** |

- **Control check:** `identical_context_control` returned **`0 / 12` diffs and `0 / 12` abstention flips across all `3/3` model families**.
- **Cohort overlap disclosure (`1` exact duplicate):** `('locomo_conv8', 'What kind of writing does Sam do to relax and cope with his health issues?')` (`q28`) appears in **both** `capped_quality_preserving` (`c1`) and `unfiltered_random_capped` (`c3`), producing the exact same `Mistral-7B` abstention flip in reverse display order. Zero overlaps exist between `c1 ∩ c2` or `c2 ∩ c3`. Do not treat `c1` and `c3` occurrences of `conv8 q28` as independent evidence.
- **Manual correctness & evidence-support evaluation of changed outputs:** Answer diffs establish *behavioral divergence*, not automatically incorrect answers. Direct inspection of all abstention flips and `>=2/3`-family diffs yields:
  - **Evidence-backed correctness/support flips (`3` distinct cases):**
    1. `c2 q649` (`"What fantasy movies does Tim like?"`, gold `"Lord of the Rings, Harry Potter, and Star Wars."`, `hit 0 -> 1`): `qwen2.5-7b` and `mistral-7b-v0.3` flipped from abstaining to **partially correct & supported** (`"Tim likes Star Wars"`).
    2. `c2 q306` (`"carcinogens"`, `hit 1 -> 0`): `qwen2.5-7b` and `phi-3.5-mini` flipped from **supported evidence extraction** (`IQ`/`PhIP`/flavonoids) to abstaining.
    3. `c1 conv3 q135` (`"What did Joanna plan to do with the recipe..."`, gold `"make it for her family"`, `hit 0 -> 0`): `qwen2.5-7b` flipped from **substantively correct** (`"surprise her family with something delicious..."`) to abstaining.
  - **Abstention vs unsupported/partial guess or qualifier flips (`3` distinct cases):**
    1. `c1 conv1 q17` (`gold` includes job loss, missing from both contexts): `qwen2.5-7b` flipped from partial passion-only guess to abstaining (better calibrated).
    2. `c1/c3 conv8 q28` (`gold = "journalling, creative writing"`, missing from both): `mistral-7b-v0.3` flipped between abstaining and an **incorrect guess** (`"affirmations or motivational messages"`).
    3. `c1 conv8 q92` (`gold` absent from both): `phi-3.5-mini` gave the same symbolic answer on both sides, adding an `"Insufficient evidence"` caveat on A only.
  - **Paraphrase / wording-only diffs:** `c1 conv2 q27` (missing date on both), `c1 conv2 q100` (`"heartwarming"` on both), `c1 conv9 q51` (`"Dave"` on both), and `c2 nfcorpus q92, q113, q304, q318` + `locomo q654` (both sides abstained with altered wording).
