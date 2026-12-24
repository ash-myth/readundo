# Undoing a Search in Agent Memory
## Finding the first retrieval that would have changed

Exploratory research note | 24 December 2026

**Question.** Can we undo one past read of an adaptive memory without repeating every subsequent search? We want the same current ranking state we would have if the read had never happened. This is an internal state guarantee under fixed future requests. We cannot undo what somebody already saw.

**Why restoring the accessed documents can be insufficient.** Imagine a retriever that returns one note and refreshes its timestamp. A private read promotes A. An ordinary query later returns A, whereas without the private read it would have returned B. Give A exactly its clean timestamp. B is still too old. The read left an effect on a document it never returned. A mechanism that only tracks which notes received a direct update misses the displaced winner.

**Original contribution to investigate.** Build a small index during retrieval that records, for every possible single removed search, the first later search whose returned set would differ. If there is no such search, repair the remaining timestamps directly. Otherwise, reuse the prefix up to that point, then replay until the state matches the original run again or the history ends. No model training is involved.

## Pilot

The first test used 32 synthetic employee benefit notes, four topics, 32 random starts, a fixed final question and a time-weighted LangChain retriever. Eight subsequent requests left other timestamps different in 11 of 128 paired cases but produced zero final result changes under the direct-document oracle. This weak result belongs in the record. There is no evidence here of successful private topic inference.

The second test uses the first paragraphs of 192 pandas DataFrame method docstrings as requests. The documents contain the method names and up to 1,200 characters of the rest of each docstring. They are represented with character TF-IDF. In each of 32 seeded, simulated streams, 65 distinct hourly requests are followed by a held-out query. Each of the first 64 reads is omitted separately. These are 2,048 dependent comparisons with 32 independent randomizations, all on the same collection. The query and document construction is a proxy task. These are neither observed user histories nor a benchmark of semantic search quality.

For the hourly condition we invoked LangChain Classic 1.1.0's TimeWeightedVectorStoreRetriever with k=4, decay rate 0.01 and its default candidate depth. The in-memory store uses an identity relevance mapping for nonnegative cosine scores. We cached static similarity candidates per query. We checked the simulator against every original ordered result, and additionally against one complete omitted-read trajectory per seed, including its final timestamps. The 2,048 comparisons use a deterministic replay of the recorded candidate scores. The sensitivity runs reuse these scores with different clocks. The simulated omission is our intervention, not an API claim about LangChain.

| Hourly condition | Different final timestamp vector | Different next top-4 set | Different first result |
|---|---:|---:|---:|
| Leave all read effects in place | 991 | 239 | 110 |
| Undo the removed read's still-visible timestamp writes | 733 | 227 | 105 |
| Set all four touched notes to their exact clean timestamps | 590 | 162 | 64 |
| Indexed repair | 0 | 0 | 0 |

All counts are out of 2,048 against full replay. The third row is an intentionally privileged diagnostic. It already knows the clean answers for the four touched notes. It is not a deployable baseline. A different result can be better, worse or equally useful. No privacy breach, model response, or incorrect downstream action is established by these numbers.

## Method and proof sketch

Assume a fixed corpus, fixed future requests and times, fixed candidates per request, a deterministic tie order and exactly k returned documents. The only mutation is overwriting each returned document's last access time with the event time. Each score is a fixed relevance term plus a bonus monotone in last access time. The order inside the selected set does not affect the update. We use strictly increasing times. A single removal starts from a common original trace. The pilot uses at least 2k candidates per read. With fewer candidates, take all available, and if all are selected there is no possible set change at that event.

1. Until the first changed set, every later read refreshes exactly the same documents in both runs. Thus only documents whose most recent access is still the removed event can differ, and they can only score lower. This remains true even if two winners have swapped order.
2. A set change requires a current winner to fall out. Therefore only the previous access events of the k current winners can cause their first change here. Equivalently, one removed event can first affect the set only at the next original selection of one of its k documents. Each document's first later selection either causes a change or synchronizes its timestamp.
3. At most k documents can cool. Among the original top 2k at least k keep their scores, so a document below rank 2k cannot enter the new top k. Use the tie order in each comparison. Checking just the original runner-up is insufficient because that document may cool too. An initial prototype failed on seed 0, removal 1, for this reason.
4. Group the shortlist by previous access event. For each candidate deletion d, substitute the timestamps from immediately before d for the group last accessed at d. Compare its weakest adjusted winner with the best challenger. The challenger is the better of the strongest adjusted loser from that group and the strongest original loser from a different group. For the latter, keep the leading loser and the first loser with a different owner. Record only the first failing comparison for each d. Induction using step 1 establishes the first changed set for every single removal.
5. At the first change, copy the original pre-event state, undo any remaining direct timestamps from d, then replay the retained events. Stop as soon as the full timestamp vector matches the original at the same point. Determinism makes the rest identical. If there is no change, apply the same direct correction at the end.

Given ranked top-2k entries, prior timestamps and constant-time lookups, grouping takes expected O(k) extra work per event, or O(Tk) for T reads. The lookup of a precomputed first change is O(1). This does not bound the subsequent replay, which may still span the whole suffix. There is no black-box shortcut for arbitrary agent trajectories here. The prototype stores full snapshots, reranks candidates for instrumentation, and compares full vectors. Production costs must include retrieval, logging, snapshots, replay access and disposal of traces. A first-change index can be built in one forward pass with the last two accesses per document and a first-change slot per event. That lean index alone does not supply the historical state needed for repair.

Changes to candidate generation, content, similarity, rank-dependent updates or future questions can invalidate this argument. A sequence of deletions needs an updated index. The single-read theorem cannot simply be reused unchanged for bulk removal. Treat access logs and checkpoints as sensitive. An operational design must also remove or rebuild traces containing the revoked event.

## Sensitivity and costs

The indexed repair matched full replay for all 10,240 combinations of deletion and timing. The intervals reuse the same streams, and initial ages remain 1 to 72 hours. Every row represents 2,048 paired removals. A ranking step recomputes one request's top four from cached candidates. Full suffix replay always costs 66,560 steps per row. The stronger baseline begins immediately after the removed event and stops once its state matches the original trajectory. The indexed method also uses that stopping rule.

| Spacing | Changed sets after fixing touched notes perfectly | No later set change during retained history | Early stop baseline, steps | Indexed with early stop, steps |
|---|---:|---:|---:|---:|
| 1 min | 7 | 1,384 | 40,646 | 19,318 |
| 10 min | 26 | 1,083 | 43,980 | 26,320 |
| 1 hour | 162 | 988 | 41,972 | 31,584 |
| 6 hours | 292 | 1,173 | 33,764 | 25,307 |
| 24 hours | 463 | 1,210 | 38,913 | 27,142 |

At hourly spacing, starting at the first changed set costs 37,250 steps before adding early stop. With early stop it saves 24.75% relative to the stronger baseline and 52.55% relative to full replay. These are reranking counts only. There is no wall-time speedup claim. The queries, time intervals and workload were explored during development. No confidence interval or general prevalence claim is warranted.

**Main reason to be skeptical.** With hourly requests, only 132 of 2,048 clean probes retrieved the intended method in the top four. These repeated probes cover just 32 query draws. Only 7 of the 162 set changes after perfect local repair changed whether that method was retrieved. The ranking mechanism is real but may matter most when recency overwhelms relevance. We should test that directly. The research bet is the exact repair method, not the size of a privacy problem.

## What to run next

1. Use two independently sourced workloads with human queries and relevance labels. Include another implementation of last-access ranking. Check the update rule before pooling results. Sweep the weight on recency and include a relevance-only control. Select settings on development queries using relevance and report weaker settings separately.
2. Freeze the algorithm and use new held-out traces. Compare direct rollback, full replay, replay until convergence, an on-demand check of the next selections, and the online index. Hold caches and checkpoints constant. Count search calls and measure total time, p95 latency, storage, and ordinary read overhead at realistic deletion frequencies. Report uncertainty across independent histories. Test long sessions and targeted worst cases.
3. A single reproducible first-change or final-state mismatch inside the assumptions invalidates exactness until resolved. If the index loses to an on-demand check after accounting for setup and storage, publish the simpler method only if it yields a practical gain. If the effect vanishes at useful retrieval quality and neither repair saves real time, stop this direction. A model demonstration comes after this gate. Keep earlier ForgetBench counts separate.

## Prior art and scope

- [Is Agent Memory a Database?](https://arxiv.org/pdf/2605.26252), p. 6, explicitly anticipates retrieval-induced leakage and the need to erase salience effects. Credit the problem to this paper.
- [Forgetting Without Restarting](https://arxiv.org/pdf/2609.04875) formalizes clean replay for stateful agents. It treats the general transition as a black box. Here the last-access update has known structure. The candidate contribution is a test for the first changed winner set across every single omission.
- [Forget Me Now](https://staff.fnwi.uva.nl/m.derijke/wp-content/papercite-data/pdf/schelter-2023-forget.pdf) updates affected top-k neighborhoods in recommendation. This is close algorithmic precedent. The question here is how a sequence of reads changes its own later rankings.
- [Losing Track of Sources](https://arxiv.org/pdf/2612.28144) examines missing and surviving claims after revocation. The corpus in this experiment never changes.
- [LangChain API](https://reference.langchain.com/python/langchain-classic/retrievers/time_weighted_retriever/TimeWeightedVectorStoreRetriever) describes time-weighted retrieval. The pilot uses the installed implementation.

This is an exploratory candidate. A search cannot establish priority. Review self-adjusting computation, incremental ranking, cache traces and exact unlearning before submitting.

## Reproduction

Extract into a fresh directory and use Python 3.12 in a virtual environment. The scripts use local package data. No model download, account, GPU or key is required.

```powershell
python -m pip install -r requirements.txt
python pilot.py
python replay.py
python stress.py
```

The scripts regenerate the CSVs in the working directory. The included text files are console captures. The stress test compares the predicted first change to brute force on 34,500 additional randomized omissions, including ties, varying candidate sets and five k values. It tests the index, not deployment performance. In replay_results.csv, first_change=-1 means no changed set before the held-out probe. The suffix, baseline_stop, replayed and early_stop columns count steps for full replay, baseline with early stopping, indexed replay without early stopping and indexed replay with early stopping respectively. The state, set and first columns flag disagreement with the omitted-read reference. The hit columns indicate whether the intended method was in the top four.
