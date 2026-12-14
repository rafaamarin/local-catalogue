# Persistent catalog sessions and evidence retrieval

**Keep the ranked evidence and warn when confidence is low.** On v1 heldout the branch ranked a correct page in the top five for 40/40 questions. The dev-selected gate still rejected 3 of those questions. We used the agreed fallback. It preserves all nonempty rankings and gives up automatic rejection of unanswerable questions on this battery.

## Release verification

The branch now migrates SQLite history with a verified backup, rejects stale concurrent writes, and saves the passages that were actually supplied to the writer. After a reindex, old evidence remains inspectable with its historical location. Query vectors are keyed by the embedder and query digest in a bounded shared cache. Catalog text, neighbors and images come from one pinned DuckDB generation.

| Set | Split | Hit@1 / 3 / 5 (%) before → after | MRR@5 before → after | Recall@5 (%) before → after |
| --- | --- | ---: | ---: | ---: |
| v1 | dev | 95.00 / 100.00 / 100.00 → 95.00 / 100.00 / 100.00 | 0.9750 → 0.9750 | 100.00 → 100.00 |
| v1 | heldout | 95.00 / 100.00 / 100.00 → 95.00 / 100.00 / 100.00 | 0.9708 → 0.9708 | 98.75 → 98.75 |
| hard v1 | dev | 80.65 / 93.55 / 96.77 → 80.65 / 93.55 / 96.77 | 0.8790 → 0.8790 | 96.77 → 96.77 |
| hard v1 | heldout | 87.10 / 93.55 / 93.55 → 87.10 / 93.55 / 93.55 | 0.9032 → 0.9032 | 93.55 → 93.55 |

Ranking and decision metrics were frozen at `c40b3fa`. The terminal and writer-only refinements were verified at `05b9dda`. The cold `ask` process took **8.163 → 7.410 s**. Warm retrieval median / p95 was **73.540 / 113.560 → 70.459 / 113.656 ms** on the same dev profile. The final suite had **272 tests, 271 passes and one MLX notebook error**, also present on the baseline. [Evaluation and exact runtime commands](../eval/RESULTS.md#durability-release-verification).

Linux CPU reproduction with the project environment on PATH and the public PDFs in `data/raw/`.

```bash
export RAG_EMBED_MODEL=google/embeddinggemma-2 HF_HUB_OFFLINE=1 PYTHONHASHSEED=42 OMP_NUM_THREADS=8
python -m src.rag index --data data/raw
python -m src.rag eval --set eval/nasa_v1.jsonl --split dev --k 5
python -m src.rag eval --set eval/nasa_hard_v1.jsonl --split dev --k 5
python -m src.rag eval --set eval/nasa_v1.jsonl --split heldout --k 5
python -m src.rag eval --set eval/nasa_hard_v1.jsonl --split heldout --k 5
time python -m src.rag ask -k 3 "In massive ellipticals, how can overheating the halo choke off the flow that sustains a central jet?"
PYTHONPATH=. python scripts/profile_retrieval.py
PYTHONPATH=. python scripts/profile_retrieval.py --startup
python -m src.rag eval --followups resolved --split dev --k 5 --label final-followups-dev
.venv/bin/python -m unittest discover -s tests
.venv/bin/python -c "import sys,src.rag.investigate,src.rag.reader; assert not {'torch','sentence_transformers'} & sys.modules.keys()"
```

The full persistence tests exercise process restart, process death on both sides of a SQLite commit, concurrent writers, malformed and truncated files, staged index publication, cache corruption and citation continuity across a real reindex. A fresh `start` indexed the example corpus and found the sample figure. The next launch reused the same snapshot.

The offline OpenAI-compatible transport fixture exercised `draft` and resumed `chat` through `RAG_LLM_URL`. It observed 7 model-discovery GETs and 7 completion POSTs. The battery draft displayed as uncited with the HST fact sheet first. Resumed wheel and bus questions selected HST page 2, and the orbit follow-up selected page 1. The numeric `ask` quoted both source quantities.

Comparison packing now reserves space for both sides and rejects contents entries. The Hurricane Michael and Puerto Rico replay selected the storm image on page 134 and missed the blackout passage on page 136. This comparison was used for reporting only. Live Qwen generation, the CPU profile comparison and Mac inference await their writer environments. Streaming was deferred and the caption-heading experiment was discarded. [Plan and item status](FIX_PLAN.md).

## Historical main versus branch

Main is detached `1353d9c` and always answers. The comparison branch is `3a099f3`. Ranking-only scores measure the raw hits. End-to-end retrieval counts an abstained answerable as a miss. Hit requires any gold page in the correct PDF, recall is the average fraction of gold pages found, and MRR stops at five. P / R / F1 refer to abstention. A dash means an undefined denominator. These scores precede writer support checks and generation.

| System | Set | Split | Ranking hit@1 / 3 / 5 (%) | Ranking MRR | End-to-end hit@1 / 3 / 5 (%) | End-to-end MRR | Recall@5 (%) | Abstention P / R / F1 | False abstains |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| main | v1 | dev | 82.50 / 87.50 / 87.50 | 0.8500 | 82.50 / 87.50 / 87.50 | 0.8500 | 87.50 | — / — / — | 0/40 (0.00%) |
| branch | v1 | dev | 95.00 / 100.00 / 100.00 | 0.9750 | 95.00 / 100.00 / 100.00 | 0.9750 | 100.00 | — / — / — | 0/40 (0.00%) |
| main | v1 | heldout | 80.00 / 95.00 / 97.50 | 0.8758 | 80.00 / 95.00 / 97.50 | 0.8758 | 97.50 | — / — / — | 0/40 (0.00%) |
| branch | v1 | heldout | 95.00 / 100.00 / 100.00 | 0.9708 | 95.00 / 100.00 / 100.00 | 0.9708 | 98.75 | — / — / — | 0/40 (0.00%) |
| main | hard | dev | 74.19 / 93.55 / 96.77 | 0.8468 | 74.19 / 93.55 / 96.77 | 0.8468 | 95.70 | — / 0.0000 / 0.0000 | 0/31 (0.00%) |
| branch | hard | dev | 80.65 / 93.55 / 96.77 | 0.8790 | 80.65 / 93.55 / 96.77 | 0.8790 | 96.77 | — / 0.0000 / 0.0000 | 0/31 (0.00%) |
| main | hard | heldout | 80.65 / 90.32 / 90.32 | 0.8548 | 80.65 / 90.32 / 90.32 | 0.8548 | 87.63 | — / 0.0000 / 0.0000 | 0/31 (0.00%) |
| branch | hard | heldout | 87.10 / 93.55 / 93.55 | 0.9032 | 87.10 / 93.55 / 93.55 | 0.9032 | 93.55 | — / 0.0000 / 0.0000 | 0/31 (0.00%) |

**Heldout was retrieved once per system and set.** The ranking columns are measured. [Final branch decisions](../eval/results/warning-policy.json) were measured on dev and derived from those same saved rankings for heldout. Every list was nonempty. Hard had 7 dev and 6 heldout negatives. Neither main nor the warning policy refused any of them. Both systems found 6/8 hard heldout visual pages through captions or nearby text. Neither embeds pixels. Strict multi-hop all-pages@5 rose from 71.43% to 100% on hard heldout. See [per-type scores](../eval/RESULTS.md#hard-by-type).

### Why the veto was removed

The prior rule took absent words such as “does” and “expanding” as evidence of a missing attribute. It discarded the whole ranking. The old evaluator then recorded a miss with no way to inspect the rejected ranks. With that veto disabled the earlier code produced identical ordered chunk IDs on all 78 dev queries. The four previously rejected v1 dev questions already had gold ranks 1, 1, 2 and 1. The evaluator now records the ranking and decision independently.

The [dev sweep](../eval/RESULTS.md#dev-calibration) tested missing-term counts with a cosine safeguard. It minimized false abstentions over the union of both dev splits before maximizing abstention recall. A gap of 3 and cosine ceiling of 0.80 rejected 5/7 negatives and 0/71 answerables. We froze this gate at `84f8088` before the single heldout comparison. Its measured end-to-end results follow.

| Set | Split | End-to-end hit@1 / 3 / 5 (%) | MRR | Recall@5 (%) | Abstention P / R / F1 | False abstains |
|---|---|---:|---:|---:|---:|---:|
| v1 | dev | 95.00 / 100.00 / 100.00 | 0.9750 | 100.00 | — / — / — | 0/40 (0.00%) |
| v1 | heldout | 87.50 / 92.50 / 92.50 | 0.8958 | 91.25 | 0.0000 / — / 0.0000 | 3/40 (7.50%) |
| hard | dev | 80.65 / 93.55 / 96.77 | 0.8790 | 96.77 | 1.0000 / 0.7143 / 0.8333 | 0/31 (0.00%) |
| hard | heldout | 87.10 / 93.55 / 93.55 | 0.9032 | 93.55 | 1.0000 / 0.3333 / 0.5000 | 0/31 (0.00%) |

The gate failed the v1 heldout requirement of at least 97.5% hit@5 and no false refusals. We applied the preselected fallback globally without searching heldout for a better cutoff. The terminal flags uncertainty in ask, draft and chat. A writer still needs supporting passages and citations.

## CPU latency

Median / p95 ms per query on the dev union, with warm models and fresh query caches. [Profiling commands and separate CLI timings](../eval/RESULTS.md#latency) include both branch versions.

| Stage | Main | Previous branch | Frozen gate | Warning policy |
|---|---:|---:|---:|---:|
| Embed query | 81.937 / 186.643 | 69.304 / 113.493 | 70.843 / 187.889 | 66.628 / 100.957 |
| Vector cache I/O | 2.010 / 3.337 | 2.191 / 3.496 | 2.092 / 3.427 | 2.278 / 4.081 |
| Open reader or cursor | 15.643 / 21.926 | 13.728 / 16.082 | 0.040 / 0.048 | 0.039 / 0.054 |
| Dense scan | 6.257 / 7.897 | 7.905 / 10.886 | 5.968 / 7.385 | 6.061 / 7.965 |
| BM25 search | — | 0.512 / 0.728 | 0.517 / 0.825 | 0.562 / 0.955 |
| Fetch BM25 rows | — | — | 3.410 / 4.028 | 3.509 / 4.354 |
| Rank fusion | — | 0.316 / 0.943 | 0.185 / 0.219 | 0.187 / 0.217 |
| Abstention check | — | 0.188 / 0.330 | 0.203 / 0.334 | 0.203 / 0.329 |
| Other | 3.641 / 7.353 | 9.443 / 11.427 | 0.659 / 0.796 | 0.675 / 0.841 |
| Total | 110.179 / 211.314 | 105.088 / 155.302 | 84.988 / 203.036 | 81.779 / 116.982 |

The branch pays for BM25 and a second SQL fetch. Reusing the read-only DuckDB handle reduced the previous branch’s median open time from 13.728 to 0.039 ms. Replacement invalidates both the connection and lexical index. Embedding accounts for most elapsed time and varies widely across runs. The earlier v1 p95 spike did not reproduce in profiling. No constant speedup is assumed.

## Reproduce

Linux CPU with 8 logical CPUs and 15 GiB RAM. Python 3.12.16, torch 2.15.0, transformers 5.25.0, DuckDB 2.0.0 and PyMuPDF 1.28.2. Both indexes use the same three PDFs and cached CPU embedder. The detached main index has 459 chunks and the branch index has 646. We verified identical PDFs across both indexes and checked the branch input fingerprints. See [fresh setup and environment checks](../eval/RESULTS.md#reproduction).

```bash
source .venv/bin/activate
export RAG_EMBED_MODEL=google/embeddinggemma-2 HF_HUB_OFFLINE=1 PYTHONHASHSEED=42 OMP_NUM_THREADS=8
python -m scripts.eval_main /tmp/forja-main-1353d9c --split dev
python -m src.rag eval --set eval/nasa_v1.jsonl --split dev --k 5
python -m src.rag eval --set eval/nasa_hard_v1.jsonl --split dev --k 5
# Only after freezing retrieval and the decision rule
python -m scripts.eval_main /tmp/forja-main-1353d9c --split heldout
python -m src.rag eval --set eval/nasa_v1.jsonl --split heldout --k 5
python -m src.rag eval --set eval/nasa_hard_v1.jsonl --split heldout --k 5
```

After the fallback we repeated only the branch dev commands and verified the resulting decisions and ranks. The [earlier follow-up run](../eval/results/branch-followups.json) recorded 100% hit@3 per split with `python -m src.rag eval --followups resolved --split all --label branch-followups`. Its citation proxy and the process-restart test exercise different parts of the session flow.

## Writer smoke

In the [earlier smoke environment](SMOKE.md#offline-linux-cpu), `PYTHONUNBUFFERED=1 HF_HUB_DISABLE_PROGRESS_BARS=1 .venv/bin/python scripts/smoke_writer.py` ran the cached Qwen2.5-1.5B-Instruct server on loopback, exercised the real CLI and stopped it. These are original wall times in seconds. Search includes cold setup. Process time includes startup and exit.

| Prompt | Search + read | Generation | Writer round trip | Process |
| --- | ---: | ---: | ---: | ---: |
| Hubble draft | 7.472 | 4.578 | 4.637 | 13.218 |
| Comparison with extra retrieval | 5.855 | 14.504 | 14.559 | 21.886 |
| First chat | 6.065 | 9.725 | 9.808 | 17.149 |
| Resumed chat | 6.024 | 4.839 | 4.872 | 11.843 |

**Original citation failures were 4/4.** [Greedy offline replay](SMOKE.md#citation-investigation) reproduced the original token counts and showed no citation tags in any raw reply. The model gave the wrong battery count and truncated the comparison. The guard also missed two verbatim sentences split over PDF lines. Normalizing whitespace recovered them. The changed history prompted a trailing citation on the follow-up, exposing a second parsing issue. After binding a final inline tag to its sentence, both chat turns passed replay. Both drafts still fell back. This checks citation handling only.

Run `bash scripts/mac_smoke.sh` on Apple Silicon for an isolated rebuild, the same flow and a page-image request. [Shell checks passed](SMOKE.md#apple-silicon-one-shot). Mac inference, memory use and actual image interpretation remain unverified.

## Earlier test environment and remaining risks

- `python -m unittest tests.test_investigate tests.test_reader tests.test_rag_{agent,chat,chunks,cite,draft,eval,images,index,options,ranking,session,view}` passed all 204 catalog tests.
- `python -m unittest discover -s tests` ran 222 tests with the same 5 [notebook errors](DIAGNOSIS.md). Four require `sqlite_vec` and one requires `textual`. A worker separately logged a missing `mlx` import. `git diff --quiet main HEAD -- src/notebook` confirmed the notebook code is unchanged.
- `python -c "import sys,src.rag.investigate,src.rag.reader;print({'torch','sentence_transformers'} & sys.modules.keys())"` printed `set()`.
- Hard dev and heldout can share PDF pages. The current policy offers no automatic negative detection on a populated index. Validate any future semantic evidence check against new independent examples before enabling refusals. Evaluate grounded answers and visual understanding on the Mac separately.

## Final verification (`0ff1138`)

- `e15287a` keeps the shown reply in session history for every reply kind, so `/thread`, `/last` and `/history` agree after a restart. `0ff1138` binds counted nouns such as "four reaction wheels" to the same number in the source, while invented figures stay rejected. Details and terminal evidence are in [DEMO.md](DEMO.md).
- `python -m unittest discover -s tests` ran 277 tests with one error, `test_bulk_ingest_calls_the_shipped_clear`, which needs `mlx`. `textual` and `sqlite-vec` were installed in the review box's venv, so the other four notebook errors no longer appear there.
- Retrieval did not change. Env `RAG_EMBED_MODEL=google/embeddinggemma-2 HF_HUB_OFFLINE=1 PYTHONHASHSEED=42 OMP_NUM_THREADS=8`, command `python -m src.rag eval --set <set> --split <split> --k 5`:

| Set | Split | Hit@1 | Hit@3 | Hit@5 | MRR |
|---|---|---:|---:|---:|---:|
| v1 | dev | 95.00% | 100% | 100% | 0.9750 |
| v1 | heldout | 95.00% | 100% | 100% | 0.9708 |
| hard | dev | 80.65% | 93.55% | 96.77% | 0.8790 |
| hard | heldout | 87.10% | 93.55% | 93.55% | 0.9032 |

- Still open, as listed in DEMO.md: follow-ups in some sessions retrieve unrelated pages, the comparison misses the Puerto Rico blackout page, and a never-asked question costs about 8 s on a cold process.
