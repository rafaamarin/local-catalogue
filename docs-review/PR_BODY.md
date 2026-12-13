# Persistent catalog sessions and evidence retrieval

**The hard set improved. The earlier v1 acceptance targets regressed.** On independent heldout, the branch found the right page first for 87.10% of answerable questions and declined 3 of 6 unanswerable requests without a false rejection. On original v1 it wrongly declined 4 of 40 answerable questions in each split. Review the abstention policy before treating a negative response as proof of absence.

## What changed

- Publish a validated DuckDB snapshot containing input fingerprints, vectors, metadata and page thumbnails. Rebuilds no longer replace the live catalog halfway through indexing. Fix bounded query-cache eviction.
- Fuse CPU BM25 and dense ranks by distinct page. Preserve layout and captions. Read nearby material, search for missing comparison evidence within a fixed bound, then check figures against the cited text. The terminal shows live steps and numbered passages with platform-aware `/open`.
- Save full named conversations in SQLite. Resolve follow-ups from earlier questions and cited passages. Budget history, evidence and the writer's reply together. Disclose clipping and output length stops. Keep `rag_index/` private because the database includes plaintext history and rendered pages.
- Default the [Apple Silicon profile](GENERATOR.md) to `mlx-community/gemma-4-12B-it-4bit` via `mlx-vlm==0.8.4`. Keep OpenAI-compatible writer discovery and opt-in image delivery. Rebuild the index before use.

## Main versus branch

Main is detached `1353d9c`. Its retrieval always returns candidates. The same evaluator scored both systems at depth five. Page metrics average over answerables, counting rejected ones as misses. Hit requires any gold page and recall measures the fraction of required pages. Abstention precision, recall and F1 use all questions. A dash denotes an undefined denominator. Timing covers warm retrieval without generation.

| System | Set | Split | Hit@1 | Hit@3 | Hit@5 | MRR@5 | Recall@5 | Abstention P / R / F1 | False abstain | Median / p95 ms |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |
| main | v1 | dev | 82.50% | 87.50% | 87.50% | 0.8500 | 87.50% | — / — / — | 0.00% | 67.84 / 90.71 |
| branch | v1 | dev | 87.50% | 90.00% | 90.00% | 0.8875 | 90.00% | 0.0000 / — / 0.0000 | 10.00% | 119.31 / 847.12 |
| main | v1 | heldout | 80.00% | 95.00% | 97.50% | 0.8758 | 97.50% | — / — / — | 0.00% | 67.19 / 84.11 |
| branch | v1 | heldout | 85.00% | 90.00% | 90.00% | 0.8708 | 88.75% | 0.0000 / — / 0.0000 | 10.00% | 101.48 / 570.67 |
| main | hard | dev | 74.19% | 93.55% | 96.77% | 0.8468 | 95.70% | — / 0.0000 / 0.0000 | 0.00% | 70.80 / 86.84 |
| branch | hard | dev | 80.65% | 93.55% | 96.77% | 0.8790 | 96.77% | 1.0000 / 0.4286 / 0.6000 | 0.00% | 173.20 / 717.98 |
| main | hard | heldout | 80.65% | 90.32% | 90.32% | 0.8548 | 87.63% | — / 0.0000 / 0.0000 | 0.00% | 74.02 / 116.62 |
| branch | hard | heldout | 87.10% | 93.55% | 93.55% | 0.9032 | 93.55% | 1.0000 / 0.5000 / 0.6667 | 0.00% | 149.20 / 670.09 |

[Per-type results and exact commands](../eval/RESULTS.md) include the image breakdown. On hard heldout both systems retrieved 6 of 8 visual pages by rank five. First-page hits rose from 50% to 62.50%. Retrieval uses captions and nearby text only. No visual embeddings or pixel-based answer scores are involved. Strict all-pages@5 on multi-hop rose from 71.43% to 100% on that split.

Only hard dev informed the new abstention rule. The old rule rejected two answerable figures and missed all seven negatives there. The new check tolerates lower overlap and looks for evidence of the requested property in direct questions. It caught three negatives without losing an answerable on hard dev. We froze retrieval at `39584f9` and ran hard heldout once. The v1 regressions appeared in subsequent reporting. The preceding v1 branch scored 95% heldout hit@1, 100% hit@3 and 0.9708 MRR ([historical rows](../eval/RESULTS.md#follow-up-retrieval)). No post-hoc tuning followed.

## Reproduce

Linux CPU. `nproc` returned 8 and `free -h` showed 15 GiB. Python 3.12.16, torch 2.15.0, transformers 5.25.0, DuckDB 2.0.0 and PyMuPDF 1.28.2 from `.venv/bin/python -c "import sys,importlib.metadata as m;print(sys.version);print({d:m.version(d) for d in ('torch','transformers','duckdb','pymupdf')})"`. Use the verified NASA PDFs alone under `data/raw`. The [hard README](../eval/nasa_hard_v1.README.md) pins the files and split. Run the baseline once from a clean branch checkout with an unused worktree path. The branch measurements reused a fingerprint-verified snapshot. The rebuild below recreates it for a fresh checkout.

```bash
export RAG_EMBED_MODEL=google/embeddinggemma-2 HF_HUB_OFFLINE=1 PYTHONHASHSEED=42 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 HF_HUB_DISABLE_PROGRESS_BARS=1
git worktree add --detach /tmp/forja-main-1353d9c 1353d9c
mkdir -p /tmp/forja-main-1353d9c/data/raw
cp data/raw/*.pdf /tmp/forja-main-1353d9c/data/raw/
python_bin="$PWD/.venv/bin/python"
(cd /tmp/forja-main-1353d9c && git status -sb && sha256sum data/raw/*.pdf && time "$python_bin" -m src.rag index --data data/raw)
.venv/bin/python -m scripts.eval_main /tmp/forja-main-1353d9c
# For a fresh clone, build the branch index before running the branch rows.
time .venv/bin/python -m src.rag index --data data/raw
.venv/bin/python -m src.rag eval --set eval/nasa_hard_v1.jsonl --split dev --label branch-hard-dev
.venv/bin/python -m src.rag eval --set eval/nasa_hard_v1.jsonl --split heldout --label branch-hard-heldout
.venv/bin/python -m src.rag eval --set eval/nasa_v1.jsonl --split dev --label branch-v1-dev
.venv/bin/python -m src.rag eval --set eval/nasa_v1.jsonl --split heldout --label branch-v1-heldout
.venv/bin/python -m src.rag eval --followups resolved --split all --label branch-followups
```

The [resolved follow-up report](../eval/results/branch-followups.json) gives 100% hit@3 on each split. These short dialogues use a predicted passage as a citation proxy. Actual process restarts were exercised separately.

## Writer smoke

From the environment above, `PYTHONUNBUFFERED=1 HF_HUB_DISABLE_PROGRESS_BARS=1 .venv/bin/python scripts/smoke_writer.py` ran the cached Qwen2.5-1.5B-Instruct server on loopback, exercised the real CLI and stopped it. These are original wall times in seconds. Search includes cold setup. Process time includes startup and exit.

| Prompt | Search + read | Generation | Writer round trip | Process |
| --- | ---: | ---: | ---: | ---: |
| Hubble draft | 7.472 | 4.578 | 4.637 | 13.218 |
| Comparison with extra retrieval | 5.855 | 14.504 | 14.559 | 21.886 |
| First chat | 6.065 | 9.725 | 9.808 | 17.149 |
| Resumed chat | 6.024 | 4.839 | 4.872 | 11.843 |

**Original citation failures were 4/4.** [Greedy offline replay](SMOKE.md#citation-investigation) reproduced the original token counts and showed no citation tags in any raw reply. The model gave the wrong battery count and truncated the comparison. The guard also missed two verbatim sentences split over PDF lines. Normalizing whitespace recovered them. The changed history prompted a trailing citation on the follow-up, exposing a second parsing issue. After binding a final inline tag to its sentence, both chat turns passed replay. Both drafts still fell back. This checks citation handling only.

Run `bash scripts/mac_smoke.sh` on Apple Silicon for an isolated rebuild, the same flow and a page-image request. [Shell checks passed](SMOKE.md#apple-silicon-one-shot). Mac inference, memory use and actual image interpretation remain unverified.

## Tests and remaining risks

- `.venv/bin/python -m unittest tests.test_investigate tests.test_reader tests.test_rag_{agent,chat,chunks,cite,draft,eval,images,index,options,ranking,session,view}` passed 199 tests.
- `.venv/bin/python -m unittest discover -s tests` ran 217 with the same 5 [notebook errors](../docs-review/DIAGNOSIS.md). Four require `sqlite_vec`, one requires `textual`. A worker separately logged a missing `mlx` import.
- `.venv/bin/python -c "import sys,src.rag.investigate,src.rag.reader;print({'torch','sentence_transformers'} & sys.modules.keys())"` printed `set()`.
- Hard dev and heldout can share PDF pages. False rejections on v1 and missed negatives on hard warrant a new independent validation sample before changing the policy again. Figure retrieval needs stronger links between text and pictures. A page hit or a valid citation cannot establish answer faithfulness.
- Profile the slower p95 with paired dev trials. The isolated decision cost was small, but these sequential CPU runs cannot attribute the full difference. Verify the server's actual token budget and evaluate grounded answers on the target Mac.
