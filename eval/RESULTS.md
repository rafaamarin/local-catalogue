# NASA retrieval results

**Hard heldout improved, with a regression on the original battery.** The branch retrieved all cited pages for every hard heldout multi-hop item at depth five. It declined half the unanswerables and neither system found every figure. The same rule falsely rejected 4 of 40 answerable questions on each original split. The earlier v1 targets no longer hold. Retrieval was slower in these runs.

## Frozen comparison

[Original v1](nasa_v1.jsonl) and [independent hard v1](nasa_hard_v1.jsonl). Linked JSON files contain aggregate metrics, including per-type and per-document results. Commands were run from the branch root with the [environment below](#reproduction). The one main command produces all main rows.

| System | Set | Split | Hit@1 | Hit@3 | Hit@5 | MRR@5 | Recall@5 | Abstention P / R / F1 | False abstain | Command |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |
| [main](results/main-v1-dev.json) | v1 | dev | 82.50% | 87.50% | 87.50% | 0.8500 | 87.50% | — / — / — | 0.00% | `.venv/bin/python -m scripts.eval_main /tmp/forja-main-1353d9c` |
| [branch](results/branch-v1-dev.json) | v1 | dev | 87.50% | 90.00% | 90.00% | 0.8875 | 90.00% | 0.0000 / — / 0.0000 | 10.00% | `.venv/bin/python -m src.rag eval --set eval/nasa_v1.jsonl --split dev --label branch-v1-dev` |
| [main](results/main-v1-heldout.json) | v1 | heldout | 80.00% | 95.00% | 97.50% | 0.8758 | 97.50% | — / — / — | 0.00% | `.venv/bin/python -m scripts.eval_main /tmp/forja-main-1353d9c` |
| [branch](results/branch-v1-heldout.json) | v1 | heldout | 85.00% | 90.00% | 90.00% | 0.8708 | 88.75% | 0.0000 / — / 0.0000 | 10.00% | `.venv/bin/python -m src.rag eval --set eval/nasa_v1.jsonl --split heldout --label branch-v1-heldout` |
| [main](results/main-hard-dev.json) | hard | dev | 74.19% | 93.55% | 96.77% | 0.8468 | 95.70% | — / 0.0000 / 0.0000 | 0.00% | `.venv/bin/python -m scripts.eval_main /tmp/forja-main-1353d9c` |
| [branch](results/branch-hard-dev.json) | hard | dev | 80.65% | 93.55% | 96.77% | 0.8790 | 96.77% | 1.0000 / 0.4286 / 0.6000 | 0.00% | `.venv/bin/python -m src.rag eval --set eval/nasa_hard_v1.jsonl --split dev --label branch-hard-dev` |
| [main](results/main-hard-heldout.json) | hard | heldout | 80.65% | 90.32% | 90.32% | 0.8548 | 87.63% | — / 0.0000 / 0.0000 | 0.00% | `.venv/bin/python -m scripts.eval_main /tmp/forja-main-1353d9c` |
| [branch](results/branch-hard-heldout.json) | hard | heldout | 87.10% | 93.55% | 93.55% | 0.9032 | 93.55% | 1.0000 / 0.5000 / 0.6667 | 0.00% | `.venv/bin/python -m src.rag eval --set eval/nasa_hard_v1.jsonl --split heldout --label branch-hard-heldout` |

Main **always answers** at retrieval time. It returns candidates for every query. Its abstention recall on hard is zero. No threshold was added. On hard dev and heldout there are 31 answerable questions per split plus 7 and 6 unanswerables respectively. The branch rejected 3 unanswerables on each split and no answerables. The original set has no unanswerable items.

- Hit credits any gold page from the correct PDF in the first k chunks. MRR is truncated at five. Recall averages the fraction of distinct gold pages found for each question. All pages@5 requires every gold page. Repeated chunks consume ranks. Wrong abstentions score zero. Only answerable items enter these metrics.
- Abstention precision is the share of rejections that were correct. Recall is the share of unanswerables rejected. F1 is twice the correct rejections divided by total rejections plus total unanswerables. False abstain is the share of answerables rejected. A dash or JSON null denotes a zero denominator.
- Only question text enters standalone search. No reference answer, type, image flag, overlap, filename or gold page is provided. These scores precede agent expansion, support filtering and generation.

## Hard by type

| Type | Split | System | n | Hit@1 | Hit@3 | Hit@5 | MRR@5 | Recall@5 | All pages@5 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| multi-hop | dev | main | 8 | 75.00% | 100.00% | 100.00% | 0.8750 | 95.83% | 87.50% |
| multi-hop | dev | branch | 8 | 100.00% | 100.00% | 100.00% | 1.0000 | 100.00% | 100.00% |
| multi-hop | heldout | main | 7 | 100.00% | 100.00% | 100.00% | 1.0000 | 88.10% | 71.43% |
| multi-hop | heldout | branch | 7 | 100.00% | 100.00% | 100.00% | 1.0000 | 100.00% | 100.00% |
| numeric | dev | main | 6 | 83.33% | 100.00% | 100.00% | 0.9167 | 100.00% | 100.00% |
| numeric | dev | branch | 6 | 83.33% | 100.00% | 100.00% | 0.9167 | 100.00% | 100.00% |
| numeric | heldout | main | 6 | 83.33% | 100.00% | 100.00% | 0.9167 | 100.00% | 100.00% |
| numeric | heldout | branch | 6 | 100.00% | 100.00% | 100.00% | 1.0000 | 100.00% | 100.00% |
| paraphrase-hard | dev | main | 10 | 100.00% | 100.00% | 100.00% | 1.0000 | 100.00% | 100.00% |
| paraphrase-hard | dev | branch | 10 | 90.00% | 100.00% | 100.00% | 0.9500 | 100.00% | 100.00% |
| paraphrase-hard | heldout | main | 10 | 90.00% | 90.00% | 90.00% | 0.9000 | 90.00% | 90.00% |
| paraphrase-hard | heldout | branch | 10 | 90.00% | 100.00% | 100.00% | 0.9500 | 100.00% | 100.00% |

For the unanswerable type see precision, recall and F1 over each full split above. Precision computed only on negatives would hide false rejections.

### Image-dependent items

Verified that `needs_image=true` selects exactly the figure rows. Both systems search text, including captions and nearby descriptions. Neither embeds pixels. These are page hits only. Finding a page does not establish that the writer saw or understood the figure.

| Type | Split | System | n | Hit@1 | Hit@3 | Hit@5 | MRR@5 | Recall@5 | All pages@5 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| figure | dev | main | 7 | 28.57% | 71.43% | 85.71% | 0.5357 | 85.71% | 85.71% |
| figure | dev | branch | 7 | 42.86% | 71.43% | 85.71% | 0.6071 | 85.71% | 85.71% |
| figure | heldout | main | 8 | 50.00% | 75.00% | 75.00% | 0.6250 | 75.00% | 75.00% |
| figure | heldout | branch | 8 | 62.50% | 75.00% | 75.00% | 0.6875 | 75.00% | 75.00% |

## Selection and timing

The [old decision on hard dev](results/hard-initial-dev.json) rejected both answerable figure questions it flagged, and no negatives. It scored 77.42% hit@1, 90.32% hit@3, 93.55% hit@5 and 0.8468 MRR. Command at `0142068` was `.venv/bin/python -m src.rag eval --set eval/nasa_hard_v1.jsonl --split dev --label hard-initial-dev`.

The negatives matched topics strongly, so increasing the global threshold would lose more figures. Using hard dev only, we lowered the minimum weighted cosine and term-coverage score from 0.60 to 0.55 and added a missing-property check for direct English what/which questions. The check declines a query when both leading content terms are missing from the first three results but a passage matches at least three later terms. It skips requests containing ‘and’ or multiple question marks. Exact identifier matches bypass abstention. See `git show 39584f9 -- src/rag/engine.py`. This improved hard dev F1 from 0 to 0.6000. Retrieval froze at `39584f9` before the branch hard heldout run. The original v1 measurements followed, with no retuning. The heuristic is sensitive to paraphrases and question format.

Each run starts with an untimed warm-up and a fresh temporary query cache. Times include query embedding, cache I/O and retrieval. p95 is nearest rank. Single runs on a shared CPU do not isolate causes of the latency change.

| Set | Split | Main median / p95 ms | Branch median / p95 ms |
|---|---|---:|---:|
| v1 | dev | 67.84 / 90.71 | 119.31 / 847.12 |
| v1 | heldout | 67.19 / 84.11 | 101.48 / 570.67 |
| hard | dev | 70.80 / 86.84 | 173.20 / 717.98 |
| hard | heldout | 74.02 / 116.62 | 149.20 / 670.09 |

The isolated decision itself took 0.1455 ms per list on hard dev. The command below measures just the predicate on precomputed lists, excluding retrieval.

<details>
<summary>Decision timing command</summary>

```bash
.venv/bin/python - <<'PY'
import tempfile, timeit, statistics
from pathlib import Path
from unittest.mock import patch
from src.rag import engine
from src.rag.evaluation import load_cases
with tempfile.TemporaryDirectory() as tmp, patch.object(engine, "INDEX_DIR", Path(tmp)), patch.object(engine, "should_abstain", return_value=False):
    samples = [(c.question, engine.retrieve(c.question,k=5)) for c in load_cases(Path("eval/nasa_hard_v1.jsonl"), "dev")]
times = timeit.repeat(lambda: [engine.should_abstain(q,h) for q,h in samples], number=10, repeat=5)
print("median ms per candidate list", 1000*statistics.median(times)/(10*len(samples)))
PY
```
</details>

## Reproduction

Linux CPU. `nproc` returned 8 and `free -h` showed 15 GiB. Python 3.12.16, torch 2.15.0, transformers 5.25.0, DuckDB 2.0.0 and PyMuPDF 1.28.2 from `.venv/bin/python -c "import sys,importlib.metadata as m;print(sys.version);print({d:m.version(d) for d in ('torch','transformers','duckdb','pymupdf')})"`.

Start with `data/raw` containing only the three PDFs in the [hard set README](nasa_hard_v1.README.md). The supplied verifier passed for 75 items and 79 page references. The hard set splits by item and pages can be shared. V1 keeps gold pages disjoint and uses seed 42, checked by `.venv/bin/python -m unittest tests.test_rag_eval`. Keep labels fixed and use new filenames for additions.

```bash
sed -n 's/^`\([0-9a-f]\{64\}\)`$/\1  eval\/nasa_hard_v1.jsonl/p' eval/nasa_hard_v1.README.md | sha256sum -c -
cmp /workspace/forja-codex/hard/README.md eval/nasa_hard_v1.README.md
sha256sum eval/nasa_hard_v1.jsonl data/raw/*.pdf
(cd /workspace/forja-codex/hard && sed -n '/^import json, random$/,/^verify(Path/p' README.md | /workspace/local-catalogue/.venv/bin/python -B)
export RAG_EMBED_MODEL=google/embeddinggemma-2 HF_HUB_OFFLINE=1 PYTHONHASHSEED=42 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 HF_HUB_DISABLE_PROGRESS_BARS=1
git worktree add --detach /tmp/forja-main-1353d9c 1353d9c
mkdir -p /tmp/forja-main-1353d9c/data/raw
cp data/raw/*.pdf /tmp/forja-main-1353d9c/data/raw/
python_bin="$PWD/.venv/bin/python"
(cd /tmp/forja-main-1353d9c && git status -sb && sha256sum data/raw/*.pdf && time "$python_bin" -m src.rag index --data data/raw)
.venv/bin/python -m scripts.eval_main /tmp/forja-main-1353d9c
# For a fresh clone, build the branch index before running the branch rows.
time .venv/bin/python -m src.rag index --data data/raw
```

The verification block uses the supplied source directory on this box. Elsewhere run the verifier in the hard README alongside the PDFs. The detached index took 1m38.371s for 459 chunks. [The baseline driver](../scripts/eval_main.py) checks Git, imports the worktree engine, adapts only its JSON manifest reader and calls the branch evaluator. The measured branch reused its 646-chunk snapshot. `engine.index_catalog(rebuild=False, data_dir=Path("data/raw"))` validated the current hashes and stored count. Run the branch rows above after indexing. Do not evaluate heldout during development.

The evaluator writes full reports locally. For review, remove the `queries` array from each report. The committed summaries retain all remaining fields. Per-query IDs depend on chunking and are diagnostic only.

## Follow-up retrieval

[Dialogues](nasa_followups_v1.jsonl) keep each conversation together, with a fixed seeded split by document. The first turn seeds history and a top prediction stands in for its citation. Each split has 8 scored follow-ups. The small set mostly tests same-page references. The [real writer smoke](../docs-review/SMOKE.md) separately covers persistence.

| Mode | Dev hit@3 | Heldout hit@3 | Command |
| --- | ---: | ---: | --- |
| Raw | 37.50% | 37.50% | `.venv/bin/python -m src.rag eval --followups raw --split dev --label followups-raw-dev` |
| Legacy | 75.00% | 62.50% | `.venv/bin/python -m src.rag eval --followups legacy --split dev --label followups-legacy-dev` |
| [Final resolved](results/branch-followups.json) | 100.00% | 100.00% | `.venv/bin/python -m src.rag eval --followups resolved --split all --label branch-followups` |

Raw and legacy were measured at `7f800b8` with both occurrences of `dev` replaced by `heldout` for the second split.

<details>
<summary>Earlier v1 measurements before the independent battery</summary>

[Historical split summaries](results/history.json). Run each command on its corresponding implementation commit. Stage labels preserve the original commands and timings. A CPU reranker trial reduced dev MRR and was discarded.

| Change | Split | Hit@1 | Hit@3 | Hit@5 | MRR@5 | Recall@5 | Median / p95 ms | Command |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Atomic index and cache | dev | 82.50% | 87.50% | 87.50% | 0.8500 | 87.50% | 85.41 / 303.77 | `.venv/bin/python -m src.rag eval --split all --label reliability` |
| Atomic index and cache | heldout | 80.00% | 95.00% | 97.50% | 0.8758 | 97.50% | 83.83 / 466.00 | `.venv/bin/python -m src.rag eval --split all --label reliability` |
| Hybrid, layout and names | dev | 95.00% | 100.00% | 100.00% | 0.9750 | 100.00% | 77.21 / 121.99 | `.venv/bin/python -m src.rag eval --split dev --label retrieval-dev` |
| Hybrid, layout and names | heldout | 95.00% | 100.00% | 100.00% | 0.9708 | 98.75% | 76.56 / 85.68 | `.venv/bin/python -m src.rag eval --split heldout --label retrieval-heldout` |
| Named sessions | dev | 95.00% | 100.00% | 100.00% | 0.9750 | 100.00% | 76.39 / 89.68 | `.venv/bin/python -m src.rag eval --split all --label sessions` |
| Named sessions | heldout | 95.00% | 100.00% | 100.00% | 0.9708 | 98.75% | 76.58 / 94.60 | `.venv/bin/python -m src.rag eval --split all --label sessions` |
| Joint writer budget | dev | 95.00% | 100.00% | 100.00% | 0.9750 | 100.00% | 83.84 / 108.90 | `.venv/bin/python -m src.rag eval --split all --label budgets` |
| Joint writer budget | heldout | 95.00% | 100.00% | 100.00% | 0.9708 | 98.75% | 83.82 / 123.63 | `.venv/bin/python -m src.rag eval --split all --label budgets` |
| Bounded evidence search | dev | 95.00% | 100.00% | 100.00% | 0.9750 | 100.00% | 76.60 / 100.52 | `.venv/bin/python -m src.rag eval --split all --label agent` |
| Bounded evidence search | heldout | 95.00% | 100.00% | 100.00% | 0.9708 | 98.75% | 77.48 / 103.85 | `.venv/bin/python -m src.rag eval --split all --label agent` |
| Page images | dev | 95.00% | 100.00% | 100.00% | 0.9750 | 100.00% | 81.88 / 114.93 | `.venv/bin/python -m src.rag eval --split all --label images` |
| Page images | heldout | 95.00% | 100.00% | 100.00% | 0.9708 | 98.75% | 84.83 / 98.67 | `.venv/bin/python -m src.rag eval --split all --label images` |
| Compact terminal | dev | 95.00% | 100.00% | 100.00% | 0.9750 | 100.00% | 81.96 / 297.46 | `.venv/bin/python -m src.rag eval --split all --label terminal` |
| Compact terminal | heldout | 95.00% | 100.00% | 100.00% | 0.9708 | 98.75% | 79.65 / 217.83 | `.venv/bin/python -m src.rag eval --split all --label terminal` |
| Retrieval abstention | dev | 95.00% | 100.00% | 100.00% | 0.9750 | 100.00% | 80.75 / 121.40 | `.venv/bin/python -m src.rag eval --split dev --label abstention-dev` |
| Retrieval abstention | heldout | 95.00% | 100.00% | 100.00% | 0.9708 | 98.75% | 81.01 / 180.48 | `.venv/bin/python -m src.rag eval --split heldout --label abstention-heldout` |

</details>
