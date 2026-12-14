# NASA retrieval results

**The v1 regression came from rejecting good rankings.** The frozen dev gate rejected 3 of 40 answerable v1 heldout questions. All 40 had a correct page in the first five results. The shipped policy keeps every nonempty ranking and warns on weak evidence. That recovers the hits and reduces abstention recall on hard to zero.

## Durability release verification

The ranking and decision policy was frozen at `c40b3fa`. The subsequent verification at `05b9dda` covered terminal display and writer evidence. The fixed dev splits supplied the warning calibration. Each heldout split was scored once after the freeze. Before values come from the published warning policy. [Published baseline](results/warning-policy.json)

| Set | Split | Hit@1 / 3 / 5 (%) before → after | MRR@5 before → after | Recall@5 (%) before → after |
| --- | --- | ---: | ---: | ---: |
| v1 | dev | 95.00 / 100.00 / 100.00 → 95.00 / 100.00 / 100.00 | 0.9750 → 0.9750 | 100.00 → 100.00 |
| v1 | heldout | 95.00 / 100.00 / 100.00 → 95.00 / 100.00 / 100.00 | 0.9708 → 0.9708 | 98.75 → 98.75 |
| hard v1 | dev | 80.65 / 93.55 / 96.77 → 80.65 / 93.55 / 96.77 | 0.8790 → 0.8790 | 96.77 → 96.77 |
| hard v1 | heldout | 87.10 / 93.55 / 93.55 → 87.10 / 93.55 / 93.55 | 0.9032 → 0.9032 | 93.55 → 93.55 |

Ranking-only and end-to-end scores coincide in each split. There were zero false abstentions. Abstention precision is undefined, and the hard sets have zero abstention recall and F1. The v1 sets contain answerable cases only, so abstention recall and F1 are undefined there.

| Set | Split | Total warnings before → after | After on gold top-page hits | After on negatives | Eval median / p95 (ms) |
| --- | --- | ---: | ---: | ---: | ---: |
| v1 | dev | 8 → 6 | 5 | 0 | 68.245 / 90.321 |
| v1 | heldout | 8 → 6 | 6 | 0 | 65.155 / 91.703 |
| hard v1 | dev | 5 → 5 | 0 | 5 | 69.778 / 133.244 |
| hard v1 | heldout | 6 → 6 | 2 | 4 | 68.588 / 154.212 |

The dev warning calibration reduced warnings on correct top-ranked pages from seven to five in v1. The hard dev warnings on negatives stayed at five, with zero warnings on correct top-ranked pages. Hard dev multi-hop kept 100% all-pages@5. The final resolved follow-up dev run measured 100% hit@3 using the earlier questions as context.

| Hard v1 split | Image-dependent cases | Hit@1 | Hit@5 | MRR@5 |
| --- | ---: | ---: | ---: | ---: |
| dev | 7 | 42.86% | 85.71% | 0.6071 |
| heldout | 8 | 62.50% | 75.00% | 0.6875 |

The dev-only caption-heading trial left figure hit@1 and hit@5 at 42.86% and 85.71%. It was discarded. The trial used `python -m src.rag eval --set eval/nasa_hard_v1.jsonl --split dev --k 5 --label caption-heading-trial` on the scratch experiment. These tests measure retrieval of image-dependent pages.

| Performance check | Before | After |
| --- | ---: | ---: |
| One-shot `ask` wall time, uncached query vector | 8.163 s | 7.410 s |
| Warm retrieval median / p95 on the ordered dev profile | 73.540 / 113.560 ms | 70.459 / 113.656 ms |

The fresh final index contained 646 chunks and took 89.155 s. The cold comparison used the same question, depth and prebuilt corpus in fresh processes with separate empty vector caches. Each wall-time number is one run. The published historical warm median was 81.779 ms.

At the warm-loop implementation, `--startup` recorded 6.399 s to an uncached first result and 7.498 s for that process. The disk-vector-hit process took 0.375 s with Torch still unloaded. One warm process loaded one embedder in 4.536 s and gave the same ranks as the fresh processes. Its 10 distinct queries averaged 0.810 s including startup. Queries after the first had median / p95 70.173 / 197.316 ms. The p95 exceeded the startup profile's 150 ms target.

### Release commands

Run in a scratch copy with the NASA PDFs and the project environment on PATH. The runs used Linux CPU, Python 3.12.16, Torch 2.15.0, Transformers 5.25.0, DuckDB 2.0.0 and PyMuPDF 1.28.2. The baseline timing used the same `ask` and warm profiler commands with source from `381b4c6`. The catalog used Hub revision `hub:f9972ac22e696a105c482202646979e33e4b5a1e`.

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

<details>
<summary>Input hashes from <code>sha256sum eval/*.jsonl data/raw/*.pdf</code></summary>

```text
ca011840231317117d6fbb4e337b9737b0725502103ab6a2e23df6de3e7e6432  eval/nasa_followups_v1.jsonl
9ced74281a7ef4f5c126bf0bb76f77d2576a735df52e4dd23d785111ffd6f7e6  eval/nasa_hard_v1.jsonl
0c0b49ad7463c5d640016f74f415ee5d3b276744349c3163ab41b487e591339c  eval/nasa_v1.jsonl
8e622ca8f6d1ba0cf809549bddfee69e6754c3a3480d151c1fb54baf49b09be0  data/raw/earth_at_night_508.pdf
2440009831defa78d7d54226a23c9ab7ca5380196fb4ea974fd5d6fa911c5ca8  data/raw/hst_overview_fact_sheet.pdf
80bd928ed4ac778067332353fba0dbca143cf5bf6c9ae040fe6c57426f895501  data/raw/hubblefocusgalaxies.pdf
```

</details>

The full suite ran 222 tests on the baseline and 272 on the final implementation. Each run had one error, `test_notebook.MetalPathTest.test_bulk_ingest_calls_the_shipped_clear`, due to missing `mlx`. The lazy imports check passed.

## Frozen comparison

[Original v1](nasa_v1.jsonl) and [independent hard v1](nasa_hard_v1.jsonl) are unchanged. Main is detached `1353d9c` and always answers. The same evaluator scored both systems. We ran dev first, froze the gate, then ran heldout once per system and dataset. [Commands and environment](#reproduction) apply to all rows.

### Ranking and final end-to-end retrieval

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

**Provenance.** Ranking scores are measured. The [warning policy](results/warning-policy.json) in `3a099f3` was run directly on dev. Its heldout end-to-end scores are derived from the single frozen run. Every saved ranking was nonempty. Replacing refusals with warnings leaves every ranked page in place. There were 8 warnings on each v1 split and 5 and 6 on hard dev and heldout respectively. No heldout query was rerun or used to choose a new threshold. This fallback was specified in advance and exercised after the gate failed. It needs independent validation.

- Ranking-only scores use the raw list on answerable questions. End-to-end retrieval gives a rejected answerable zero credit. Hit requires any gold page in the correct PDF. Recall averages the fraction of gold pages retrieved per question. All pages@5 requires every gold page. MRR uses the reciprocal rank of the first hit through rank five, with zero for a miss. A chunk spanning pages can cover multiple gold pages. Repeated chunks consume ranks.
- Abstention precision is the fraction of refusals that were correct. Recall is the fraction of unanswerables refused. F1 is twice the correct refusals divided by total refusals plus total unanswerables. The false-abstain denominator is answerable questions. A dash or JSON null indicates an empty denominator. Hard has 7 dev and 6 heldout negatives. V1 has none.
- Only the question enters search. The CLI retains raw chunk IDs, gold-page ranks and the decision even on rejection. JSON top-level page metrics within each group remain end-to-end for compatibility. `ranking_only` ignores the decision. These measurements stop before agent expansion, writer support checks and generation.

### Frozen gate before the fallback

These are the actual CLI end-to-end scores for the dev-selected gate at `84f8088` (source tree `e3439373`, checked with `git rev-parse d9f4d10:src/rag`). Its ranking-only scores are the branch rows above. The gate met the union-dev objective but failed the v1 heldout floor of 97.5% hit@5 and zero false abstentions. Trying another cutoff on that split would leak test information.

| Set | Split | End-to-end hit@1 / 3 / 5 (%) | MRR | Recall@5 (%) | Abstention P / R / F1 | False abstains |
|---|---|---:|---:|---:|---:|---:|
| v1 | dev | 95.00 / 100.00 / 100.00 | 0.9750 | 100.00 | — / — / — | 0/40 (0.00%) |
| v1 | heldout | 87.50 / 92.50 / 92.50 | 0.8958 | 91.25 | 0.0000 / — / 0.0000 | 3/40 (7.50%) |
| hard | dev | 80.65 / 93.55 / 96.77 | 0.8790 | 96.77 | 1.0000 / 0.7143 / 0.8333 | 0/31 (0.00%) |
| hard | heldout | 87.10 / 93.55 / 93.55 | 0.9032 | 93.55 | 1.0000 / 0.3333 / 0.5000 | 0/31 (0.00%) |

[Main v1 dev](results/main-v1-dev.json) · [heldout](results/main-v1-heldout.json) · [Main hard dev](results/main-hard-dev.json) · [heldout](results/main-hard-heldout.json) · [Gate v1 dev](results/branch-v1-dev.json) · [heldout](results/branch-v1-heldout.json) · [Gate hard dev](results/branch-hard-dev.json) · [heldout](results/branch-hard-heldout.json). These summaries retain all fields except the local query arrays.

## Why v1 regressed

At `c2d26a2`, v1 heldout hit@5 dropped from 97.50% on main to 90.00% on the branch with 4 false abstentions. The direct-question rule treated a match on the subject plus two missing opening words as evidence that the requested fact was absent. Even a high cosine could not override it. The retriever returned an empty list and the evaluator inferred a refusal from that list. The original ranks disappeared. See `git show c2d26a2:eval/RESULTS.md`, `git show c2d26a2:src/rag/engine.py | nl -ba | sed -n '916,938p;970,975p'` and `git show c2d26a2:src/rag/evaluation.py | nl -ba | grep 'not hits'`.

Replaying the old retriever with just its veto disabled reproduced the exact ordered chunk IDs for all 40 v1 and 38 hard dev questions. The four rejected v1 dev examples already ranked the gold page highly.

| Dev ID | Missing terms after normalization | Gold rank |
|---|---|---:|
| earth-018 | solar, event | 1 |
| earth-027 | does, expanding | 1 |
| gal-003 | pair, used | 2 |
| gal-014 | change, surrounding | 1 |

For example, `python -m src.rag ask "What solar event set off the auroras associated with St. Patrick's Day?" -k 1` showed a low-confidence warning and the passage on page 90 describing a coronal mass ejection.

### Dev calibration

We combined both dev splits before choosing a threshold. Each cell shows false abstentions among 71 answerables / correct abstentions among 7 negatives. For simple what/which questions we tested the length of the initial run of missing content terms, allowing one matched subject term first. The candidate required at least three subject words in one passage. Reaching the cosine ceiling protected a strong semantic match from that veto. We retained the existing weak-evidence floor and exact identifier exception for the experiment.

| Cosine ceiling | Gap 1 | Gap 2 | Gap 3 | Gap 4 | Gap 5 |
|---|---:|---:|---:|---:|---:|
| 0.75 | 1 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| 0.80 | 3 / 5 | 1 / 5 | **0 / 5** | 0 / 2 | 0 / 0 |
| 0.85 | 6 / 5 | 2 / 5 | 0 / 5 | 0 / 2 | 0 / 0 |
| 1.00 | 6 / 5 | 2 / 5 | 0 / 5 | 0 / 2 | 0 / 0 |

We minimized false refusals, then maximized negative recall, breaking ties in favor of protecting more semantic matches. The selected ceiling was 0.80 with a gap of 3. The heldout failure shows why word overlap can warn about uncertainty but cannot reliably establish absence. The final code dropped both tuned veto parameters.

<details>
<summary>Calibration and rank checks on dev only</summary>

Use the [evaluation environment](#reproduction) and the candidate decision function from `06dc0ef` for the sweep. The optimized reader in `84f8088` preserved the rankings. The final warning policy has no veto parameters. For the replay, keep the full gate dev CLI reports under their original filenames in `eval/results`.

```bash
.venv/bin/python - <<'PY'
from pathlib import Path
from tempfile import TemporaryDirectory
from src.rag import engine
from src.rag.evaluation import load_cases, page_ranks
from src.rag.ranking import Decision
cases = [c for name in ("nasa_v1", "nasa_hard_v1")
         for c in load_cases(Path(f"eval/{name}.jsonl"), "dev")]
with TemporaryDirectory() as tmp:
    engine.INDEX_DIR = Path(tmp)
    samples = [(c, engine.retrieve(c.question, k=5)) for c in cases]
print("answerable / negatives", sum(bool(c.doc) for c in cases), sum(not c.doc for c in cases))
for ceiling in (0.75, 0.80, 0.85, 1.0):
    for gap in (1, 2, 3, 4, 5):
        refused = [c for c,h in samples if engine.decide(c.question, h, min_gap=gap,
                   strong_match=ceiling) == Decision.ABSTAIN]
        print(ceiling, gap, sum(bool(c.doc) for c in refused), sum(not c.doc for c in refused))
for c,h in samples:
    if c.id in ("earth-018","earth-027","gal-003","gal-014"):
        print(c.id, page_ranks(c,h), engine.decide(c.question,h), bool(engine.supporting_hits(c.question,h)))
PY
before=$(mktemp -d)
git archive c2d26a2 src | tar -x -C "$before"
ln -s "$PWD/rag_index" "$before/rag_index"
PYTHONPATH="$before" python -P - <<'PY'
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import json
from src.rag import engine
from src.rag.evaluation import load_cases
with TemporaryDirectory() as tmp:
    engine.INDEX_DIR = Path(tmp)
    original = engine.should_abstain
    for dataset in ('nasa_v1', 'nasa_hard_v1'):
        report = json.loads(Path(f'eval/results/{dataset}-dev-k5.json').read_text())
        cases = load_cases(Path(f'eval/{dataset}.jsonl'), 'dev')
        with patch.object(engine, 'should_abstain', return_value=False) as gate:
            for case, row in zip(cases, report['queries'], strict=True):
                gate.reset_mock()
                hits = engine.retrieve(case.question, k=5)
                assert case.id == row['id'] and [h.chunk_id for h in hits] == row['chunk_ids']
                if case.doc and gate.called and original(*gate.call_args.args):
                    print(case.id, row['gold_page_ranks'], row['decision'])
        print(dataset, len(cases), "identical rankings")
PY
```

</details>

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

## Latency

Median / nearest-rank p95 in milliseconds. The [profiler](../scripts/profile_retrieval.py) used all 78 dev questions in file order. Each system ran separately after an unrelated warm-up. We used a fresh query cache per dataset and no concurrent benchmark, writer or indexing job. `vmstat 1 3` sampled host activity before each run. The warm-up excludes model loading and BM25 construction. Cache time excludes embedding. Percentiles of individual stages do not add up to total percentiles.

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

The previous branch (`c2d26a2`) reopened the database for every query. A process-local read-only handle now serves short-lived cursors. Changing the file identity invalidates the handle and BM25 together. The replacement test in `tests/test_rag_index.py` reads both versions of a real database. Windows still releases the handle after each read to permit replacement.

BM25 adds a postings lookup and a second SQL fetch to load lexical matches with cosine scores. The previous branch folded that fetch into “Other”, along with metadata, exact matches, name handling and closing the connection. Main has no BM25, fusion or abstention stage. The measured opening cost fell from 13.728 to 0.039 ms at the median. Embedding dominates the tail. The final and frozen profiles have the same embedding code but markedly different embedding p95s. The earlier 570.67 ms v1 heldout p95 (`git show c2d26a2:eval/RESULTS.md`) did not reproduce in the dev profile. Host variation limits causal claims about total time.

### CLI latency by split

| Set | Split | Main | Frozen gate | Warning policy |
|---|---|---:|---:|---:|
| v1 | dev | 80.46 / 98.71 | 71.39 / 100.71 | 79.09 / 166.49 |
| v1 | heldout | 86.58 / 145.89 | 93.55 / 143.94 | — |
| hard | dev | 96.48 / 202.74 | 71.50 / 158.14 | 73.52 / 110.50 |
| hard | heldout | 118.14 / 491.08 | 86.34 / 158.54 | — |

These are actual CLI wall times per query from the [evaluation commands](#reproduction), separate from the profiled dev loop. The warning policy has no new heldout timing. The frozen branch was slower at the v1 heldout median and faster on hard heldout. One sequential sample per split cannot establish a general speedup.

```bash
set -eo pipefail
before=$(mktemp -d)
git archive c2d26a2 src | tar -x -C "$before"
ln -s "$PWD/rag_index" "$before/rag_index"
vmstat 1 3
PYTHONPATH=/tmp/forja-main-1353d9c python scripts/profile_retrieval.py
vmstat 1 3
PYTHONPATH="$before" python scripts/profile_retrieval.py
# Run from the branch for the frozen gate and again after replacing vetoes with warnings.
vmstat 1 3
PYTHONPATH=. python scripts/profile_retrieval.py
```

## Reproduction

Linux CPU with 8 logical CPUs and 15 GiB RAM. Python 3.12.16, torch 2.15.0, transformers 5.25.0, DuckDB 2.0.0 and PyMuPDF 1.28.2. Both indexes use the same three PDFs and cached CPU embedder. The detached main index has 459 chunks and the branch index has 646. Commands ran from the branch root. Compare the hashes against the [hard set README](nasa_hard_v1.README.md). Hard splits by question and can share pages. V1 is page-disjoint and seeded, checked with `python -m unittest tests.test_rag_eval`.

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

The [baseline driver](../scripts/eval_main.py) verifies the worktree revision and clean retrieval files, imports main's engine and adds a manifest reader and an always-answer decision for the branch evaluator. Each invocation scores both sets for the selected split. We repeated only the two branch **dev** commands for `3a099f3`. The following checks used the existing indexes.

```bash
nproc
free -h
python -c "import sys,importlib.metadata as m;print(sys.version);print({d:m.version(d) for d in ('torch','transformers','duckdb','pymupdf')})"
sha256sum eval/nasa_{v1,hard_v1}.jsonl data/raw/*.pdf /tmp/forja-main-1353d9c/data/raw/*.pdf
python - <<'PY'
from pathlib import Path
from src.rag import engine
m = engine.read_manifest()
assert m["inputs"] == engine.input_fingerprints(Path("data/raw").resolve())
assert engine.stored_chunk_count() == m["chunk_count"]
PY
```

For a new checkout only, prepare the indexes before evaluation using the exports above. The branch index command replaces the local catalog.

```bash
git worktree add --detach /tmp/forja-main-1353d9c 1353d9c
mkdir -p /tmp/forja-main-1353d9c/data/raw
cp data/raw/*.pdf /tmp/forja-main-1353d9c/data/raw/
python_bin="$PWD/.venv/bin/python"
(cd /tmp/forja-main-1353d9c && "$python_bin" -m src.rag index --data data/raw)
python -m src.rag index --data data/raw
```

<details>
<summary>Audit the deterministic fallback from saved output without another retrieval</summary>

We kept full reports locally in `rag_index/calibration-full`, naming them like their summaries. For example, `nasa_v1-heldout-k5.json` became `branch-v1-heldout.json`. The post-fallback dev CLI outputs also matched each original chunk ID and each expected decision. An answered query stays answered, a warning stays a warning and a nonempty refusal becomes a warning.

```bash
.venv/bin/python - <<'PY'
from pathlib import Path
import json
for path in sorted(Path("rag_index/calibration-full").glob("branch-*.json")):
    report = json.loads(path.read_text())
    frozen = report["overall"]
    policy = json.loads(Path("eval/results/warning-policy.json").read_text())[path.stem]
    assert all(q["chunk_ids"] for q in report["queries"])
    assert all(policy[k] == v for k,v in frozen["ranking_only"].items())
    assert policy["n_low_confidence"] == frozen["n_low_confidence"] + frozen["n_abstained"]
    assert policy["n_abstained"] == policy["false_abstain_rate"] == 0
    print(path.stem, frozen["n"], policy["n_low_confidence"], policy["hit@5"])
PY
```

</details>

## Follow-up retrieval

These historical runs predate the warning policy. They were not repeated during calibration.

[Dialogues](nasa_followups_v1.jsonl) keep each conversation together, with a fixed seeded split by document. The first turn seeds history and a top prediction stands in for its citation. Each split has 8 scored follow-ups. The small set mostly tests same-page references. The [real writer smoke](../docs-review/SMOKE.md) separately covers persistence.

| Mode | Dev hit@3 | Heldout hit@3 | Command |
| --- | ---: | ---: | --- |
| Raw | 37.50% | 37.50% | `.venv/bin/python -m src.rag eval --followups raw --split dev --label followups-raw-dev` |
| Legacy | 75.00% | 62.50% | `.venv/bin/python -m src.rag eval --followups legacy --split dev --label followups-legacy-dev` |
| [Previously resolved](results/branch-followups.json) | 100.00% | 100.00% | `.venv/bin/python -m src.rag eval --followups resolved --split all --label branch-followups` |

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
