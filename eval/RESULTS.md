# NASA retrieval baseline

**Heldout hit@5 was 39/40 (97.50%).** Dev was 35/40 (87.50%). The heldout point estimate exceeds the owner's 90% target for finding a relevant page. The illustrative 95% Wilson interval is 87.1%–99.6% under independent sampling. These hand-written questions share documents and are not a random population sample. More independent questions and documents are needed to establish a general claim. There was no writer run, answer faithfulness score or test of pixel understanding.

## BASELINE

Run the environment block below before the table commands. The last row pools the two result files, with no second heldout pass. Median and p95 are milliseconds per query.

| Change | Split | Hit@1 | Hit@3 | Hit@5 | MRR@5 | Recall@5 | Median | p95 | Command |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Unchanged | [dev](results/baseline-dev.json) | 82.50% | 87.50% | 87.50% | 0.8500 | 87.50% | 73.03 | 87.33 | `.venv/bin/python -m src.rag eval --set eval/nasa_v1.jsonl --split dev --k 5 --label baseline-dev` |
| Unchanged | [heldout](results/baseline-heldout.json) | 80.00% | 95.00% | 97.50% | 0.8758 | 97.50% | 75.26 | 367.46 | `.venv/bin/python -m src.rag eval --set eval/nasa_v1.jsonl --split heldout --k 5 --label baseline-heldout` |
| Unchanged | all | 81.25% | 91.25% | 92.50% | 0.8629 | 92.50% | 74.36 | 105.38 | [Pool both runs](#recompute-the-table) |

Each report includes per-document and per-type metrics, per-query latency, first matching rank for each reference page and ranked chunk IDs. Reusing a label overwrites that file. Choose new labels for future runs. The higher heldout p95 warrants repeated timing on dev before drawing performance conclusions.

**Dev inspection.** The misses on the [frozen set](nasa_v1.jsonl) were `earth-012`, `earth-035`, `gal-003`, `gal-010` and `hst-011` (filter `queries` for all-null `gold_page_ranks` in the [dev report](results/baseline-dev.json)). Test lexical ranking on the named locations, page diversity on the duplicate page returned for `gal-010` and query decomposition on the Bakken comparison. Keep heldout out of tuning.

## Reproduction

The corpus was indexed with the original engine on the local CPU. `git log --oneline --max-count=4` at run time showed base `1353d9c`, review `fcd4df5`, frozen set `5289208`, evaluator `03c28b8`. `git diff --exit-code main -- src/rag/{engine,chunks,draft}.py` was clean. No server or generative model was used.

```bash
export RAG_EMBED_MODEL=google/embeddinggemma-2 HF_HUB_OFFLINE=1 PYTHONHASHSEED=42 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
time .venv/bin/python -m src.rag index --data data/raw
cat rag_index/manifest.json
sha256sum data/raw/*.pdf eval/nasa_v1.jsonl
.venv/bin/python -c 'from src.rag.engine import resolve_model_dir;print(resolve_model_dir())'
.venv/bin/python -c 'import sys,importlib.metadata as m;print(sys.version);print({d:m.version(d) for d in ("torch","transformers","duckdb","pymupdf")})'
```

Index wall time was **1m58.811s** for **459 chunks**. The index was built in a separate checkout's ignored `rag_index/`. Reindexing replaces the catalog in the active checkout. Environment from the commands above was Python 3.12.16, torch 2.15.0, transformers 5.25.0, DuckDB 2.0.0 and PyMuPDF 1.28.2. Cached `google/embeddinggemma-2` snapshot was `f9972ac22e696a105c482202646979e33e4b5a1e`. Compare the resolved snapshot before rerunning.

| Input | Chunks | Dev | Heldout | SHA-256 |
| --- | ---: | ---: | ---: | --- |
| earth_at_night_508.pdf | 368 | 20 | 20 | `8e622ca8f6d1ba0cf809549bddfee69e6754c3a3480d151c1fb54baf49b09be0` |
| hst_overview_fact_sheet.pdf | 8 | 6 | 6 | `2440009831defa78d7d54226a23c9ab7ca5380196fb4ea974fd5d6fa911c5ca8` |
| hubblefocusgalaxies.pdf | 83 | 14 | 14 | `80bd928ed4ac778067332353fba0dbca143cf5bf6c9ae040fe6c57426f895501` |

## Evaluation contract

- **Retrieval** calls `engine.retrieve(question, k=max(5, k))` on each question alone. Neither answers, document names nor gold pages are passed as hints. Scores precede support filtering, neighborhood loading and generation. Extra pinned results are cut to depth. Repeated chunks from the same page consume ranks.
- **Hit@k** credits any chunk among the first k whose source filename and physical PDF page match. Ranges include both endpoints. **MRR@k** averages the reciprocal of the first relevant rank, with zero for misses. **Recall@k** averages each question's fraction of distinct gold pages found. A multi-hop hit can earn partial recall. In these runs each multi-hop query retrieved either every gold page or none, so hit and recall coincide at the measured cutoff.
- **Timing** uses wall time around each retrieval in JSONL order. An unrelated untimed warm-up loads the embedder and DuckDB path. Each process has an isolated empty query cache for the measured workload. New query embedding, cache I/O and search are included. The evaluator rotates the temporary cache at the engine's capacity to avoid its eviction bug. p95 uses nearest rank. See [evaluation.py](../src/rag/evaluation.py).
- **Versioning** uses one JSON object per line with unique `id`, `question`, `doc` (unique filename in the index), `gold_pages` (distinct positive 1-based PDF page numbers), short reference `answer`, `type` and `split`. Chunk IDs depend on locators, so they are diagnostics in the results only. Keep this set unchanged. Use a new filename and `--set` for additions. Re-measure the baseline if the corpus changes.
- **Split** was fixed before any scoring. Use Python `random.Random(42)`. Group by document and type, except the short overview, grouped by document alone. In sorted group order, shuffle distinct gold-page tuples in first occurrence order and assign the first half to dev. All questions on a fact-sheet page stay together. `.venv/bin/python -m unittest tests.test_rag_eval` replays the assignment and checks for shared gold pages. Tune on dev, freeze the candidate, then score heldout.
- **Sources** were read with PyMuPDF and selected figures checked with Poppler. The 80 entries cover 78 distinct source pages, with 20 paraphrases, 19 caption questions, 18 number/date questions, 15 factual lookups and 8 multi-hop questions. For facing-page figures the text explaining the image is the reference. The small fact sheet makes page hits easier than passage identification. The following audit prints each supporting page.

```bash
.venv/bin/python - <<'PY'
import json, pymupdf
from pathlib import Path
from collections import Counter
rows = [json.loads(line) for line in Path("eval/nasa_v1.jsonl").read_text().splitlines()]
seen = {}
for path in sorted(Path("data/raw").glob("*.pdf")):
    with pymupdf.open(path) as pdf:
        for row in rows:
            if row["doc"] != path.name:
                continue
            for p in row["gold_pages"]:
                text = pdf[p-1].get_text()
                assert p >= 1 and text.strip()
                assert seen.setdefault((path.name, p), row["split"]) == row["split"]
                print(row["id"], path.name, p, " ".join(text.split()))
assert {doc for doc, p in seen} == {r["doc"] for r in rows}
print(len(rows), len(seen), Counter(r["type"] for r in rows))
PY
```

## Recompute the table

The stored ranks were also independently checked by looking up all returned chunk IDs in DuckDB and comparing their source filenames and page locators to the frozen questions. The following command needs only the committed reports.

```bash
.venv/bin/python - <<'PY'
import json, math, statistics
from pathlib import Path

both = []
for split in ("dev", "heldout", "all"):
    if split == "all":
        rows = both
    else:
        rows = json.loads(Path(f"eval/results/baseline-{split}.json").read_text())["queries"]
        both.extend(rows)
    n = len(rows)
    ranks = [[v or math.inf for v in row["gold_page_ranks"]] for row in rows]
    hits = [sum(min(rr) <= k for rr in ranks) for k in (1, 3, 5)]
    ms = sorted(row["latency_ms"] for row in rows)
    print(split, n, hits, [f"{h/n:.2%}" for h in hits],
          f"{statistics.mean(1/min(rr) for rr in ranks):.4f}",
          f"{statistics.mean(statistics.mean(r <= 5 for r in rr) for rr in ranks):.2%}",
          f"{statistics.median(ms):.2f}", f"{ms[math.ceil(.95*n)-1]:.2f}")
    if split == "heldout":
        p, z = hits[-1]/n, statistics.NormalDist().inv_cdf(.975)
        center = p + z*z/(2*n)
        delta = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))
        print("Wilson 95%", [f"{x/(1+z*z/n):.1%}" for x in (center-delta, center+delta)])
PY
```

## Test status

| Command | Result |
| --- | --- |
| `.venv/bin/python -m unittest tests.test_rag_eval` | 7 passed, no index or models |
| `.venv/bin/python -m unittest tests.test_investigate tests.test_reader tests.test_rag_{chat,chunks,cite,draft,index,view,eval}` | 169 passed, including the original 162 catalog and findings tests |
| `.venv/bin/python -m unittest discover -s tests` | 187 run, 5 errors. The pre-change run had the same 5 errors in 180 tests. Missing notebook extras are `sqlite_vec` and `textual`. A notebook worker also reports missing `mlx`. See [diagnosis](../docs-review/DIAGNOSIS.md). |
| `.venv/bin/python -c "import sys,src.rag.investigate,src.rag.reader;print({'torch','sentence_transformers'} & sys.modules.keys())"` | Empty set |

## Improvements

Same environment, v1 labels, query order within splits and warm-up as above. Each all-split invocation measures each query once and breaks it down by split. Milliseconds are per retrieval. Session, context, agent, image delivery and terminal changes also need separate behavior tests because this table scores standalone search.

| Change | Split | Hit@1 | Hit@3 | Hit@5 | MRR@5 | Recall@5 | Median / p95 ms | Command |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| [Atomic index and cache](results/reliability.json) | dev | 82.50% | 87.50% | 87.50% | 0.8500 | 87.50% | 85.41 / 303.77 | `.venv/bin/python -m src.rag eval --split all --label reliability` |
| [Atomic index and cache](results/reliability.json) | heldout | 80.00% | 95.00% | 97.50% | 0.8758 | 97.50% | 83.83 / 466.00 | `.venv/bin/python -m src.rag eval --split all --label reliability` |
| [Hybrid, layout and names](results/retrieval-dev.json) | dev | 95.00% | 100.00% | 100.00% | 0.9750 | 100.00% | 77.21 / 121.99 | `.venv/bin/python -m src.rag eval --split dev --label retrieval-dev` |
| [Hybrid, layout and names](results/retrieval-heldout.json) | heldout | 95.00% | 100.00% | 100.00% | 0.9708 | 98.75% | 76.56 / 85.68 | `.venv/bin/python -m src.rag eval --split heldout --label retrieval-heldout` |
| [Named sessions](results/sessions.json) | dev | 95.00% | 100.00% | 100.00% | 0.9750 | 100.00% | 76.39 / 89.68 | `.venv/bin/python -m src.rag eval --split all --label sessions` |
| [Named sessions](results/sessions.json) | heldout | 95.00% | 100.00% | 100.00% | 0.9708 | 98.75% | 76.58 / 94.60 | `.venv/bin/python -m src.rag eval --split all --label sessions` |
| [Joint writer budget](results/budgets.json) | dev | 95.00% | 100.00% | 100.00% | 0.9750 | 100.00% | 83.84 / 108.90 | `.venv/bin/python -m src.rag eval --split all --label budgets` |
| [Joint writer budget](results/budgets.json) | heldout | 95.00% | 100.00% | 100.00% | 0.9708 | 98.75% | 83.82 / 123.63 | `.venv/bin/python -m src.rag eval --split all --label budgets` |
| [Bounded evidence search](results/agent.json) | dev | 95.00% | 100.00% | 100.00% | 0.9750 | 100.00% | 76.60 / 100.52 | `.venv/bin/python -m src.rag eval --split all --label agent` |
| [Bounded evidence search](results/agent.json) | heldout | 95.00% | 100.00% | 100.00% | 0.9708 | 98.75% | 77.48 / 103.85 | `.venv/bin/python -m src.rag eval --split all --label agent` |
| [Page images](results/images.json) | dev | 95.00% | 100.00% | 100.00% | 0.9750 | 100.00% | 81.88 / 114.93 | `.venv/bin/python -m src.rag eval --split all --label images` |
| [Page images](results/images.json) | heldout | 95.00% | 100.00% | 100.00% | 0.9708 | 98.75% | 84.83 / 98.67 | `.venv/bin/python -m src.rag eval --split all --label images` |
| [Compact terminal](results/terminal.json) | dev | 95.00% | 100.00% | 100.00% | 0.9750 | 100.00% | 81.96 / 297.46 | `.venv/bin/python -m src.rag eval --split all --label terminal` |
| [Compact terminal](results/terminal.json) | heldout | 95.00% | 100.00% | 100.00% | 0.9708 | 98.75% | 79.65 / 217.83 | `.venv/bin/python -m src.rag eval --split all --label terminal` |
| [Retrieval abstention](results/abstention-dev.json) | dev | 95.00% | 100.00% | 100.00% | 0.9750 | 100.00% | 80.75 / 121.40 | `.venv/bin/python -m src.rag eval --split dev --label abstention-dev` |
| [Retrieval abstention](results/abstention-heldout.json) | heldout | 95.00% | 100.00% | 100.00% | 0.9708 | 98.75% | 81.01 / 180.48 | `.venv/bin/python -m src.rag eval --split heldout --label abstention-heldout` |
<!-- eval rows -->

Rebuilt with `time .venv/bin/python -m src.rag index --data data/raw` before the reliability row. This took 1m38.536s for 459 chunks. The new index stores SHA-256 fingerprints and authoritative metadata inside the database. `.venv/bin/python -m unittest tests.test_rag_index tests.test_rag_eval tests.test_rag_cite tests.test_rag_draft` passed 96 tests including failure injection, same-length input replacement and FIFO eviction.

### Retrieval selection on dev only

Equal-weight reciprocal rank fusion (offset 5, at least 40 candidates per list) gives a page one vote per list. The best chunk represents that page. Among the first three candidates prefer whole names from the question. Scores displayed as cosine remain cosines. Parameters can be inspected with `cat -n src/rag/ranking.py` and `cat -n src/rag/engine.py`.

- The original index with fusion gave [92.50% hit@1, 97.50% hit@3, 100% hit@5 and 0.9550 MRR](results/hybrid-dev.json). Rebuilding with block and caption boundaries raised [hit@3 to 100% and MRR to 0.9625](results/layout-dev.json). Exploratory commands were `PYTHONPATH=. .venv/bin/python /tmp/compare_rank.py hybrid` and `PYTHONPATH=. .venv/bin/python /tmp/compare_rank.py layout`. These temporary drivers called `run_eval` against each index before adding the whole-name preference. The JSON files retain the rankings.
- A CPU trial of `cross-encoder/ms-marco-MiniLM-L-6-v2` reordered the first five layout candidates before the name preference. Dev hit@1 fell from 37/40 to 36/40 and MRR from 0.9625 to 0.9500. The added median/p95 time was 41.64/68.07 ms. The transient experiment `PYTHONPATH=. .venv/bin/python /tmp/layout_cross_dev.py` used cached dev embeddings and the passage body alone. Rejected the reranker. No runtime dependency.
- Rebuilt with `time .venv/bin/python -m src.rag index --data data/raw` in 1m9.570s for 646 chunks. The final retrieval rows above are the only selected retrieval configuration. Subsequent steps leave independent ranking fixed.

### Follow-up retrieval

[Conversation set](nasa_followups_v1.jsonl). Questions were written from PyMuPDF text on physical pages. Python `random.Random(42)` shuffled dialogue indices in document order (Earth, Galaxies, overview), assigning the first half per document to dev. Keep whole dialogues together. The seed question establishes context and is excluded from scoring. Raw uses the question alone. Legacy prepends the preceding question below the old content-token threshold. Resolved uses the topic question and the top predicted passage as a stand-in for a citation. No gold answer, filename or page enters search. Only the resolver varies. Most follow-ups refer to the same page, so this measures a narrow form of continuity.

| Mode | Split | Scored | Hit@3 | Command |
|---|---|---:|---:|---|
| [raw](results/followups-raw-dev.json) | dev | 8 | 37.50% | `.venv/bin/python -m src.rag eval --followups raw --split dev --label followups-raw-dev` |
| [legacy](results/followups-legacy-dev.json) | dev | 8 | 75.00% | `.venv/bin/python -m src.rag eval --followups legacy --split dev --label followups-legacy-dev` |
| [resolved](results/followups-resolved-dev.json) | dev | 8 | 100.00% | `.venv/bin/python -m src.rag eval --followups resolved --split dev --label followups-resolved-dev` |
| [raw](results/followups-raw-heldout.json) | heldout | 8 | 37.50% | `.venv/bin/python -m src.rag eval --followups raw --split heldout --label followups-raw-heldout` |
| [legacy](results/followups-legacy-heldout.json) | heldout | 8 | 62.50% | `.venv/bin/python -m src.rag eval --followups legacy --split heldout --label followups-legacy-heldout` |
| [resolved](results/followups-resolved-heldout.json) | heldout | 8 | 100.00% | `.venv/bin/python -m src.rag eval --followups resolved --split heldout --label followups-resolved-heldout` |

### Agent evidence check

The standalone ranking above excludes follow-on lookups. On dev the agent retained both gold pages as anchors for each multi-hop item, including after prompt fitting. This checks page coverage only. The extra retrieval can still introduce irrelevant passages. The bounded search and fake writer are exercised by `.venv/bin/python -m unittest tests.test_rag_agent`.

```bash
.venv/bin/python - <<'PY'
from pathlib import Path
from src.rag import engine
from src.rag.agent import gather
from src.rag.options import Options
from src.rag.draft import fit_prompt
from src.rag.evaluation import load_cases,page_ranks
import tempfile
with tempfile.TemporaryDirectory() as cache:
    engine.INDEX_DIR = Path(cache)
    for case in load_cases(Path("eval/nasa_v1.jsonl"), "dev"):
        if case.type != "multi-hop": continue
        steps = []
        result = gather(case.question, Options(), steps.append)
        prompt = fit_prompt(case.question, result.readings, None, [], Options()) if result.anchors else None
        print(case.id, [s.stage for s in steps], page_ranks(case,result.anchors), [r.span for r in prompt.readings] if prompt else [])
PY
```

### Rendered pages

`time .venv/bin/python -m src.rag index --data data/raw` took 1m25.422s for 646 chunks with thumbnails. The check below counted 247 pages and 18,082,191 JPEG bytes. Earth captions on pages 68 and 83 selected pages 69 and 82 respectively. This confirms the links, without scoring a vision model. `.venv/bin/python -m unittest tests.test_rag_images tests.test_rag_index tests.test_rag_options tests.test_rag_agent` passed 19 tests.

```bash
.venv/bin/python - <<'PY'
from src.rag.engine import connect, file_chunks
from src.rag.images import page_images
from src.rag.ranking import page_key
with connect(read_only=True) as con:
    print(con.execute("SELECT count(*), sum(octet_length(jpeg)) FROM page_images").fetchone())
hits = file_chunks("data/raw/earth_at_night_508.pdf")
for page in ("68", "83"):
    anchor = next(h for h in hits if page_key(h)[1] == page)
    print(page, [(im.page, len(im.jpeg)) for im in page_images([anchor], 1)])
PY
```

### Retrieval abstention

The decision is shared by the terminal and the evaluator. It happens after page fusion, before the requested depth is sliced. The rule in `grep -A17 -n '^def should_abstain' src/rag/engine.py` declines empty candidate lists or a score below 0.60. Score = 0.8 × best cosine + 0.2 × best query term coverage over the leading three distinct results. Each maximum is independent. Coverage excludes index headers and short or common words. Required identifier matches bypass the threshold. This is a heuristic for the current embedder. A strong topic match can still lack the requested fact.

Selection used only the original dev questions. The command below was run on the terminal commit before adding the threshold. The weakest best cosine was 0.6917 and the lowest best term coverage was 0.2222. The weights favor semantics with a small reward for overlap. The threshold leaves a margin below observed dev scores. No unanswerable examples were available to optimize a precision/recall tradeoff. The independent hard set was never opened.

```bash
.venv/bin/python - <<'PY'
from pathlib import Path
from src.rag import engine
from src.rag.ranking import terms
from src.rag.evaluation import load_cases
import tempfile
def signals(q,hits):
    words = {w for w in terms(q) if len(w)>=4 and w not in engine._STOP}
    overlap = [len(words.intersection(terms(h.chunk_text.partition("\n")[2] or h.chunk_text)))/max(1,len(words)) for h in hits]
    return max(h.similarity for h in hits), max(overlap)
with tempfile.TemporaryDirectory() as tmp:
    engine.INDEX_DIR = Path(tmp)
    pairs = [(*signals(c.question,engine.retrieve(c.question,k=5)[:3]), c.id) for c in load_cases(Path("eval/nasa_v1.jsonl"), "dev")]
    print("minimum cosine and lexical coverage", min(x for x,y,_ in pairs), min(y for x,y,_ in pairs))
    print("by cosine", sorted(pairs)[:7])
    print("by overlap", sorted(pairs,key=lambda p:p[1])[:7])
PY
```

An abstention returns no hits. The JSON records the decision for each query. Hit, MRR and page recall average over answerable questions with zero credit for rejected questions. Abstention precision divides correct rejections by all rejections. Recall divides correct rejections by all unanswerables. F1 is twice correct rejections divided by the sum of actual unanswerables and predicted rejections. False-abstain rate divides rejected answerable questions by all answerable questions. Undefined ratios are null. Follow-up scores measure retrieval using predicted history. A writer failing its citation checks is a different event.

After freezing the rule, `.venv/bin/python -m src.rag ask 'zzzzqqq plumbers'` displayed insufficient evidence on the NASA index. `.venv/bin/python -m src.rag check` passed on the temporary example index. Mixed, all-positive and all-negative scoring cases are covered by `.venv/bin/python -m unittest tests.test_rag_eval tests.test_rag_ranking tests.test_rag_session`.

**Frozen v1 outcome.** Neither split contains a labeled unanswerable. The [dev](results/abstention-dev.json) and [heldout](results/abstention-heldout.json) runs above each had 0 rejected out of 40 answerable items. False-abstain rate was 0% on each. Precision, recall and F1 for abstention are undefined. The heldout result was read only after accepting the rule on dev. Standalone ranking cleared all revised thresholds. Retrieval times exclude generation.

| Change | Split | Hit@1 | Hit@3 | Hit@5 | MRR@5 | Median / p95 ms | Command |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| [Final resolved follow-ups](results/followups-final.json) | dev | 62.50% | 100.00% | 100.00% | 0.8125 | 97.24 / 113.52 | `.venv/bin/python -m src.rag eval --followups resolved --split all --label followups-final` |
| [Final resolved follow-ups](results/followups-final.json) | heldout | 87.50% | 100.00% | 100.00% | 0.9375 | 99.10 / 165.23 | `.venv/bin/python -m src.rag eval --followups resolved --split all --label followups-final` |

### Final checks

- `.venv/bin/python -m unittest tests.test_investigate tests.test_reader tests.test_rag_{agent,chat,chunks,cite,draft,eval,images,index,options,ranking,session,view}` passed 196 tests.
- `.venv/bin/python -m unittest discover -s tests` ran 214 with the same 5 notebook errors documented at baseline. Four need `sqlite_vec`, one needs `textual`, and an additional background worker logged a missing `mlx` import.
- `.venv/bin/python -c "import sys,src.rag.investigate,src.rag.reader;print({'torch','sentence_transformers'} & sys.modules.keys())"` printed `set()`.
- `git diff --exit-code 2e20912 -- src/notebook eval/nasa_v1.jsonl` was clean. Compare the [real CPU smoke](../docs-review/SMOKE.md) with these retrieval-only scores before drawing conclusions about answer quality.
