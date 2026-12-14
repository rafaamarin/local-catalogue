# Terminal catalog review

Reviewed at `1353d9c` with `git rev-parse --short HEAD`. Source references below are relative to `src/rag/` at that revision. Reproduce line numbers with `cat -n src/rag/__main__.py`, `cat -n src/rag/engine.py`, `cat -n src/rag/draft.py` and the same command for each cited file. The probes at the end exercise the original code without a writer.

## What limits a conversation

**Answer length.** `__main__.py:94-123` hard-codes `max_tokens=512` on the completion, disables thinking, and takes only message content. A length stop with partial content passes silently. Both prompts also ask for a short paragraph (`draft.py:17-34`). The client does not know the server's actual context size. There is no corresponding 512-token retrieval limit.

**Evidence length.** Chat requests eight hits. `draft` defaults to the same depth and takes `-k` (`__main__.py:307-330,417-423,547-562`). A support filter runs before packing (`draft.py:331-349`). Up to four anchors are ranked weakest first and clipped to 1,400 characters for packing. Reloading the source can restore their full bodies. Each anchor independently gets up to 6,000 body characters from its page, the previous page, then the next, with the anchor first. Joined separators, headers, history and the repeated question cost extra. Overlapping neighborhoods repeat evidence, and a failed file load silently leaves the clipped anchor. There is no total token budget (`draft.py:14-15,45-47,69-138,185-198,256-271,291-295,368-380`, `engine.py:604-628`). The terminal answer panel independently shows at most two supporting quotes of up to 360 characters each (`view.py:43-59,144-157`, `engine.py:931-952`).

**Memory.** `Recall` lives inside a single chat process. Every append replaces history with the fitted window, including failure messages. The window drops oldest question/answer pairs beyond four or while the entire formatted block exceeds 4,000 characters. It counts labels, questions and citation IDs. For one oversized turn it trims only the answer, so a long question can still exceed the budget (`__main__.py:89-91,126-130,231-241,342-350`, `draft.py:45-48,210-253`). The probe retained four, two and one turns for 100, 1,500 and 2,100 character answers respectively. This explains how two can survive without a fixed two-turn limit. The owner's actual prior transcript is unavailable.

**Search memory is even shorter.** Below four distinct content tokens the search string combines only the previous question and the current one. Longer questions search alone. Support is checked with the original follow-up, which can lose its referent. The writer sees earlier turns only after support passes. Prior citation IDs are displayed but never used to retrieve the corresponding evidence (`__main__.py:133-156,307-330`, `engine.py:41,729-738,900-928`, `draft.py:210-219,256-271`). The disk query cache contains question text and vectors, no answers or session boundaries (`engine.py:518-519,543-596`).

## From input file to answer

| Stage | Evidence and consequence |
| --- | --- |
| CLI and control flow | `__init__.py:3-14` loads the engine lazily. `__main__.py:246-255,307-351,371-393,460-468,535-572` separates extractive ask, catalog chat/draft and findings filters. Chat makes one search then one completion if supported, with no planning, second search or verification loop. `investigate.py:63-92` and `reader.py:18-37` are independent CSV paths. Keep that import boundary. |
| PDF coverage | `engine.py:39,207-234,318-355` uses PyMuPDF plain text only. Pages below 40 stripped characters are logged and dropped. No rendering, OCR, image extraction or visual embedding occurs. Captions work if present as text. The probe found image resources on 152 of 200 Earth pages. The skipped pages with image resources were 2, 9, 16, 17, 95, 135 and 196–199. Resource presence alone does not prove a visible figure. Neither the index nor writer receives pixels (`engine.py:402-417,678-685`, `__main__.py:94-105`). |
| Chunk identity and layout | `chunks.py:15-17,40-83,94-161` splits a page on guessed headings and whitespace tables. Prose windows use 1,400 characters with 180 overlap. Tables can exceed this, consecutive headings can disappear and column order inherits extraction order. `engine.py:145-148,227-231` adds source and locator to the embedded body and hashes those fields alone. Rechunking can reassign IDs. Score the physical PDF page and file, including contact windows. |
| Embedding | `engine.py:27-31,379-427,476-509` picks the lexicographically last cached snapshot, loads a CPU float32 text tower, applies different query/document prefixes, truncates at 8,192 tokens, mean-pools with a mask and normalizes to 768 dimensions. A snapshot change under the same model name passes the index check (`engine.py:644-654`). |
| Index durability | `engine.py:657-725` embeds everything in memory, drops the live table, inserts, probes and separately writes a manifest. An interrupted rebuild can leave a partial database with an old manifest. Reuse checks count and model metadata, without hashing input bytes. Search checks model and dimension only (`engine.py:861-866`). |
| Cache reliability | `engine.py:426-427,543-596` reads and rewrites a JSON dictionary on misses and calls `dict.popitem(last=False)` above 128 entries. Probe query 129 raises `TypeError` before the cache can shrink. A repeat run can skip embedding entirely. Use a fresh isolated cache for timing. |
| Ranking | `engine.py:741-777,803-843,861-897` scans DuckDB by exact cosine. The literal and name searches use case-sensitive substring filters, then the union is sorted by cosine again. Pins can extend the result beyond k without promoting weaker lexical matches into the top k. Multiple chunks from the same page consume ranks. `engine.py:900-928` imposes further identifier, name, overlap and similarity gates downstream. Raw page hits measure only the retrieval stage. |
| Grounding | `draft.py:26-34,311-322,390-407` asks a health-specific prompt even for astronomy, strips tags and checks numeric substrings against pooled evidence. The probe accepts “7 years [9]” from “17 years”. It cannot validate entailment, attribution or citation range. `__main__.py:144-156` silently skips invalid tags when storing references. |
| Terminal UX | `chat.py:15-45,93-137,224-250` offers help, thread inspection and opening a trace. Help overlooks query expansion. The progress line precedes a blocking call, so the “Read” lines arrive with the final answer (`__main__.py:325-351`). `/open` invokes `open` unconditionally. `/index` uses the default data directory even after a narrower build (`__main__.py:171-178,220-227`, `engine.py:664-665`). |
| Test boundary | `tests/test_rag_draft.py:238-436,469-484,690-785` covers requests, neighborhoods and window limits. `tests/test_rag_index.py:101-121,143-162` covers stale models and cache hits but stops before eviction. `check.py:15-42` checks a single example and redirects only database and manifest paths. There was no multi-PDF ranking benchmark. |

## Priorities by impact and effort

Ordered by expected benefit relative to cost. Test changes on dev only.

| Priority | Impact | Effort | Next experiment and success signal |
| --- | --- | --- | --- |
| First | High | Low | Fix cache eviction, isolate measurements and test retention across capacity. Eliminate repeat-query crashes and separate cold from warm latency. |
| Second | High | Low to medium | Record index fingerprints and publish validated rebuilds atomically. Reuse the indexed scope. A simulated interrupted rebuild should preserve prior search results. |
| Third | High | Medium | Test page diversity, lexical fusion and layout-aware captions separately against cosine. Track hit@1, hit@5, MRR and page recall on multi-hop questions. |
| Fourth | High | Medium | Persist full local sessions separately from a configurable prompt window. Resolve follow-ups against cited sources. Check restart continuity and follow-up page hits. |
| Fifth | High | Medium | Deduplicate evidence, budget input and output tokens jointly, and verify numeric boundaries per citation. Track evidence coverage, overflow and invalid citations when a writer is available. |
| Sixth | High | High | Link page images to captions, add visual-only evaluation and bounded follow-up searches for missing evidence. Measure visual recall and multi-page completeness before making claims about reasoning. |
| Seventh | Medium | Low | Show retrieval and writing progress separately, disclose truncation and use platform-aware file opening. Exercise these states in terminal tests. |

## Reproduction

Run from the repository root with the NASA PDFs in place. The synthetic cache probe stubs only embedding.

```bash
git rev-parse --short HEAD
.venv/bin/python - <<'PY'
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import pymupdf
from src.rag import engine
from src.rag.__main__ import Recall, _remember, _search_query
from src.rag.draft import earlier_block, guard_text
for size in (100, 1500, 2100):
    r = Recall()
    for i in range(1, 6):
        _remember(r, f"question {i}", "x" * size, ())
    print(size, len(r.turns), len(earlier_block(r.turns)), _search_query("why?", r))
print(guard_text("It took 7 years [9].", "17 years", "en"))
with TemporaryDirectory() as d, patch.object(engine, "embed_texts", return_value=[[0.] * engine.EMBED_DIM]):
    for i in range(1, 131):
        try:
            engine.cached_query_vector(str(i), Path(d) / "cache.json")
        except TypeError as exc:
            print(i, exc)
            break
for path in sorted(Path("data/raw").glob("*.pdf")):
    with pymupdf.open(path) as pdf:
        images = {p.number + 1 for p in pdf if p.get_images()}
        chunks, empty = engine.chunk_pdf(path, str(path))
        print(path.name, len(pdf), len(images), len(chunks), [p["page"] for p in empty if p["page"] in images])
PY
```

Before changes, `.venv/bin/python -m unittest tests.test_investigate tests.test_reader tests.test_rag_{chat,chunks,cite,draft,index,view}` passed 162 tests. `.venv/bin/python -m unittest discover -s tests` ran 180 with five errors. Missing notebook extras were `sqlite_vec` and `textual`, plus an `mlx` import exception in a worker (`pyproject.toml:19-26`, `src/notebook/schema.py:54-60`, `tests/test_notebook_launch.py:12`, `tests/test_notebook.py:305-336`, `src/notebook/runtime.py:18-26`).
