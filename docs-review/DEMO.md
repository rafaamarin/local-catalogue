# Terminal demo: before and after the fix plan

Run on 2026-12-14 on the review box (8-thread Intel Xeon CPU, no GPU), with the 3 NASA PDFs in `data/raw/`.
Env: `RAG_EMBED_MODEL=google/embeddinggemma-2 HF_HUB_OFFLINE=1 PYTHONHASHSEED=42 OMP_NUM_THREADS=8`.
Writer: `Qwen/Qwen2.5-1.5B-Instruct` in fp32 on CPU, behind a local OpenAI-compatible server (`scripts/smoke_writer.py` handler).
Before = `769b579`, after = `23fd484`, after2 = `0ff1138` (two writer bugs fixed). These are a handful of questions, not a measurement of answer quality.

## Findings

| Finding | Before | After |
|---|---|---|
| False "Low confidence" on the numeric reaction-wheel question with the right page | shown | fixed |
| Cite instruction in the question pollutes retrieval | read hubblefocusgalaxies p.4-6 | fixed: reads fact sheet p.2, cited [1] |
| Correct uncited writer answers discarded | 0/6 drafts shown | partial: shown as "Uncited draft" in most turns |
| Follow-ups retrieve unrelated passages | frequent | mixed: fixed in the `bus` session, still failing in the `cited` session |
| Resumed session follow-up | wrong | fixed ("340 miles above Earth [1]") |
| Comparison Michael vs Puerto Rico blackout | Puerto Rico sentence dropped | partial: shown uncited, p.136 still not read (FIX_PLAN D2 deferred) |

## Timings (wall clock, CPU)

| Case | Before | After |
|---|---|---|
| `ask`, new process, question already in the query cache | 6.9-7.4 s | 0.47-0.53 s |
| `ask`, new process, never-asked question | ~7 s | 7.84-8.06 s |
| `chat --search-only` startup to prompt | n/a | 0.33-0.45 s |
| `/ask` inside that process | n/a | 75-103 ms first, 14-19 ms after |
| `index` | 101 s | 113 s |
| `draft`, default k | 60.5 s | 36.0 s |

## Fixed after the demo (after2, `0ff1138`)

PNGs and logs: `/workspace/forja-demo/after2/` (not committed; same commands as the after run, new session names).

| Bug | Cause | Fix | After2 evidence |
|---|---|---|---|
| `/thread` showed an empty `Answer:` for uncited drafts and excerpts | `earlier_block` in `src/rag/draft.py` blanked the answer for every reply kind except cited. The SQLite row already held the text. | `e15287a`: keep the shown answer for every kind and gate only the citation ids. `src/rag/__main__.py` now persists the same text, notices included, that it displays. Old rows with an empty answer show `[No answer recorded]`, with no migration. | `09-chat-uncited-resumed`, `14-chat-cited-resumed`: `/thread`, `/last` and `/history` agree after a restart. |
| Correct sentence "four reaction wheels, each weighing 100 pounds" rejected | `_quantities` read "four 100-pound reaction wheels" as the count "four reaction" and dropped "four" before the digit. | `0ff1138`: scan each number on its own and bind a count to its plural noun across one hyphenated measurement. The measured quantity still needs the same number and unit. | `07-draft-small`: shown as "Uncited draft" instead of "Closest excerpt". |

Invented figures are still rejected: 11,000 people, 11.5 tons, 546 km, six or 100 reaction wheels, 200 pounds, and a count moved onto another noun. These cases are in the regression tests.

## Open bugs after the demo

1. Follow-ups like "How many of them are there?" in the `cited` session still read unrelated pages (hubblefocusgalaxies p.6-8). The writer's answer is then correctly not accepted against that evidence and the turn falls back to "Closest excerpt".
2. "Missing attribute evidence" is shown on a correctly answered, cited turn.
3. The comparison still misses the Puerto Rico blackout page (p.136).
4. "Selected evidence clipped to fit the configured budget" appears on almost every chat turn.
5. Cold start for a never-asked question stays near 8 s because each process loads the embedder.
