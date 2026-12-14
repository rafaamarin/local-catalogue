# Terminal demo: before and after the fix plan

Run on 2026-12-14 on the review box (8-thread Intel Xeon CPU, no GPU), with the 3 NASA PDFs in `data/raw/`.
Env: `RAG_EMBED_MODEL=google/embeddinggemma-2 HF_HUB_OFFLINE=1 PYTHONHASHSEED=42 OMP_NUM_THREADS=8`.
Writer: `Qwen/Qwen2.5-1.5B-Instruct` in fp32 on CPU, behind a local OpenAI-compatible server (`scripts/smoke_writer.py` handler).
Before = `769b579`, after = `23fd484`. These are a handful of questions, not a measurement of answer quality.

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

## Open bugs found in the after run

1. `_catalog_sentence_ok` rejects "Hubble uses four reaction wheels, each weighing 100 pounds." because the quantity `('4', 'reaction')` is not literal in the sources (inferred, not isolated further).
2. Follow-ups like "How many of them are there?" in the `cited` session read unrelated pages; the writer's correct cited answer is replaced by "Closest excerpt", and `/thread` stores those turns with an empty `Answer:`.
3. "Missing attribute evidence" is shown on a correctly answered, cited turn.
4. The comparison still misses the Puerto Rico blackout page (p.136).
5. "Selected evidence clipped to fit the configured budget" appears on almost every chat turn.
6. Cold start for a never-asked question stays near 8 s because each process loads the embedder.
