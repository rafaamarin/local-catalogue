# Working agreement

This repository is one product: a local catalog of the files a person indexes.

## Surface

The catalog surface is `python -m src.rag`. `start` reuses the saved scope or initializes the starter corpus. `chat --search-only` and `/ask QUESTION` reuse the warm reader without a writer. `src/notebook` is a separate in-process UI. Do not delete catalog chat.

Do not load the notebook model while the writer server is up. Do not start a second model server. If the server does not answer, the turn says the model is unreachable. Do not launch another copy.

The writer contract and `RAG_EMBED_MODEL` are in `README.md`: `RAG_LLM_URL`, `RAG_LLM_MODEL`, the `/v1/models` lookup, and the configurable completion limit (default 1,500 tokens). The optional CPU writer profile uses 3 hits, 2,000 history characters, 4,000 evidence characters, 8,192 context tokens and 256 output tokens, with images opt-in. Individual CLI flags override environment variables, which override profiles. Keep runtime options in `src/rag/options.py` and update the README contract and tests together. Reserve output before packing context and disclose truncation. The Apple Silicon profile in `scripts/mac_writer.env` uses `mlx-community/gemma-4-12B-it-4bit` via `mlx-vlm==0.8.4` for text and images. See `docs-review/GENERATOR.md`. Keep model discovery for other servers.

## Memory

Named sessions persist in `rag_index/sessions.sqlite3`. Keep full turns separate from the configurable history window (`RAG_HISTORY_CHARS` or `--history-chars`, default 12,000 characters). Treat earlier answers as context only.

## Retrieval evaluation

Use `python -m src.rag eval --split dev` during development. Freeze changes before scoring heldout. Keep published questions, gold pages and splits fixed. Version additions in a new set. Keep local PDF files and `rag_index/` out of git.

## Rules

- Importing `src.rag.investigate` or `src.rag.reader` must not load `sentence_transformers` or `torch`.
- After a change, run `.venv/bin/python -m unittest` on the module you touched. Neighborhood tests build hits by hand and do not open the index.
- Keep `data/`, `notes/`, `notebooks/`, and `docs/` out of git.
- Do not give medical advice. A quoted figure must come from the retrieved text.
