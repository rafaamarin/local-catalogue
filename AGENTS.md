# Working agreement

This repository is one product: a local catalog of the files a person indexes.

## Surface

The catalog surface is `python -m src.rag`. `src/notebook` is a separate in-process UI. Do not delete catalog chat.

Do not load the notebook model while the writer server is up. Do not start a second model server. If the server does not answer, the turn says the model is unreachable. Do not launch another copy.

The writer contract and `RAG_EMBED_MODEL` are in `README.md`: `RAG_LLM_URL`, `RAG_LLM_MODEL`, the `/v1/models` lookup, and the current 512-token completion default. The owner has approved making the output and context budgets configurable. Update the contract and request tests together when implementing them. On Apple Silicon the writer we use is `mlx-lm`.

## Memory

The baseline chat window keeps up to four turns, targets 4,000 characters and is lost on exit. The owner has approved persistent sessions and a configurable prompt window. Keep stored history separate from the window sent to the writer. Update README and tests alongside runtime changes.

## Retrieval evaluation

Use `python -m src.rag eval --split dev` during development. Freeze changes before scoring heldout. Keep published questions, gold pages and splits fixed. Version additions in a new set. Keep local PDF files and `rag_index/` out of git.

## Rules

- Importing `src.rag.investigate` or `src.rag.reader` must not load `sentence_transformers` or `torch`.
- After a change, run `.venv/bin/python -m unittest` on the module you touched. Neighborhood tests build hits by hand and do not open the index.
- Keep `data/`, `notes/`, `notebooks/`, and `docs/` out of git.
- Do not give medical advice. A quoted figure must come from the retrieved text.
