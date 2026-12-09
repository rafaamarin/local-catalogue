# Working agreement

This repository is one product: a local catalog of the files a person indexes.

## Surface

The catalog surface is `python -m src.rag`. `src/notebook` is a separate in-process UI. Do not delete catalog chat.

Do not load the notebook model while the writer server is up. Do not start a second model server. If the server does not answer, the turn says the model is unreachable. Do not launch another copy.

The writer contract and `RAG_EMBED_MODEL` are in `README.md`: `RAG_LLM_URL`, `RAG_LLM_MODEL`, the `/v1/models` lookup, and `max_tokens` 512. On Apple Silicon the writer we use is `mlx-lm`.

## Memory

A chat session keeps four turns. The block fits in 4000 characters and is lost when the process exits. Leave those constants until a real session says otherwise.

## Rules

- Importing `src.rag.investigate` or `src.rag.reader` must not load `sentence_transformers` or `torch`.
- After a change, run `.venv/bin/python -m unittest` on the module you touched. Neighborhood tests build hits by hand and do not open the index.
- Keep `data/`, `notes/`, `notebooks/`, and `docs/` out of git.
- Do not give medical advice. A quoted figure must come from the retrieved text.
