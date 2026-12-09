# Project rules — local catalog

One product: a local catalog. The surface is `python -m src.rag`. `src/notebook` is a separate in-process UI. Do not delete catalog chat.

Do not load the notebook model while the writer server is up. Do not start a second model server. The writer contract is in `README.md` (`RAG_LLM_URL`, `RAG_LLM_MODEL`, `/v1/models`, `max_tokens` 512).

Chat memory is four turns and 4000 characters, lost on exit. Leave those constants until a real session says otherwise.

- Importing `src.rag.investigate` or `src.rag.reader` must not load `sentence_transformers` or `torch`.
- After a change, run `.venv/bin/python -m unittest` on the module you touched. Neighborhood tests build hits by hand and do not open the index.
- Keep `data/`, `notes/`, `notebooks/`, and `docs/` out of git.
- Do not give medical advice. A quoted figure must come from the retrieved text.
