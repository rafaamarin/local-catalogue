# local-catalogue

A local catalog you ask from the terminal. Your files stay on your machine. Search finds the passages that match a question. A local language model then writes a short cited paragraph from those pages.

This repository is the skeleton: the indexer, the search index, and the chat loop. You bring the documents and the writer model.

Licensed under the MIT License. See [LICENSE](LICENSE).

## Contract

| Knob | Meaning |
| --- | --- |
| `RAG_EMBED_MODEL` | Text embedding id. Example: `org/your-embedding-model`. |
| `RAG_LLM_URL` | Completion URL. Default `http://127.0.0.1:8080/v1/chat/completions`. |
| `RAG_LLM_MODEL` | The `model` field. The same string the server was started with. Example: `your-writer-model`. |

`ask` quotes retrieved text and does not call the writer. `draft` and `chat` send one HTTP request per question. You start the server. `python -m src.rag serve` does not start one.

When `RAG_LLM_MODEL` is unset, the client reads `GET /v1/models`. One id marked loaded wins. If none are marked loaded and the list has one id, that id is sent. Otherwise the client raises and does not POST. Each writer request is one system message, one user message, and `max_tokens` 512.

You need Python 3.12 and [uv](https://docs.astral.sh/uv/). The indexer reads PDF, CSV, TSV, Parquet, Excel, Markdown, text, and JSON. `data/` and `rag_index/` are gitignored. A fresh clone has no index until you run `index`.

```bash
git clone https://github.com/rafaamarin/local-catalogue.git
cd local-catalogue
```

## Windows

`uv sync` installs the catalog. The writer is Ollama, llama.cpp, or vLLM. `mlx-lm` does not run here. `./local-catalogue` is a bash script; use `python -m src.rag`.

```powershell
uv sync
$env:RAG_EMBED_MODEL = "org/your-embedding-model"
.venv\Scripts\python -m src.rag index --data examples
.venv\Scripts\python -m src.rag ask "What figure is in the sample note?"
$env:RAG_LLM_URL = "http://127.0.0.1:11434/v1/chat/completions"
$env:RAG_LLM_MODEL = "your-writer-model"
.venv\Scripts\python -m src.rag draft "What figure is in the sample note?"
```

In cmd, `set RAG_EMBED_MODEL=org/your-embedding-model`.

## macOS

`uv sync` installs the catalog. On Apple Silicon the writer we use is `mlx-lm`. The `notebook` extra installs `mlx-lm` and the in-process UI. That extra is Apple Silicon only.

```bash
uv sync
export RAG_EMBED_MODEL=org/your-embedding-model
.venv/bin/python -m src.rag index --data examples
.venv/bin/python -m src.rag ask "What figure is in the sample note?"
```

```bash
uv sync --extra notebook
.venv/bin/python -m mlx_lm.server --host 127.0.0.1 --port 8080 --model your-writer-model
```

```bash
export RAG_LLM_MODEL=your-writer-model
.venv/bin/python -m src.rag draft "What figure is in the sample note?"
.venv/bin/python -m src.rag chat
```

`./local-catalogue` prints the how-to, then opens chat. `python -m src.notebook` needs `NOTEBOOK_LLM_MODEL` set to a local folder and `NOTEBOOK_EMBED_MODEL` set to an embedding id. The catalog client does not read those variables.

## Linux

Same catalog commands as macOS. The writer is Ollama, llama.cpp, or vLLM. `mlx-lm` is Apple Silicon only, so skip `--extra notebook`.

```bash
uv sync
export RAG_EMBED_MODEL=org/your-embedding-model
.venv/bin/python -m src.rag index --data examples
.venv/bin/python -m src.rag ask "What figure is in the sample note?"
export RAG_LLM_URL=http://127.0.0.1:11434/v1/chat/completions
export RAG_LLM_MODEL=your-writer-model
.venv/bin/python -m src.rag draft "What figure is in the sample note?"
```

Ollama listens on port 11434 and the model value is the tag you pass as `your-writer-model`. llama.cpp and vLLM usually listen on 8080 and 8000. Set `RAG_LLM_URL` to that server's `/v1/chat/completions`.

## How a question is answered

1. Split. Files become chunks with a path and a locator (`p. 12`, `rows:40-51`, `lines:1-12`).
2. Embed. `RAG_EMBED_MODEL` runs through `transformers` on CPU, float32, text tower only, 768 numbers. Questions use the question-answering prefix. Pages use the document prefix. A snapshot already in the Hugging Face cache is used. Otherwise the first index downloads it.
3. Search. DuckDB ranks chunks with an exact cosine scan. A second pass keeps rare tokens from the question, such as ids, filenames, and emails.
4. Read. For each hit, the tool loads that page plus the page on either side, up to 6,000 characters.
5. Write. Those pages go to the local server. A number guard drops any sentence whose figures are missing from the pages.

Rebuild the index when the files change and when the embedding id changes. Chat keeps the last four turns, up to 4,000 characters, and loses them on exit. A short follow-up is searched with the previous question. In chat, `/help` lists `/sources`, `/open N`, `/thread`, `/index`, and `/quit`.

`check` indexes `examples/` in a temporary directory. `investigate` and `read` filter a findings table under `data/processed/`. That table is not in the clone.
