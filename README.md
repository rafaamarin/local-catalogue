# local-catalogue

![local-catalogue banner](assets/banner.jpg)

A local catalog you ask from the terminal. Your files stay on your machine. Search finds the passages that match a question. A local language model then writes a short cited paragraph from those pages.

This repository is the skeleton: the indexer, the search index, and the chat loop. You bring the documents and you start the writer server. The recommended embedding model is `google/embeddinggemma-2`. The recommended writer is MedGemma 2, `google/medgemma-2-E4B-it`.

Licensed under the MIT License. See [LICENSE](LICENSE).

## Screens

One command, local PDFs, cited answers. [Watch the 22s demo](assets/demo.mp4).

<video src="assets/demo.mp4" controls muted playsinline width="720"></video>

`ask` returns the retrieved passages only. No writer call.

![ask retrieval](assets/ask-retrieval.jpg)

`draft` and `chat` write a short paragraph from those pages, with citations.

![chat cited answer](assets/chat-cited-answer.jpg)

Chat shows which pages it is reading while it works, then the explanation and the quotes.

![chat hubble launch](assets/chat-hubble-launch.jpg)

`draft` keeps the answer tight: retrieved text, page locators, and a score.

![draft earth at night](assets/draft-earth-at-night.jpg)

Traces list the ranked hits with path, page, and cosine score so you can open the source.

![traces ranked hits](assets/traces-ranked-hits.jpg)

## Contract

| Knob | Meaning |
| --- | --- |
| `RAG_EMBED_MODEL` | Text embedding id. Recommended: `google/embeddinggemma-2`. |
| `RAG_LLM_URL` | Completion URL. Default `http://127.0.0.1:8080/v1/chat/completions`. |
| `RAG_LLM_MODEL` | The `model` field. The same string the server was started with. Recommended: `google/medgemma-2-E4B-it`. |

`ask` quotes retrieved text and does not call the writer. `draft` and `chat` normally send one completion request per supported question. You start the server. `python -m src.rag serve` does not start one.

When `RAG_LLM_MODEL` is unset, the client reads `GET /v1/models`. One id marked loaded wins. If none are marked loaded and the list has one id, that id is sent. An empty list tells you to set `RAG_LLM_MODEL`. Otherwise the client raises and does not POST. Each writer request is one system message, one user message, a configurable output limit of 1,500 tokens by default (`max_tokens`), and `chat_template_kwargs.enable_thinking` false so MedGemma 2 does not burn the budget on hidden reasoning.

## Prerequisites

Python 3.12 and [uv](https://docs.astral.sh/uv/). `RAG_EMBED_MODEL` is required for `index`, `eval`, `ask`, `draft`, and `chat` — there is no default.

The first `index` downloads the embedding model into `~/.cache/huggingface`. You need network once, Hub access for that id (account, license accept, and `hf auth login` when the repo is gated), and disk for the cache.

`ask` needs only the embed model and an index. `draft` and `chat` also need a writer you install and start yourself: Ollama, llama.cpp, or vLLM on Windows/Linux; on Apple Silicon, `uv sync --extra notebook` and `mlx-lm` with enough unified memory for MedGemma 2 E4B.

The indexer reads PDF, CSV, TSV, Parquet, Excel, Markdown, text, and JSON. `data/` and `rag_index/` are gitignored. A fresh clone has no index until you run `index`.

`data-example/` is the committed starter corpus. Index it first. The Screens demo uses a larger local NASA set under `data/raw/` that is not in git: `hst_overview_fact_sheet.pdf`, `hubblefocusgalaxies.pdf`, and `earth_at_night_508.pdf`. Drop those into `data/raw/` yourself when you want the same PDF walkthrough.

```bash
git clone https://github.com/rafaamarin/local-catalogue.git
cd local-catalogue
```

## Windows

`uv sync` installs the catalog. The writer is Ollama, llama.cpp, or vLLM. `mlx-lm` does not run here. `./local-catalogue` is a bash script; use `python -m src.rag`.

```powershell
uv sync
$env:RAG_EMBED_MODEL = "google/embeddinggemma-2"
.venv\Scripts\python -m src.rag index --data data-example
.venv\Scripts\python -m src.rag ask "What figure is in the sample note?"
$env:RAG_LLM_URL = "http://127.0.0.1:11434/v1/chat/completions"
$env:RAG_LLM_MODEL = "google/medgemma-2-E4B-it"
.venv\Scripts\python -m src.rag draft "What figure is in the sample note?"
```

In cmd, `set RAG_EMBED_MODEL=google/embeddinggemma-2`.

## macOS

`uv sync` installs the catalog. On Apple Silicon the writer we use is `mlx-lm`. The `notebook` extra installs `mlx-lm` and the in-process UI. That extra is Apple Silicon only.

```bash
uv sync
export RAG_EMBED_MODEL=google/embeddinggemma-2
.venv/bin/python -m src.rag index --data data-example
.venv/bin/python -m src.rag ask "What figure is in the sample note?"
```

```bash
uv sync --extra notebook
.venv/bin/python -m mlx_lm.server --host 127.0.0.1 --port 8080 --model google/medgemma-2-E4B-it
```

```bash
export RAG_LLM_MODEL=google/medgemma-2-E4B-it
.venv/bin/python -m src.rag draft "What figure is in the sample note?"
.venv/bin/python -m src.rag chat
```

`./local-catalogue` prints the how-to, then opens chat. `python -m src.notebook` needs `NOTEBOOK_LLM_MODEL` set to a local folder of MedGemma 2 (`google/medgemma-2-E4B-it` on disk) and `NOTEBOOK_EMBED_MODEL` set to `google/embeddinggemma-2`. The catalog client does not read those variables.

## Linux

Same catalog commands as macOS. The writer is Ollama, llama.cpp, or vLLM. `mlx-lm` is Apple Silicon only, so skip `--extra notebook`.

```bash
uv sync
export RAG_EMBED_MODEL=google/embeddinggemma-2
.venv/bin/python -m src.rag index --data data-example
.venv/bin/python -m src.rag ask "What figure is in the sample note?"
export RAG_LLM_URL=http://127.0.0.1:11434/v1/chat/completions
export RAG_LLM_MODEL=google/medgemma-2-E4B-it
.venv/bin/python -m src.rag draft "What figure is in the sample note?"
```

Ollama listens on port 11434. `RAG_LLM_MODEL` is the tag you started the server with. The writer we recommend is MedGemma 2, `google/medgemma-2-E4B-it`. llama.cpp and vLLM usually listen on 8080 and 8000 and take that Hugging Face id. Set `RAG_LLM_URL` to that server's `/v1/chat/completions`.

## How a question is answered

1. Split. Files become chunks with a path and a locator (`p. 12`, `rows:40-51`, `lines:1-12`).
2. Embed. Recommended id: `google/embeddinggemma-2`. `RAG_EMBED_MODEL` runs through `transformers` on CPU, float32, text tower only, 768 numbers. Questions use the question-answering prefix (`task: question answering | query: `). Pages use the document prefix (`title: none | text: `). A snapshot already in the Hugging Face cache is used. Otherwise the first index downloads it.
3. Search. Reciprocal rank fusion combines DuckDB cosine and in-process BM25 rankings over distinct pages. Whole names can break close ties. Trace scores are cosine similarities.
4. Read. For each hit, the tool considers that page and its neighbors within the shared evidence budget.
5. Write. Those pages go to the local server. On Apple Silicon that server is `mlx-lm` started with `google/medgemma-2-E4B-it`. On Windows and Linux it is Ollama, llama.cpp, or vLLM started with that same model. A number guard drops any sentence whose figures are missing from the pages.

Rebuild the index when files or the embedding model change. Each rebuild validates the staged database and checks the input hashes before replacing the live database. Its embedded manifest is authoritative. The JSON copy is for inspection.

## Runtime budgets

CLI flags take precedence over environment variables. Set the context limit to match the running writer. Check `.venv/bin/python -m src.rag chat --help` for the effective interface.

| Flag | Environment | Default | Applies to |
| --- | --- | ---: | --- |
| `--k` or `-k` | `RAG_K` | 8 | Retrieved candidates for ask, draft and chat |
| `--history-chars` | `RAG_HISTORY_CHARS` | 12000 | Recent conversation characters for chat |
| `--evidence-chars` | `RAG_EVIDENCE_CHARS` | 24000 | Shared catalog evidence characters |
| `--context-tokens` | `RAG_CONTEXT_TOKENS` | 32768 | Total writer context |
| `--max-tokens` | `RAG_MAX_TOKENS` | 1500 | Reserved answer tokens |
| `--images` | `RAG_IMAGES` | 0 | Maximum rendered pages for draft and chat |

The client reserves the output and 128 template tokens, then counts each UTF-8 byte of message text as one token. This conservative estimate for byte-level tokenizers can leave room unused. Actual tokenization and template size depend on the server. Oversized questions fail locally. The terminal discloses clipped catalog input and writer length stops. The numeric guard sees only supplied evidence. Structured findings notes remain whole or fail the combined budget check.

## PDF images

Rebuild with `index` to store page thumbnails alongside text inside the local database. Search still uses text, including captions. Pages containing only pixels need nearby searchable text. The client selects the cited page or a likely facing picture based on layout and caption cues.

For a trusted multimodal writer, try `python -m src.rag draft --images 1 "What does this photograph show?"` with a subject from your catalog. Only opt-in requests send page JPEGs to the configured endpoint as OpenAI `image_url` parts. The client estimates 1,024 extra tokens per image. Check your server's actual image cost. If a writer rejects the format with HTTP 400, 415 or 422, the client retries once with the same text and discloses the fallback. Other failures are reported.

## Local sessions

Run `python -m src.rag chat --session research` to start or resume a named conversation. Without a name, chat prints a new ID. Use `/sessions` to list IDs and counts, `/new [NAME]` to start another, `/thread` to inspect the current prompt window and `/help` for other commands.

Full questions, responses, citation IDs and short source excerpts persist as local plaintext in `rag_index/sessions.sqlite3`. Keep that directory private. A separate 12,000-character window selects recent turns for the writer. Set `RAG_HISTORY_CHARS` or `--history-chars` to adjust it. Zero excludes history from the prompt and resolution, while keeping the transcript on disk. Follow-ups reuse the topic question and an excerpt from the latest cited source. Earlier answers cannot supply numeric evidence.

`check` indexes `data-example/` in a temporary directory. `investigate` and `read` filter a findings table under `data/processed/`. That table is not in the clone.


## Evaluate retrieval

With the NASA files above in `data/raw/`, run from the repository root. Indexing replaces the current catalog. Evaluation uses a temporary query cache and needs no writer.

```bash
export RAG_EMBED_MODEL=google/embeddinggemma-2
.venv/bin/python -m src.rag index --data data/raw
.venv/bin/python -m src.rag eval --set eval/nasa_v1.jsonl --split dev --k 5
```

The defaults are the NASA set, `dev` and a cutoff of five. Use `--label` to name the report in `eval/results/`. The CLI always reports hit@1, hit@3 and hit@5. It also reports hit rate, mean reciprocal rank and mean page recall at the requested cutoff. Use `--split heldout` or `--split all` only for frozen comparisons. See [the baseline and dataset contract](eval/RESULTS.md) and [the architecture review](docs-review/DIAGNOSIS.md).
