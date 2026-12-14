# local-catalogue

![local-catalogue banner](assets/banner.jpg)

A local catalog you ask from the terminal. Your files stay on your machine. Search finds the passages that match a question. A local writer answers with citations.

Bring your documents and run a local writer. The recommended embedding model is `google/embeddinggemma-2`. The Mac writer defaults to `mlx-community/gemma-4-12B-it-4bit` via `mlx-vlm`.

Licensed under the MIT License. See [LICENSE](LICENSE).

## Screens

One command, local PDFs, cited answers. [Watch the 22s demo](assets/demo.mp4).

<video src="assets/demo.mp4" controls muted playsinline width="720"></video>

`ask` returns the retrieved passages only. No writer call.

![ask retrieval](assets/ask-retrieval.jpg)

`draft` and `chat` write a short paragraph from those pages, with citations.

![chat cited answer](assets/chat-cited-answer.jpg)

Chat shows live steps, numbered pages and the explanation. Use `/open N` for the exact passage. The screenshots show an earlier terminal layout.

![chat hubble launch](assets/chat-hubble-launch.jpg)

`draft` uses the same search and citation checks as chat.

![draft earth at night](assets/draft-earth-at-night.jpg)

Traces list the ranked hits with path, page, and cosine score so you can open the source.

![traces ranked hits](assets/traces-ranked-hits.jpg)

## Contract

| Knob | Meaning |
| --- | --- |
| `RAG_EMBED_MODEL` | Text embedding id. Recommended: `google/embeddinggemma-2`. |
| `RAG_LLM_URL` | Completion URL. Default `http://127.0.0.1:8080/v1/chat/completions`. |
| `RAG_LLM_MODEL` | The `model` field. The same string the server was started with. The Mac profile selects `mlx-community/gemma-4-12B-it-4bit`. |

`ask` quotes retrieved text and does not call the writer. `draft` and `chat` normally send one completion request per supported question. You start the server. `python -m src.rag serve` does not start one.

When `RAG_LLM_MODEL` is unset, the client reads `GET /v1/models`. One id marked loaded wins. If none are marked loaded and the list has one id, that id is sent. An empty list tells you to set `RAG_LLM_MODEL`. Otherwise the client raises and does not POST. Each writer request is one system message, one user message, a configurable output limit of 1,500 tokens by default (`max_tokens`), and `chat_template_kwargs.enable_thinking` false to disable thinking on compatible templates. See the [verified server and template contract](docs-review/GENERATOR.md).

## Start from the terminal

Run `uv run python -m src.rag start` or `./local-catalogue`. On first use it indexes
`data-example/` with `google/embeddinggemma-2`. Use `--data PATH` to choose the first
catalog's scope and `RAG_EMBED_MODEL` to choose its model. Later launches reuse the
saved catalog. A changed corpus gets a rebuild message. If the writer is unreachable
or has no selected model, the same session opens in search-only mode. Run
`chat --search-only` directly for repeated retrieval, or use `/ask QUESTION` in chat.

## Prerequisites

Python 3.12 and [uv](https://docs.astral.sh/uv/). `RAG_EMBED_MODEL` is required for the standalone `index`, `eval`, `ask`, `draft`, and `chat` commands.

The first `index` downloads the embedding model into `~/.cache/huggingface`. You need network once, Hub access for that id (account, license accept, and `hf auth login` when the repo is gated), and disk for the cache.

`ask` needs only the embed model and an index. `draft` and `chat` also need a running OpenAI-compatible writer. Choose the platform instructions below.

The indexer reads PDF, CSV, TSV, Parquet, Excel, Markdown, text, and JSON. `data/` and `rag_index/` are gitignored. A fresh clone has no index until you run `index`.

`data-example/` is the committed starter corpus. Index it first. The Screens demo uses a larger local NASA set under `data/raw/` that is not in git: `hst_overview_fact_sheet.pdf`, `hubblefocusgalaxies.pdf`, and `earth_at_night_508.pdf`. Drop those into `data/raw/` yourself when you want the same PDF walkthrough.

```bash
git clone https://github.com/rafaamarin/local-catalogue.git
cd local-catalogue
```

## Windows

`uv sync` installs the catalog. Use a CPU writer such as Ollama or llama.cpp with a model already installed. `./local-catalogue` is a bash script; use `python -m src.rag`.

```powershell
uv sync
$env:RAG_EMBED_MODEL = "google/embeddinggemma-2"
.venv\Scripts\python -m src.rag index --data data-example
.venv\Scripts\python -m src.rag ask "What figure is in the sample note?"
$env:RAG_LLM_URL = "http://127.0.0.1:11434/v1/chat/completions"
# With more than one model, set RAG_LLM_MODEL to the exact local tag.
.venv\Scripts\python -m src.rag draft "What figure is in the sample note?"
```

In cmd, `set RAG_EMBED_MODEL=google/embeddinggemma-2`.

## macOS on Apple Silicon

With uv, the NASA PDFs and no running writer or notebook, run `bash scripts/mac_smoke.sh` for an isolated install, rebuild and timed smoke including an image. See the [smoke procedure and CPU transcript](docs-review/SMOKE.md). The manual setup below keeps the server available for interactive use.

Run `uv sync` for the catalog. Start the multimodal writer in a separate environment to keep its MLX dependencies isolated. The first launch downloads the checkpoint. Use one server at a time.

```bash
source scripts/mac_writer.env
uv venv --python 3.12 .venv/mlx
uv pip install --python .venv/mlx/bin/python "$MLX_PACKAGE"
.venv/mlx/bin/python -m mlx_vlm.server --host 127.0.0.1 --port 8080 --model "$RAG_LLM_MODEL"
```

In a second terminal, wait for the model's loaded flag on `/v1/models`, then run the catalog.

```bash
source scripts/mac_writer.env
export RAG_EMBED_MODEL=google/embeddinggemma-2
.venv/bin/python -m src.rag index --data data-example
.venv/bin/python -m src.rag draft "What figure is in the sample note?"
.venv/bin/python -m src.rag chat
```

The [Mac profile](scripts/mac_writer.env) pins `mlx-vlm==0.8.4` and honors existing overrides. If you change the server port, update `RAG_LLM_URL` too. The separate in-process notebook uses `uv sync --extra notebook`, `NOTEBOOK_LLM_MODEL` and `NOTEBOOK_EMBED_MODEL`. Stop the writer before using the notebook.

## Linux and CPU writers

Start an OpenAI-compatible CPU server with your own model, for example Ollama with an installed tag. The example assumes a single advertised model. If the server lists multiple models, export `RAG_LLM_MODEL` with the exact tag from `curl -fsS http://127.0.0.1:11434/v1/models`. A local llama.cpp server can use the default URL if listening on port 8080.

```bash
uv sync
export RAG_EMBED_MODEL=google/embeddinggemma-2
.venv/bin/python -m src.rag index --data data-example
.venv/bin/python -m src.rag ask "What figure is in the sample note?"
export RAG_LLM_URL=http://127.0.0.1:11434/v1/chat/completions
.venv/bin/python -m src.rag draft "What figure is in the sample note?"
```

## How a question is answered

1. Split. Files become chunks with a path and a locator (`p. 12`, `rows:40-51`, `lines:1-12`).
2. Embed. Recommended id: `google/embeddinggemma-2`. `RAG_EMBED_MODEL` runs through `transformers` on CPU, float32, text tower only, 768 numbers. Questions use the question-answering prefix (`task: question answering | query: `). Pages use the document prefix (`title: none | text: `). A snapshot already in the Hugging Face cache is used. Otherwise the first index downloads it.
3. Search. Reciprocal rank fusion combines DuckDB cosine and in-process BM25 rankings over distinct pages. Whole names can break close ties. Trace scores are cosine similarities.
4. Read. The agent reads the selected pages and neighbors. A comparison can trigger up to two additional searches for missing evidence. It stops on coverage or after three searches and sends the fitted passages to the writer once.
5. Write. The configured server receives the evidence. A number guard checks figures against the cited passages.

Rebuild the index when files or the embedding model change. Each rebuild validates the staged database and checks the input hashes before replacing the live database. Its embedded manifest is authoritative. The JSON copy is for inspection.

## Runtime budgets

Individual CLI flags take precedence over individual environment variables, then
`--profile` or `RAG_PROFILE`, then the generic defaults. Set the context limit to match the running writer.
Use `RAG_PROFILE=cpu` for a small local writer. The sourced Mac profile selects `mac` by default.
Both profiles keep images opt-in, and evaluation keeps its own retrieval cutoff. Check `.venv/bin/python -m src.rag chat --help` for the effective interface.

| Flag | Environment | Generic / Mac | CPU | Applies to |
| --- | --- | ---: | ---: | --- |
| `--k` or `-k` | `RAG_K` | 8 | 3 | Retrieved candidates for ask, draft and chat |
| `--history-chars` | `RAG_HISTORY_CHARS` | 12000 | 2000 | Recent conversation characters for chat |
| `--evidence-chars` | `RAG_EVIDENCE_CHARS` | 24000 | 4000 | Shared catalog evidence characters |
| `--context-tokens` | `RAG_CONTEXT_TOKENS` | 32768 | 8192 | Total writer context |
| `--max-tokens` | `RAG_MAX_TOKENS` | 1500 | 256 | Reserved answer tokens |
| `--images` | `RAG_IMAGES` | 0 | 0 | Maximum rendered pages for draft and chat |

The client reserves the output and 128 template tokens, then counts each UTF-8 byte of message text as one token. This conservative estimate for byte-level tokenizers can leave room unused. Actual tokenization and template size depend on the server. Oversized questions fail locally. The terminal discloses shortened history, clipped selected passages, omitted images and writer length stops. The numeric guard sees only supplied evidence. Structured findings notes remain whole or fail the combined budget check.

## PDF images

Rebuild with `index` to store page thumbnails alongside text inside the local database. Search still uses text, including captions. Pages containing only pixels need nearby searchable text. The client selects the cited page or a likely facing picture based on layout and caption cues.

For a trusted multimodal writer, try `python -m src.rag draft --images 1 "What does this photograph show?"` with a subject from your catalog. Only opt-in requests send page JPEGs to the configured endpoint as OpenAI `image_url` parts. The client estimates 1,024 extra tokens per image. Check your server's actual image cost. If a writer rejects the format with HTTP 400, 415 or 422, the client retries once with the same text and discloses the fallback. Other failures are reported.

## Local sessions

Run `python -m src.rag chat --session research` to start or resume a named conversation. Without a name, chat prints a new ID. Use `/open N` to print the supplied passage and open the file with your desktop handler. Use `/sessions` to list IDs and counts, `/new [NAME]` to start another, `/resume NAME` to switch, `/last` to revisit the latest reply and its sources, and `/history [before-id]` to page through the full transcript. `/thread` shows the current prompt window.

Full questions, responses, accepted citation IDs and the exact supplied passages persist as local plaintext in `rag_index/sessions.sqlite3`. Keep that directory private. A separate 12,000-character window selects recent turns for the writer. Set `RAG_HISTORY_CHARS` or `--history-chars` to adjust it. Zero excludes history from the prompt and resolution, while keeping the transcript on disk. Follow-ups search for the new attribute using the latest useful topic. Earlier answers cannot supply numeric evidence. After a reindex, `/open` keeps the saved passage visible and removes its live link if the file or anchor cannot be verified. Use `chat --backup-to PATH` and `chat --restore-from PATH` for offline backups. Close other chats before restoring.

`check` indexes `data-example/` in a temporary directory. `investigate` and `read` filter a findings table under `data/processed/`. That table is not in the clone.


## Evaluate retrieval

With the NASA files above in `data/raw/`, run from the repository root. Indexing replaces the current catalog. Evaluation uses a temporary query cache and needs no writer.

```bash
export RAG_EMBED_MODEL=google/embeddinggemma-2
.venv/bin/python -m src.rag index --data data/raw
.venv/bin/python -m src.rag eval --set eval/nasa_v1.jsonl --split dev --k 5
.venv/bin/python -m src.rag eval --set eval/nasa_hard_v1.jsonl --split dev --k 5
```

The defaults are the NASA set, `dev` and a cutoff of five. Use `--label` to name the report in `eval/results/`. The CLI always reports hit@1, hit@3 and hit@5. It also reports hit rate, mean reciprocal rank, mean page recall and the share of questions with all gold pages retrieved at the requested cutoff. Use `--split heldout` or `--split all` only for frozen comparisons. See [the baseline and dataset contract](eval/RESULTS.md) and [the architecture review](docs-review/DIAGNOSIS.md).

### Abstention and follow-ups

Retrieval always returns its ranked passages when available. Only an empty ranking abstains. Weak similarity or a missing attribute in a direct question can trigger a **Low confidence** warning. Paraphrases made hard rejection unreliable in the [NASA comparison](eval/RESULTS.md#frozen-comparison). The writer still needs supporting text and valid citations. You can inspect the nearest passages even when it cannot produce a supported answer.

For new sets, use JSON Lines with `id`, `question`, `doc`, `gold_pages`, `answer`, `type`, `split` and optional `needs_image` (boolean) and `overlap` (descriptive metadata). Set `doc` to null, `gold_pages` to an empty array and `type` to `unanswerable` together. Its answer can be null. For answerable questions, `ranking_only` scores the raw hits. The top-level end-to-end scores count wrong abstentions as misses. Reports retain original chunk IDs and gold page ranks alongside each decision. Abstention precision, recall, F1 and false-abstain rate are reported separately. A dash or JSON null means the denominator is empty. The reference, document, metadata and pages never enter retrieval.

Use `.venv/bin/python -m src.rag eval --followups resolved --split dev` to score dependent questions. Replace `resolved` with `raw` or `legacy` for the comparisons. The seed question creates history. Only subsequent turns are scored.
