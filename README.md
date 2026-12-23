# local-catalogue

![local-catalogue banner](assets/banner.jpg)

This is a private catalog for the PDFs and text files on your computer. It searches those files and can answer a question with the passages it found. Your files stay on this machine. Search does not send them anywhere. A written answer goes only to a model program you start yourself, and the setup below keeps that program on this computer too. The first run downloads an embedding model so search can run offline afterward.

Licensed under the MIT License. See [LICENSE](LICENSE).

## Install and run

### What you need

A Mac, Windows, or Linux computer, and a terminal:

- **Mac:** press Command-Space, type `Terminal`, press Return.
- **Windows:** open the Start menu, type `PowerShell`, press Enter.
- **Linux:** open the Terminal app from the application menu.

You do not install Python yourself. `uv` downloads Python 3.12. Search works on every platform after the steps below. Written answers need one extra local program: the Apple Silicon writer on a Mac with an M-series chip, or any OpenAI-compatible local server (Ollama or llama.cpp) on Linux, Windows, and other Macs.

### 1. Install uv

Mac or Linux, paste this and press Return:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Windows PowerShell:

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Close the terminal and open it again so `uv` is found. Check with `uv --version`.

### 2. Get the repository

If `git` is already installed:

```bash
git clone https://github.com/rafaamarin/local-catalogue.git
cd local-catalogue
```

If `git` is missing, open the repository page, choose **Code**, then **Download ZIP**. Unzip it, then in the terminal run `cd` followed by the path of the unzipped folder (the one that contains `README.md`).

### 3. Install the catalog

From that folder:

```bash
uv sync
```

This creates `.venv` and installs the catalog libraries. The first time it also downloads Python 3.12.

### 4. Search the sample, with no answer model

The repository already contains two short notes in `data-example/`. One of them says the example figure is 17 percent.

Mac or Linux:

```bash
export RAG_EMBED_MODEL=google/embeddinggemma-2
uv run python -m src.rag index --data data-example
uv run python -m src.rag ask "What figure is in the sample note?"
```

Windows PowerShell (the same folder):

```powershell
$env:RAG_EMBED_MODEL = "google/embeddinggemma-2"
uv run python -m src.rag index --data data-example
uv run python -m src.rag ask "What figure is in the sample note?"
```

In cmd.exe the environment line is `set RAG_EMBED_MODEL=google/embeddinggemma-2`.

`ask` prints the matching passage. It does not call a writer. The first `index` downloads `google/embeddinggemma-2` into `~/.cache/huggingface`. That download needs a network connection once. Later indexes and questions reuse the cache.

To keep searching in a loop:

```bash
uv run python -m src.rag chat --search-only
```

Type a question and press Return. Type `/quit` or press Ctrl+C to leave. This mode does not save a named conversation.

On Mac or Linux, `./local-catalogue` is a shortcut for `uv run python -m src.rag start`. With no catalog yet, `start` indexes `data-example/` and, when no writer is running, opens the same search-only chat. On Windows use the `uv run` commands above.

Set `RAG_EMBED_MODEL` again in every new terminal before `index`, `ask`, `chat`, `draft`, or `eval`. `start` fills that variable in for its own process when it is unset, using the model already stored in the catalog, or `google/embeddinggemma-2` on a first run.

### 5. Search your own files

Create a folder and put PDFs, text, Markdown, CSV, TSV, Parquet, Excel, or JSON files in it. `data/` is the usual place and is not stored in git. The screenshot walkthrough uses `data/raw/`.

```bash
mkdir -p data/raw
```

Copy your files into `data/raw/`, then rebuild. Indexing replaces the current catalog, so point `--data` at the folder you want from now on.

```bash
export RAG_EMBED_MODEL=google/embeddinggemma-2
uv run python -m src.rag index --data data/raw
uv run python -m src.rag ask "What does the document say about the topic you care about?"
uv run python -m src.rag chat --search-only
```

`index` with no `--data` indexes the whole `data/` folder. After you add, remove, or edit files, run `index` again with the same `--data` path.

### 6. Optional: written answers from a local model

`draft` and `chat` (without `--search-only`) send the retrieved passages to a program that is already running. `uv run python -m src.rag serve` does not start that program. If the writer is not running, chat tells you it is unreachable and search still works.

#### Mac with Apple Silicon

Use a separate environment so the writer’s libraries stay off the catalog. In one terminal, from the repository root:

```bash
source scripts/mac_writer.env
uv venv --python 3.12 .venv/mlx
uv pip install --python .venv/mlx/bin/python "$MLX_PACKAGE"
.venv/mlx/bin/python -m mlx_vlm.server --host 127.0.0.1 --port 8080 --model "$RAG_LLM_MODEL"
```

[scripts/mac_writer.env](scripts/mac_writer.env) pins `mlx-vlm==0.8.4` and `mlx-community/gemma-4-12B-it-4bit`, and keeps any values you already exported. The first launch downloads the model. Leave this terminal open.

In a second terminal:

```bash
source scripts/mac_writer.env
export RAG_EMBED_MODEL=google/embeddinggemma-2
uv run python -m src.rag draft "What figure is in the sample note?"
uv run python -m src.rag chat
```

Wait until the server shows the model as loaded before the second terminal. With the NASA PDFs in `data/raw/` and no writer or notebook already running, `bash scripts/mac_smoke.sh` does an isolated install, rebuild, and timed smoke, including an image.

The separate in-process notebook is `uv sync --extra notebook`, then `NOTEBOOK_LLM_MODEL` and `NOTEBOOK_EMBED_MODEL`. Stop the writer before starting the notebook.

#### Linux, Windows, and other CPU writers

Start an OpenAI-compatible server you already have, such as Ollama with a model installed on this computer. If that server lists one model, the catalog can read the id. If it lists more than one, set `RAG_LLM_MODEL` to the exact tag from `curl -fsS http://127.0.0.1:11434/v1/models`.

```bash
export RAG_EMBED_MODEL=google/embeddinggemma-2
export RAG_LLM_URL=http://127.0.0.1:11434/v1/chat/completions
uv run python -m src.rag draft "What figure is in the sample note?"
uv run python -m src.rag chat
```

A llama.cpp server that is already listening on port 8080 matches the default writer URL, so you can skip `RAG_LLM_URL`. For a small model, `export RAG_PROFILE=cpu` selects the smaller budgets in the table below. Leave it unset to keep the generic budgets.

### If something goes wrong

- **The first index sits on a download.** It is fetching `google/embeddinggemma-2`. When it finishes, the terminal prints `chunk_count=` and a number. If the model page asks you to accept a license, accept it on Hugging Face and run `hf auth login`, then index again.
- **`Set RAG_EMBED_MODEL`.** The terminal you are using does not have the variable. Repeat the `export` or `$env:` line from step 4, then rerun the command.
- **`No index yet`.** `ask` and `chat` read an existing catalog. Run `index` first. `start` builds the sample catalog when none exists.
- **`Use the project environment`.** Run the command with `uv run python -m src.rag ...` from the repository folder.
- **`no chunks produced`.** The folder you passed to `--data` has no supported files.
- **The writer is unreachable.** Search still works: use `ask` or `chat --search-only`. Start the local model server, then run `draft` or `chat`.
- **Leave and come back.** In chat, `/quit` or Ctrl+C leaves. Search-only chat does not keep a name. A writer chat prints `New session` and a 12-character id. Resume it with `uv run python -m src.rag chat --session THAT_ID`. Inside a writer chat, `/sessions` lists names and `/resume NAME` switches. A name uses letters, numbers, dots, underscores, or dashes.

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

The screenshots use a larger local NASA set under `data/raw/` that is not in git: `hst_overview_fact_sheet.pdf`, `hubblefocusgalaxies.pdf`, and `earth_at_night_508.pdf`.

## Contract

| Knob | Meaning |
| --- | --- |
| `RAG_EMBED_MODEL` | Text embedding id. Recommended: `google/embeddinggemma-2`. |
| `RAG_LLM_URL` | Completion URL. Default `http://127.0.0.1:8080/v1/chat/completions`. |
| `RAG_LLM_MODEL` | The `model` field. The same string the server was started with. The Mac profile selects `mlx-community/gemma-4-12B-it-4bit`. |

`ask` quotes retrieved text and does not call the writer. `draft` and `chat` normally send one completion request per supported question. You start the server. `python -m src.rag serve` does not start one.

When `RAG_LLM_MODEL` is unset, the client reads `GET /v1/models`. One id marked loaded wins. If none are marked loaded and the list has one id, that id is sent. An empty list tells you to set `RAG_LLM_MODEL`. Otherwise the client raises and does not POST. Each writer request is one system message, one user message, a configurable output limit of 1,500 tokens by default (`max_tokens`), and `chat_template_kwargs.enable_thinking` false to disable thinking on compatible templates.

## How a question is answered

1. Split. Files become chunks with a path and a locator (`p. 12`, `rows:40-51`, `lines:1-12`).
2. Embed. Recommended id: `google/embeddinggemma-2`. `RAG_EMBED_MODEL` runs through `transformers` on CPU, float32, text tower only, 768 numbers. Questions use the question-answering prefix (`task: question answering | query: `). Pages use the document prefix (`title: none | text: `). A snapshot already in the Hugging Face cache is used. Otherwise the first index downloads it.
3. Search. Reciprocal rank fusion combines DuckDB cosine and in-process BM25 rankings over distinct pages. Whole names can break close ties. Trace scores are cosine similarities.
4. Read. The agent reads the selected pages and neighbors. A comparison can trigger up to two additional searches for missing evidence. It stops on coverage or after three searches and sends the fitted passages to the writer once.
5. Write. The configured server receives the evidence. A number guard checks figures against the cited passages.

Re-run `index` when files or the embedding model change. It skips work when nothing changed and reuses embeddings for unchanged chunks when files change; pass `--rebuild` to recompute all embeddings from scratch. Each build validates the staged database and checks the input hashes before replacing the live database. Its embedded manifest is authoritative. The JSON copy is for inspection.

## Runtime budgets

Individual CLI flags take precedence over individual environment variables, then
`--profile` or `RAG_PROFILE`, then the generic defaults. Set the context limit to match the running writer.
Use `RAG_PROFILE=cpu` for a small local writer. The sourced Mac profile selects `mac` by default.
Both profiles keep images opt-in, and evaluation keeps its own retrieval cutoff. Check `uv run python -m src.rag chat --help` for the effective interface.

| Flag | Environment | Generic / Mac | CPU | Applies to |
| --- | --- | ---: | ---: | --- |
| `--k` or `-k` | `RAG_K` | 8 | 3 | Retrieved candidates for ask, draft and chat |
| `--history-chars` | `RAG_HISTORY_CHARS` | 12000 | 2000 | Recent conversation characters for chat |
| `--evidence-chars` | `RAG_EVIDENCE_CHARS` | 24000 | 4000 | Shared catalog evidence characters |
| `--context-tokens` | `RAG_CONTEXT_TOKENS` | 32768 | 8192 | Total writer context |
| `--max-tokens` | `RAG_MAX_TOKENS` | 1500 | 256 | Reserved answer tokens |
| `--images` | `RAG_IMAGES` | 0 | 0 | Maximum rendered pages for draft and chat |

The client reserves the output and 128 template tokens, then counts each UTF-8 byte of message text as one token. This conservative estimate for byte-level tokenizers can leave room unused. Actual tokenization and template size depend on the server. Oversized questions fail locally. The terminal discloses shortened history, clipped selected passages, omitted images and writer length stops. The numeric guard sees only supplied evidence. Structured findings notes remain whole or fail the combined budget check.

Opt in to citation support checks on `chat`, `draft`, and `start` with `--verify-citations` or `RAG_VERIFY_CITATIONS=1` (off by default). It catches wrong-source citations (12/12 on the 50-case set, 8/8 on a 48-case blind set) and part of subject swaps (2/6 and 5/8), but does not detect invented claims (0/6 and 0/8), does not act with a single passage or when all passages are cited, and one valid citation in `[1][2]` can mask an invalid one. On a shared 8-core CPU with `google/embeddinggemma-2`, cold window scoring adds ~0.15–0.23 s for 3 short passages (or ~2 s for 3×4 KB passages) and ~3.4–12 s for 8 long passages depending on passage length and load; if embedding fails, it falls back to the figure guard with a notice.

## PDF images

Rebuild with `index` to store page thumbnails alongside text inside the local database. Search still uses text, including captions. Pages containing only pixels need nearby searchable text. The client selects the cited page or a likely facing picture based on layout and caption cues.

For a trusted multimodal writer, try `python -m src.rag draft --images 1 "What does this photograph show?"` with a subject from your catalog. Only opt-in requests send page JPEGs to the configured endpoint as OpenAI `image_url` parts. The client estimates 1,024 extra tokens per image. Check your server's actual image cost. If a writer rejects the format with HTTP 400, 415 or 422, the client retries once with the same text and discloses the fallback. Other failures are reported.

## Local sessions

Run `python -m src.rag chat --session research` to start or resume a named conversation. Without a name, a writer chat prints `New session` and a 12-character id. Use `/open N` to print the supplied passage and open the file with your desktop handler. Use `/sessions` to list IDs and counts, `/new [NAME]` to start another, `/resume NAME` to switch, `/last` to revisit the latest reply and its sources, and `/history [before-id]` to page through the full transcript. `/thread` shows the current prompt window.

Full questions, responses, accepted citation IDs and the exact supplied passages persist as local plaintext in `rag_index/sessions.sqlite3`. Keep that directory private. A separate 12,000-character window selects recent turns for the writer. Set `RAG_HISTORY_CHARS` or `--history-chars` to adjust it. Zero excludes history from the prompt and resolution, while keeping the transcript on disk. Follow-ups search for the new attribute using the latest useful topic. Earlier answers cannot supply numeric evidence. After a reindex, `/open` keeps the saved passage visible and removes its live link if the file or anchor cannot be verified. Use `chat --backup-to PATH` and `chat --restore-from PATH` for offline backups. Close other chats before restoring.

`check` indexes `data-example/` in a temporary directory. `investigate` and `read` filter a findings table under `data/processed/`. That table is not in the clone.

## Evaluate retrieval

With the NASA files above in `data/raw/`, run from the repository root. Indexing replaces the current catalog. Evaluation uses a temporary query cache and needs no writer.

```bash
export RAG_EMBED_MODEL=google/embeddinggemma-2
uv run python -m src.rag index --data data/raw
uv run python -m src.rag eval --set eval/nasa_v1.jsonl --split dev --k 5
uv run python -m src.rag eval --set eval/nasa_hard_v1.jsonl --split dev --k 5
```

The defaults are `eval/nasa_v1.jsonl`, `dev`, and a cutoff of five. Use `--label` to name the local report under `eval/results/`. That folder is gitignored. The CLI always reports hit@1, hit@3 and hit@5. It also reports hit rate, mean reciprocal rank, mean page recall and the share of questions with all gold pages retrieved at the requested cutoff. Use `--split heldout` or `--split all` only for frozen comparisons. Published question files are pinned by hash in `tests/test_agent_contract.py`.

Published baseline figures from [PR #1](https://github.com/rafaamarin/local-catalogue/pull/1) (verified at commit `0ff1138`, merged as `244b14d`, with `RAG_EMBED_MODEL=google/embeddinggemma-2 HF_HUB_OFFLINE=1 PYTHONHASHSEED=42 OMP_NUM_THREADS=8` and `python -m src.rag eval --set <set> --split <split> --k 5`):
- `nasa_v1`: dev Hit@1 95.00% / Hit@3 100% / Hit@5 100% / MRR 0.9750; heldout Hit@1 95.00% / Hit@3 100% / Hit@5 100% / MRR 0.9708.
- `nasa_hard_v1`: dev Hit@1 80.65% / Hit@3 93.55% / Hit@5 96.77% / MRR 0.8790; heldout Hit@1 87.10% / Hit@3 93.55% / Hit@5 93.55% / MRR 0.9032.

### Abstention and follow-ups

Retrieval always returns its ranked passages when available. Only an empty ranking abstains. Weak similarity or a missing attribute in a direct question can trigger a **Low confidence** warning. Paraphrases made hard rejection unreliable. The writer still needs supporting text and valid citations. You can inspect the nearest passages even when it cannot produce a supported answer.

For new sets, use JSON Lines with `id`, `question`, `doc`, `gold_pages`, `answer`, `type`, `split` and optional `needs_image` (boolean) and `overlap` (descriptive metadata). Set `doc` to null, `gold_pages` to an empty array and `type` to `unanswerable` together. Its answer can be null. For answerable questions, `ranking_only` scores the raw hits. The top-level end-to-end scores count wrong abstentions as misses. Reports retain original chunk IDs and gold page ranks alongside each decision. Abstention precision, recall, F1 and false-abstain rate are reported separately. A dash or JSON null means the denominator is empty. The reference, document, metadata and pages never enter retrieval.

Use `uv run python -m src.rag eval --followups resolved --split dev` to score dependent questions. Replace `resolved` with `raw` or `legacy` for the comparisons. The seed question creates history. Only subsequent turns are scored.

## Evals P0 fuera de NASA

Desde la raíz del repo, genera los PDF sintéticos y evalúa la recuperación en un catálogo temporal. `eval/offnasa_v1.jsonl` (9 casos) es un smoke de regresión sobre fallos conocidos, no una métrica de accuracy. Se copia `src/` a un directorio temporal porque `ROOT` apunta a la raíz del repo y todavía no existe `--db`/`RAG_ROOT`, evitando así machacar tu catálogo real. Ejecuta todos los comandos siguientes en la misma sesión de shell para conservar `repo`, `work` y la función `offnasa`. El informe queda en `$work/eval/results/offnasa_v1-dev-k5.json`.

```bash
repo="$PWD"
work="$(mktemp -d)"
cp -R src "$work/"
uv run python scripts/make_offnasa_fixtures.py "$work/corpus"
export RAG_EMBED_MODEL="${RAG_EMBED_MODEL:-google/embeddinggemma-2}"
offnasa() {
  uv run --project "$repo" --directory "$work" python -m src.rag "$@"
}
offnasa index --data corpus
offnasa eval --set "$repo/eval/offnasa_v1.jsonl" --split dev --k 5
```

Para comparar las dos versiones de precios con la misma pregunta, usa `ask` y luego `draft` con el servidor de escritura local activo.

```bash
question="¿Cuál es el precio vigente del filtro Harbor?"
offnasa ask "$question"
offnasa draft "$question"
```

## Eval ES→EN

`eval/es_en_v1.jsonl` mide la brecha entre preguntas en español y en inglés sobre los tres PDF de la NASA, que están en inglés. Son 42 parejas: `esen-NN-en` y `esen-NN-es` hacen la misma pregunta con la misma página gold. Todo es `dev`. Faltan los números 03, 05, 19, 27, 29 y 44: se quitaron porque se parecían demasiado a preguntas `heldout` publicadas.

El `type` acaba en `anchor` o `no-anchor`. `no-anchor` significa sin nombres propios, siglas ni cifras; puede haber cognados (galaxia/galaxy) y nombres comunes traducidos (la Tierra/the Earth).

`gold_pages` lista solo páginas que contienen la respuesta de referencia completa, y hit@k cuenta la primera que aparezca (esen-11: páginas 10 y 43). En esen-32, 42 y 48 la frase sigue en la página siguiente, pero la respuesta ya está entera en la primera, así que solo cuenta esa: añadir la siguiente daría por buena una página que no basta para responder.

Con los PDF de la NASA en `data/raw/` e indexados como en [Evaluate retrieval](#evaluate-retrieval):

```bash
uv run python -m src.rag eval --set eval/es_en_v1.jsonl --split dev --k 5
uv run python - <<'EOF'
import json
rows = json.load(open("eval/results/es_en_v1-dev-k5.json"))["queries"]
for lang in ("en", "es"):
    first = [99 if q["abstained"] else min([r for r in q["gold_page_ranks"] if r] or [99])
             for q in rows if q["id"].endswith("-" + lang)]
    hit = lambda k: sum(r <= k for r in first) / len(first)
    print(lang, *(f"hit@{k}={hit(k):.4f}" for k in (1, 3, 5)), f"MRR={sum(1 / r for r in first if r <= 5) / len(first):.4f}")
EOF
```

La fusión multiplica el voto de BM25 por la parte de términos distintos de la pregunta que existen en el catálogo. Una pregunta en español sobre PDF en inglés solo comparte palabras sueltas («la», «gas», «2012»; cobertura mediana 0,28 en este eval), así que manda el ranking denso. Las preguntas en inglés de los evals NASA cubren entre 0,76 y 1,0 de sus términos: su voto baja algo, pero ninguna página gold cambia de puesto en estos sets. Las coincidencias exactas (identificadores, rutas, correos) conservan el voto entero.

Límites: en un catálogo que mezcla español e inglés, una pregunta en español puede tener cobertura alta y entonces el ajuste apenas actúa. Una pregunta en inglés con jerga o erratas ausentes del catálogo también pierde voto BM25.

Medido con `google/embeddinggemma-2` en CPU (646 chunks):

| | hit@1 | hit@3 | hit@5 | MRR |
|---|---:|---:|---:|---:|
| EN | 0.8571 | 0.9762 | 0.9762 | 0.9087 |
| ES | 0.8333 | 0.8571 | 0.9524 | 0.8655 |
| ES con voto BM25 fijo (antes) | 0.6905 | 0.8810 | 0.9286 | 0.7897 |
