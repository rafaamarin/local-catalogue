# Local Catalogue Desktop — Architecture & Module Contracts

## 1. System Overview

Local Catalogue Desktop is a native cross-platform desktop application (macOS, Windows, Linux) built in Rust with **Rune** and **rune-kit**, paired with the existing Python RAG engine (`src/rag/`).

- **Pinned Rune revision:** `anomalyco/rune` `dev` commit `ab22de1474b682d497d7eb88720dc15e83a16ba3` (aligned across `desktop/Cargo.toml`, `desktop/Cargo.lock`, and `rune-cli`).
- **UI layer (`desktop/`):** Pure Rust + Rune + `rune-kit` (no Electron, Tauri, or embedded webview). Offline embedded fonts via Rune (`embedded-fonts`), zero external network requests from the UI.
- **Engine layer (`src/rag/`):** Reuses `src/rag` directly (incremental DuckDB + BM25 hybrid indexing, neighbor reading, citations, numeric guard, sessions). Does not touch `src/notebook/`. CLI (`python -m src.rag`) retains identical defaults and behavior.
- **Packaging:** `scripts/stage_python_backend.py` stages a relocatable, symlink-free Python 3.12 runtime with core `pyproject.toml` dependencies (CPU-only PyTorch on Linux and Windows) plus `src/rag/` and `data-example/`. `rune bundle` packages it as a bundle resource located relative to `current_exe()`.

## 2. Process & IPC Boundary

- **Single child process:** Rust spawns one bundled Python worker (`python -u -m src.rag.desktop_backend`) communicating via newline-delimited UTF-8 JSON over `stdin` / `stdout`. No TCP/UDP ports are opened for Rust↔Python IPC.
- **Channel isolation:** At startup, `desktop_backend.py` captures the raw `stdout` stream exclusively for protocol frames and redirects `sys.stdout = sys.stderr`. All library output and logs go to `stderr` and are forwarded without leaking document text, chat content, or secrets.
- **Lifecycle:** Rust owns the child handle and terminates only the child process it spawned on exit (`Drop`). User-managed OpenAI-compatible servers (Ollama, llama.cpp, MLX) are never started or killed by the app.
- **Non-blocking & crash recovery:** A dedicated reader thread decodes protocol frames and pushes updates to the UI via `AppHandle::update` (or channel polling in headless tests). Unexpected child exit transitions `BackendStatus` to `Crashed { exit_code, detail }` and enables one-click restart.

## 3. Protocol Contract (`v = 1`)

All frames are single-line UTF-8 JSON objects validated on both sides. Maximum line size is bounded; unknown/malformed frames are rejected cleanly.

### Request (Rust → Python)

```json
{"v": 1, "id": "req-1", "method": "ask", "params": {"notebook_id": "nb-1", "question": "..."}}
```

### Progress Event (Python → Rust)

```json
{"v": 1, "id": "req-1", "type": "progress", "stage": "embed", "detail": "12/40 chunks", "current": 12, "total": 40}
```

### Result / Error Response (Python → Rust)

```json
{"v": 1, "id": "req-1", "type": "result", "result": {"...": "..."}}
{"v": 1, "id": "req-1", "type": "error", "error": {"code": "invalid_params", "message": "..."}}
```

### Cancellation (Rust → Python)

```json
{"v": 1, "id": "req-2", "method": "cancel", "params": {"target_id": "req-1"}}
```

### Planned Method Surface (Phases 1 → 3)

| Phase | Methods |
| --- | --- |
| Phase 1 (Risk prototype) | `ping`, `index_example`, `ask`, `view_source`, `shutdown` |
| Phase 2 (Full backend contract) | `bootstrap`, `notebooks.{list,create,rename,delete,import_cli}`, `sources.{list,add,remove,set_enabled,reindex}`, `chat.{sessions,new_session,history,ask,search,study_artifact}`, `viewer.{open_citation,render_page,read_text}`, `notes.{list,save,delete,export_markdown}`, `models.{status,setup_embedding,import_folder,discover_writers,test_writer}`, `settings.{get,update}`, `cancel` |

### Trust & Security Rules

- Document content and model responses are treated strictly as untrusted plain text.
- The UI never opens arbitrary file paths; document inspection requests pass a backend-issued `source_id` scoped to the active `notebook_id`, validated by Python against that notebook's manifest.
- By default, writer URLs are restricted to loopback (`127.0.0.1`, `localhost`, `::1`). Non-loopback LAN hosts require explicit opt-in in settings and trigger a persistent UI banner.

## 4. Core Rust Types & State Machines

```rust
enum AppScreen { Onboarding, Home, Notebook { id: String } }

enum BackendStatus {
    Starting,
    Ready { protocol_version: u32, python_version: String, bundled: bool },
    Crashed { exit_code: Option<i32>, detail: String },
    Stopped,
}

enum IndexJobState {
    Idle,
    Running { req_id: String, stage: String, current: u32, total: u32 },
    Cancelling { req_id: String },
    Failed(String),
}

enum ViewerContent {
    Empty,
    Loading { req_id: String },
    PdfPage {
        source_id: String,
        title: String,
        page: u32,
        page_count: u32,
        zoom: f32,
        pixels: rune::Pixels,
        passage_text: String,
        stale_notice: Option<String>,
    },
    TextPassage {
        source_id: String,
        title: String,
        locator: String,
        content: String,
        highlight_query: String,
        stale_notice: Option<String>,
    },
    Error(String),
}
```

## 5. Data Directories & Isolation

- **CLI default (unchanged):** `ROOT / "data"`, `ROOT / "rag_index/catalog.duckdb"`, `ROOT / "rag_index/sessions.sqlite3"`.
- **Desktop user data dir** (overridable via `LOCAL_CATALOGUE_DATA_DIR`):
  - macOS: `~/Library/Application Support/local-catalogue`
  - Windows: `%APPDATA%\local-catalogue`
  - Linux: `$XDG_DATA_HOME/local-catalogue` or `~/.local/share/local-catalogue`
- **Per-notebook isolation:** `<data_dir>/notebooks/<notebook_id>/{notebook.json, sources/, rag_index/catalog.duckdb, rag_index/sessions.sqlite3, notes/}`.
- **Source selection enforcement:** Every retrieval path in `src/rag/engine.py` and `src/rag/agent.py` (semantic scan, BM25, exact lexical, neighbor page loading, comparison follow-up searches, operand excerpt lookup, image selection) accepts `allowed_sources: frozenset[str] | None`. Unchecked sources never reach ranking or the writer.
- **Single writer per index:** Reuses `FileLock` on `<index_dir>/.publish.lock` with staged atomic publish; cancellation aborts before swap so the previous valid index remains intact.

## 6. Resource Discovery Relative to Installed App

| Platform | Bundle Format | Executable | Staged Backend Resource |
| --- | --- | --- | --- |
| macOS (arm64) | `.app` / `.dmg` | `<App>.app/Contents/MacOS/local-catalogue-desktop` | `../Resources/backend` |
| Windows (x64) | `.zip` / `.msix` | `<dir>/local-catalogue-desktop.exe` | `./backend` |
| Linux (x64) | `.deb` / `.AppImage` | `<root>/usr/bin/local-catalogue-desktop` | `../share/local-catalogue-desktop/backend` |
