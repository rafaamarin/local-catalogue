"""JSON-lines stdio backend for the Local Catalogue native desktop app.

Protocol invariants:
- `stdout` is strictly reserved for newline-delimited UTF-8 JSON protocol frames.
- `sys.stdout` is redirected to `sys.stderr` at startup so no library `print()`
  output can corrupt the protocol stream.
- No TCP/UDP ports are opened for Rust <-> Python communication.
- Never logs document contents, chat transcripts, or credentials.
- Long-running operations run on a worker thread so `cancel` frames are processed
  immediately while a single-writer lock protects each notebook index.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import platform
import queue
import re
import sys
import tempfile
import threading
from dataclasses import replace
from pathlib import Path
from typing import Any, TextIO

import httpx

from src.rag.desktop_store import (
    DEFAULT_EMBED_MODEL,
    EMBED_DISK_MB_ESTIMATE,
    DesktopStore,
    SourceRecord,
    discover_local_writers,
    is_remote_lan_url,
    test_writer_connection,
    validate_llm_url,
)
from src.rag.paths import use_catalog_paths

PROTOCOL_VERSION = 1
MAX_REQUEST_BYTES = 1024 * 1024  # 1 MiB per JSON line
MAX_QUESTION_CHARS = 8000

_PAGE_RE = re.compile(r"^(?:p\.\s*|page:)(\d+)")
_RANGE_RE = re.compile(r"^(lines|rows):(\d+)-(\d+)")
_CONTROL_METHODS = frozenset({"cancel", "ping"})


class ProtocolError(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def _log(message: str) -> None:
    print(f"[desktop-backend] {message}", file=sys.stderr, flush=True)


def _validate_request(raw_line: str) -> tuple[str, str, dict[str, Any]]:
    if len(raw_line.encode("utf-8")) > MAX_REQUEST_BYTES:
        raise ProtocolError("frame_too_large", "Request frame exceeds 1 MiB limit.")
    try:
        data = json.loads(raw_line)
    except json.JSONDecodeError as exc:
        raise ProtocolError("invalid_json", f"Malformed JSON frame: {exc.msg}") from None
    if not isinstance(data, dict):
        raise ProtocolError("invalid_frame", "Request frame must be a JSON object.")
    version = data.get("v")
    if version != PROTOCOL_VERSION:
        raise ProtocolError(
            "unsupported_version",
            f"Unsupported protocol version {version!r}; expected {PROTOCOL_VERSION}.",
        )
    req_id = data.get("id")
    if not isinstance(req_id, str) or not req_id.strip() or len(req_id) > 128:
        raise ProtocolError("invalid_id", "Request 'id' must be a non-empty string (<= 128 chars).")
    method = data.get("method")
    if not isinstance(method, str) or not method.strip() or len(method) > 128:
        raise ProtocolError("invalid_method", "Request 'method' must be a non-empty string.")
    params = data.get("params", {})
    if params is None:
        params = {}
    if not isinstance(params, dict):
        raise ProtocolError("invalid_params", "Request 'params' must be a JSON object.")
    return req_id, method, params


def _bundled_example_dir() -> Path:
    env_dir = os.environ.get("LOCAL_CATALOGUE_EXAMPLE_DIR", "").strip()
    if env_dir:
        candidate = Path(env_dir).expanduser().resolve()
        if candidate.is_dir():
            return candidate
    repo_root = Path(__file__).resolve().parents[2]
    return repo_root / "data-example"


def _require_str(params: dict[str, Any], key: str, *, max_len: int = 4096) -> str:
    val = params.get(key)
    if not isinstance(val, str) or not val.strip():
        raise ProtocolError("invalid_params", f"'{key}' must be a non-empty string.")
    if len(val) > max_len:
        raise ProtocolError("invalid_params", f"'{key}' exceeds maximum length ({max_len}).")
    return val.strip()


def _optional_str(params: dict[str, Any], key: str, default: str = "") -> str:
    val = params.get(key, default)
    if val is None:
        return default
    if not isinstance(val, str):
        raise ProtocolError("invalid_params", f"'{key}' must be a string.")
    return val


def _optional_bool(params: dict[str, Any], key: str, default: bool = False) -> bool:
    val = params.get(key, default)
    if not isinstance(val, bool):
        raise ProtocolError("invalid_params", f"'{key}' must be a boolean.")
    return val


def _complete_openai(
    *,
    llm_url: str,
    llm_model: str,
    allow_lan: bool,
    api_key: str,
    system: str,
    user: str,
    limits: Any,
    images: tuple[Any, ...] = (),
) -> tuple[Any, bool]:
    """Send one completion request strictly obeying loopback/LAN rules."""
    from src.rag.draft import Completion

    normalized_url, is_lan = validate_llm_url(llm_url, allow_lan=allow_lan)
    if len(system.encode()) + len(user.encode()) > limits.input_bytes:
        raise ValueError("Prompt exceeds the input budget. Reduce selected passages or increase context.")

    headers: dict[str, str] = {}
    if api_key.strip():
        headers["Authorization"] = f"Bearer {api_key.strip()}"

    model_id = llm_model.strip()
    if not model_id:
        # Probe /v1/models on the validated endpoint only.
        probe = test_writer_connection(
            normalized_url,
            allow_lan=allow_lan,
            api_key=api_key,
            timeout=5.0,
        )
        if not probe["ok"]:
            raise RuntimeError(probe["message"])
        models = probe["models"]
        if len(models) == 1:
            model_id = models[0]
        else:
            raise RuntimeError(
                "Select a generation model in Settings before asking in chat mode."
            )

    content: str | list[dict[str, Any]] = user
    if images:
        content = [{"type": "text", "text": user}]
        for image in images:
            content.extend(image.parts())

    payload = {
        "model": model_id,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": content},
        ],
        "max_tokens": limits.max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    response = httpx.post(normalized_url, json=payload, headers=headers, timeout=180.0)
    response.raise_for_status()
    try:
        choice = response.json()["choices"][0]
        text = choice["message"]["content"]
    except (KeyError, IndexError, TypeError):
        raise RuntimeError("The model returned an empty completion.") from None
    finish = choice.get("finish_reason")
    if not isinstance(text, str) or not text.strip():
        if finish == "length":
            raise RuntimeError("Writer stopped at its length limit without returning text.")
        raise RuntimeError("The model returned an empty completion.")
    return Completion(text, finish), is_lan


_STUDY_PROMPTS = {
    "summary": {
        "es": (
            "Resume las ideas principales de los pasajes suministrados en un texto claro y estructurado. "
            "Cita cada afirmación respaldada con su [n]. Usa solo información de los pasajes."
        ),
        "en": (
            "Summarize the key points from the supplied passages in a clear, structured overview. "
            "Cite every supported statement with its [n]. Use only facts from the passages."
        ),
    },
    "faq": {
        "es": (
            "Genera entre 4 y 6 preguntas frecuentes con respuestas breves basadas únicamente en los "
            "pasajes suministrados. Incluye la cita [n] en cada respuesta."
        ),
        "en": (
            "Generate 4 to 6 frequently asked questions with concise answers grounded strictly in "
            "the supplied passages. Include the citation [n] in each answer."
        ),
    },
    "study_guide": {
        "es": (
            "Crea una guía de estudio breve con conceptos clave, definiciones y puntos de repaso "
            "basados únicamente en los pasajes suministrados. Incluye citas [n] en cada punto."
        ),
        "en": (
            "Create a concise study guide with key concepts, definitions, and review points grounded "
            "strictly in the supplied passages. Include citations [n] for every point."
        ),
    },
}


class DesktopBackend:
    """Full desktop backend managing notebooks, sources, RAG queries, viewer, notes, and models."""

    def __init__(self, proto_out: TextIO, *, store: DesktopStore | None = None) -> None:
        self._out = proto_out
        self._out_lock = threading.Lock()
        self._engine_lock = threading.RLock()
        self._inflight_lock = threading.Lock()
        self._inflight: dict[str, threading.Event] = {}
        self._workers: list[threading.Thread] = []
        self._store = store or DesktopStore()
        self._example_dir = _bundled_example_dir()
        # Phase 1 compatibility workspace
        self._proto_workspace = self._store.data_root / "prototype"
        self._proto_workspace.mkdir(parents=True, exist_ok=True)
        self._proto_sources: dict[str, Path] = {}
        self._proto_last_hits: dict[str, dict[str, Any]] = {}
        self._should_exit = False

    @property
    def should_exit(self) -> bool:
        return self._should_exit

    def emit(self, payload: dict[str, Any]) -> None:
        line = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        with self._out_lock:
            self._out.write(line + "\n")
            self._out.flush()

    def _progress(
        self,
        req_id: str,
        stage: str,
        detail: str,
        current: int = 0,
        total: int = 0,
    ) -> None:
        self.emit(
            {
                "v": PROTOCOL_VERSION,
                "id": req_id,
                "type": "progress",
                "stage": stage,
                "detail": detail,
                "current": current,
                "total": total,
            }
        )

    def _effective_embed_env(self, explicit_override: str | None = None) -> str:
        if explicit_override and explicit_override.strip():
            model = explicit_override.strip()
        elif os.environ.get("RAG_EMBED_MODEL", "").strip():
            # Respect explicit test / CLI environment override if set and settings has default.
            settings = self._store.load_settings()
            if settings.embed_local_dir and Path(settings.embed_local_dir).is_dir():
                model = settings.embed_local_dir
            else:
                model = os.environ["RAG_EMBED_MODEL"].strip()
        else:
            model = self._store.load_settings().effective_embed_model()
        os.environ["RAG_EMBED_MODEL"] = model
        return model

    def register_cancel(self, req_id: str) -> threading.Event:
        ev = threading.Event()
        with self._inflight_lock:
            self._inflight[req_id] = ev
        return ev

    def finish_cancel(self, req_id: str) -> None:
        with self._inflight_lock:
            self._inflight.pop(req_id, None)

    def handle_cancel(self, params: dict[str, Any]) -> dict[str, Any]:
        target_id = _require_str(params, "target_id", max_len=128)
        with self._inflight_lock:
            ev = self._inflight.get(target_id)
            if ev is not None:
                ev.set()
                return {"target_id": target_id, "cancelled": True}
        return {"target_id": target_id, "cancelled": False}

    def dispatch(
        self,
        req_id: str,
        method: str,
        params: dict[str, Any],
        *,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        try:
            if method == "ping":
                return self._handle_ping()
            if method == "shutdown":
                self._should_exit = True
                return {"ok": True}
            if method == "cancel":
                return self.handle_cancel(params)
            if method == "bootstrap":
                return self._handle_bootstrap()

            # Settings
            if method == "settings.get":
                return self._store.load_settings().to_dict()
            if method == "settings.update":
                patch = params.get("settings")
                if not isinstance(patch, dict):
                    raise ProtocolError("invalid_params", "'settings' must be a JSON object.")
                return self._store.update_settings(patch).to_dict()

            # Models & discovery
            if method == "models.status":
                return self._handle_models_status()
            if method == "models.setup_embedding":
                return self._handle_setup_embedding(req_id, params)
            if method == "models.import_folder":
                folder = _require_str(params, "path", max_len=4096)
                copy = _optional_bool(params, "copy", True)
                return self._store.import_model_folder(Path(folder), copy=copy)
            if method == "models.discover_writers":
                return {"writers": discover_local_writers()}
            if method == "models.test_writer":
                url = _require_str(params, "url", max_len=1024)
                allow_lan = _optional_bool(params, "allow_lan", False)
                model = _optional_str(params, "model")
                api_key = _optional_str(params, "api_key")
                return test_writer_connection(
                    url, allow_lan=allow_lan, model=model, api_key=api_key
                )

            # Notebooks
            if method == "notebooks.list":
                return {"notebooks": self._store.list_notebooks()}
            if method == "notebooks.create":
                name = _require_str(params, "name", max_len=120)
                return self._store.create_notebook(name).to_dict()
            if method == "notebooks.rename":
                nb_id = _require_str(params, "notebook_id", max_len=64)
                name = _require_str(params, "name", max_len=120)
                return self._store.rename_notebook(nb_id, name).to_dict()
            if method == "notebooks.delete":
                nb_id = _require_str(params, "notebook_id", max_len=64)
                with self._engine_lock:
                    self._store.delete_notebook(nb_id)
                return {"deleted": nb_id}
            if method == "notebooks.import_cli":
                cli_root = _require_str(params, "path", max_len=4096)
                name = _optional_str(params, "name")
                return self._store.import_cli_catalog(Path(cli_root), name=name).to_dict()

            # Sources
            if method == "sources.list":
                nb_id = _require_str(params, "notebook_id", max_len=64)
                meta = self._store.load_notebook(nb_id)
                return {
                    "notebook_id": nb_id,
                    "chunk_count": meta.chunk_count,
                    "model_name": meta.model_name,
                    "sources": [s.to_dict() for s in meta.sources],
                }
            if method == "sources.add":
                nb_id = _require_str(params, "notebook_id", max_len=64)
                raw_paths = params.get("paths")
                if not isinstance(raw_paths, list) or not all(isinstance(p, str) for p in raw_paths):
                    raise ProtocolError("invalid_params", "'paths' must be a list of file/folder paths.")
                return self._store.add_sources(nb_id, raw_paths)
            if method == "sources.remove":
                nb_id = _require_str(params, "notebook_id", max_len=64)
                source_id = _require_str(params, "source_id", max_len=64)
                meta = self._store.remove_source(nb_id, source_id)
                return {"notebook_id": nb_id, "sources": [s.to_dict() for s in meta.sources], "needs_reindex": True}
            if method == "sources.set_enabled":
                nb_id = _require_str(params, "notebook_id", max_len=64)
                source_id = _require_str(params, "source_id", max_len=64)
                enabled = _optional_bool(params, "enabled", True)
                rec = self._store.set_source_enabled(nb_id, source_id, enabled)
                return rec.to_dict()
            if method == "sources.reindex":
                return self._handle_reindex(req_id, params, cancel_event=cancel_event)

            # Chat & study artifacts
            if method == "chat.sessions":
                return self._handle_chat_sessions(params)
            if method == "chat.new_session":
                return self._handle_chat_new_session(params)
            if method == "chat.history":
                return self._handle_chat_history(params)
            if method == "chat.search":
                return self._handle_chat_search(req_id, params)
            if method == "chat.ask":
                return self._handle_chat_ask(req_id, params)
            if method == "chat.study_artifact":
                return self._handle_study_artifact(req_id, params)

            # Viewer
            if method == "viewer.open_citation":
                return self._handle_viewer_open_citation(params)
            if method == "viewer.render_page":
                return self._handle_viewer_render_page(params)
            if method == "viewer.read_text":
                return self._handle_viewer_read_text(params)

            # Notes
            if method == "notes.list":
                nb_id = _require_str(params, "notebook_id", max_len=64)
                return {"notes": [n.to_dict() for n in self._store.list_notes(nb_id)]}
            if method == "notes.save":
                nb_id = _require_str(params, "notebook_id", max_len=64)
                title = _optional_str(params, "title", "Untitled note")
                content = _optional_str(params, "content", "")
                note_id = params.get("note_id")
                if note_id is not None and not isinstance(note_id, str):
                    raise ProtocolError("invalid_params", "'note_id' must be a string.")
                citations = params.get("citations")
                if citations is not None and not isinstance(citations, list):
                    raise ProtocolError("invalid_params", "'citations' must be a list.")
                saved = self._store.save_note(
                    nb_id, title=title, content=content, note_id=note_id, citations=citations
                )
                return saved.to_dict()
            if method == "notes.delete":
                nb_id = _require_str(params, "notebook_id", max_len=64)
                note_id = _require_str(params, "note_id", max_len=64)
                self._store.delete_note(nb_id, note_id)
                return {"deleted": note_id}
            if method == "notes.export_markdown":
                nb_id = _require_str(params, "notebook_id", max_len=64)
                note_ids = params.get("note_ids")
                if note_ids is not None and (
                    not isinstance(note_ids, list) or not all(isinstance(i, str) for i in note_ids)
                ):
                    raise ProtocolError("invalid_params", "'note_ids' must be a list of strings.")
                out_path_raw = params.get("out_path")
                out_path = Path(out_path_raw) if isinstance(out_path_raw, str) and out_path_raw.strip() else None
                return self._store.export_notes_markdown(nb_id, note_ids=note_ids, out_path=out_path)

            # Phase 1 compatibility methods
            if method == "index_example":
                return self._handle_proto_index_example(req_id, params)
            if method == "ask":
                return self._handle_proto_ask(req_id, params)
            if method == "view_source":
                return self._handle_proto_view_source(params)

            raise ProtocolError("unknown_method", f"Unknown method: {method}")
        except (ValueError, KeyError) as exc:
            code = "not_found" if isinstance(exc, KeyError) else "invalid_params"
            raise ProtocolError(code, str(exc)) from None

    # --- Handlers ---

    def _handle_ping(self) -> dict[str, Any]:
        return {
            "protocol_version": PROTOCOL_VERSION,
            "python_version": platform.python_version(),
            "platform": sys.platform,
            "data_root": str(self._store.data_root),
            "example_dir": str(self._example_dir),
            "embed_model": self._store.load_settings().effective_embed_model(),
        }

    def _handle_bootstrap(self) -> dict[str, Any]:
        settings = self._store.load_settings()
        return {
            "protocol_version": PROTOCOL_VERSION,
            "python_version": platform.python_version(),
            "platform": sys.platform,
            "data_root": str(self._store.data_root),
            "example_dir": str(self._example_dir),
            "settings": settings.to_dict(),
            "notebooks": self._store.list_notebooks(),
            "model_status": self._handle_models_status(),
        }

    def _handle_models_status(self) -> dict[str, Any]:
        from src.rag import engine

        settings = self._store.load_settings()
        effective = self._effective_embed_env()
        ready = False
        revision = ""
        error_msg = ""
        is_local_folder = Path(effective).expanduser().is_dir()
        try:
            ident = engine.embedding_identity(download=False)
            ready = True
            revision = ident.revision
        except RuntimeError as exc:
            error_msg = str(exc)
        return {
            "embed_model": settings.embed_model or DEFAULT_EMBED_MODEL,
            "effective_embed_model": effective,
            "is_local_folder": is_local_folder,
            "embed_ready": ready,
            "embed_revision": revision,
            "embed_disk_mb": EMBED_DISK_MB_ESTIMATE,
            "embed_error": error_msg,
            "license_url": f"https://huggingface.co/{DEFAULT_EMBED_MODEL}",
            "is_remote_lan": is_remote_lan_url(settings.llm_url),
        }

    def _handle_setup_embedding(self, req_id: str, params: dict[str, Any]) -> dict[str, Any]:
        from src.rag import engine

        model_id = _optional_str(params, "model", "").strip()
        hf_token = _optional_str(params, "hf_token", "").strip()
        if model_id:
            self._store.update_settings({"embed_model": model_id, "embed_local_dir": ""})
        effective = self._effective_embed_env(model_id or None)
        self._progress(req_id, "model", f"Checking {effective}", 0, 2)

        prev_token = os.environ.get("HF_TOKEN")
        if hf_token:
            os.environ["HF_TOKEN"] = hf_token
        try:
            self._progress(req_id, "download", f"Preparing {effective} (~{EMBED_DISK_MB_ESTIMATE} MB)", 1, 2)
            ident = engine.embedding_identity(download=True)
            self._progress(req_id, "done", "Embedding model ready", 2, 2)
            return {
                "ready": True,
                "model": effective,
                "revision": ident.revision,
                "path": str(ident.path),
            }
        except Exception as exc:
            msg = str(exc)
            lowered = msg.lower()
            if any(tok in lowered for tok in ("401", "403", "gated", "license", "unauthorized", "unavailable")):
                raise ProtocolError(
                    "gated_model",
                    f"Could not download {effective}. If this model requires accepting a license, "
                    f"accept the terms on Hugging Face ({effective}), provide a read token, "
                    "or import a pre-downloaded model folder for offline installation.",
                ) from None
            raise ProtocolError("model_setup_failed", msg) from None
        finally:
            if hf_token:
                if prev_token is None:
                    os.environ.pop("HF_TOKEN", None)
                else:
                    os.environ["HF_TOKEN"] = prev_token

    def _handle_reindex(
        self,
        req_id: str,
        params: dict[str, Any],
        *,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        from src.rag import engine

        nb_id = _require_str(params, "notebook_id", max_len=64)
        force = _optional_bool(params, "force", False)
        embed_override = params.get("embed_model")
        if embed_override is not None and not isinstance(embed_override, str):
            raise ProtocolError("invalid_params", "'embed_model' must be a string.")

        meta = self._store.load_notebook(nb_id)
        paths = self._store.notebook_paths(nb_id)

        if not meta.sources:
            with self._engine_lock:
                with use_catalog_paths(paths):
                    engine._close_snapshot()
                    if paths.db_path.exists():
                        paths.db_path.unlink(missing_ok=True)
                    if paths.manifest_path.exists():
                        paths.manifest_path.unlink(missing_ok=True)
            meta.chunk_count = 0
            meta.snapshot_id = ""
            self._store.save_notebook(meta)
            return {
                "notebook_id": nb_id,
                "chunk_count": 0,
                "cancelled": False,
                "sources": [],
            }

        prev_statuses = {s.source_id: (s.status, s.error, s.chunks, s.sha256) for s in meta.sources}
        source_files: dict[str, Path] = {}
        missing_ids: set[str] = set()
        for src in meta.sources:
            p = Path(src.original_path)
            if p.is_file():
                source_files[src.rel_path] = p
                src.status = "indexing"
                src.error = None
            else:
                missing_ids.add(src.source_id)
                src.status = "error"
                src.error = "Original file not found on disk."
        self._store.save_notebook(meta)

        if not source_files:
            raise ProtocolError("no_readable_sources", "No source files could be read from disk.")

        def on_progress(stage: str, detail: str, current: int, total: int) -> None:
            self._progress(req_id, stage, detail, current, total)

        self._effective_embed_env(embed_override)
        try:
            with self._engine_lock:
                with use_catalog_paths(paths):
                    manifest = engine.index_catalog(
                        rebuild=True,
                        data_dir=paths.root,
                        force=force,
                        source_files=source_files,
                        cancel_event=cancel_event,
                        progress_cb=on_progress,
                        skip_errors=True,
                    )
        except engine.IndexCancelled:
            # Restore prior source states; previous valid catalog.duckdb remains untouched.
            for src in meta.sources:
                if src.source_id in prev_statuses:
                    src.status, src.error, src.chunks, src.sha256 = prev_statuses[src.source_id]
            self._store.save_notebook(meta)
            return {
                "notebook_id": nb_id,
                "cancelled": True,
                "preserved_previous_index": paths.db_path.is_file(),
                "chunk_count": meta.chunk_count,
                "sources": [s.to_dict() for s in meta.sources],
            }
        except Exception as exc:
            for src in meta.sources:
                if src.source_id not in missing_ids:
                    src.status = "error"
                    src.error = str(exc)
            self._store.save_notebook(meta)
            raise ProtocolError("index_failed", str(exc)) from None

        indexed_by_rel = {str(item["path"]): item for item in manifest.get("files_indexed") or []}
        skipped_by_rel = {str(item["path"]): item for item in manifest.get("files_skipped") or []}
        inputs = manifest.get("inputs") or {}

        for src in meta.sources:
            if src.source_id in missing_ids:
                continue
            if src.rel_path in indexed_by_rel:
                info = indexed_by_rel[src.rel_path]
                src.status = "ready"
                src.error = None
                src.modality = str(info.get("modality", src.modality))
                src.chunks = int(info.get("chunks", 0))
                src.bytes = int(info.get("bytes", src.bytes))
                src.sha256 = str(inputs.get(src.rel_path, ""))
            elif src.rel_path in skipped_by_rel:
                src.status = "error"
                src.error = str(skipped_by_rel[src.rel_path].get("reason", "Skipped during indexing"))
                src.chunks = 0
            else:
                src.status = "error"
                src.error = "Source produced no indexed chunks."
                src.chunks = 0

        meta.chunk_count = int(manifest.get("chunk_count", 0))
        meta.model_name = str(manifest.get("model_name", ""))
        meta.snapshot_id = str(manifest.get("snapshot_id", ""))
        self._store.save_notebook(meta)
        return {
            "notebook_id": nb_id,
            "cancelled": False,
            "chunk_count": meta.chunk_count,
            "model_name": meta.model_name,
            "snapshot_id": meta.snapshot_id,
            "sources": [s.to_dict() for s in meta.sources],
        }

    # --- Chat & Study Helpers ---

    def _allowed_sources(self, nb_id: str) -> tuple[Any, frozenset[str], dict[str, SourceRecord]]:
        meta = self._store.load_notebook(nb_id)
        by_rel = {s.rel_path: s for s in meta.sources}
        allowed = frozenset(s.rel_path for s in meta.sources if s.enabled and s.status == "ready")
        return meta, allowed, by_rel

    def _no_sources_response(self, question: str, language: str) -> dict[str, Any]:
        msg = (
            "No hay fuentes seleccionadas e indexadas. Marca al menos una fuente en el panel izquierdo "
            "(o añade e indexa documentos primero) antes de hacer una consulta."
            if language == "es"
            else "No indexed sources are selected. Check at least one source in the left panel "
            "(or add and index documents first) before asking."
        )
        return {
            "question": question,
            "answer": msg,
            "kind": "no_sources",
            "sufficient": False,
            "language": language,
            "notices": [msg],
            "citations": [],
            "used_writer": False,
            "is_remote_lan": False,
        }

    def _handle_chat_sessions(self, params: dict[str, Any]) -> dict[str, Any]:
        import sqlite3
        from contextlib import closing
        from src.rag.session import Session

        nb_id = _require_str(params, "notebook_id", max_len=64)
        paths = self._store.notebook_paths(nb_id)
        if not paths.sessions_path.is_file():
            return {"sessions": []}
        # Ensure schema migrated
        Session(paths.sessions_path, "default")
        with closing(sqlite3.connect(paths.sessions_path)) as db:
            rows = db.execute(
                """SELECT s.name, count(t.id)
                   FROM sessions s LEFT JOIN turns t ON t.session = s.name
                   GROUP BY s.name ORDER BY coalesce(max(t.id), 0) DESC, s.name ASC"""
            ).fetchall()
        return {
            "sessions": [{"name": str(name), "turns": int(count)} for name, count in rows]
        }

    def _handle_chat_new_session(self, params: dict[str, Any]) -> dict[str, Any]:
        from src.rag.session import Session

        nb_id = _require_str(params, "notebook_id", max_len=64)
        name = _optional_str(params, "name", "").strip()
        paths = self._store.notebook_paths(nb_id)
        sess = Session(paths.sessions_path, None)
        if name:
            sess.new(name)
        return {"session": sess.name}

    def _handle_chat_history(self, params: dict[str, Any]) -> dict[str, Any]:
        from src.rag.session import Session

        nb_id = _require_str(params, "notebook_id", max_len=64)
        session_name = _require_str(params, "session", max_len=80)
        limit = params.get("limit", 50)
        if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= 200:
            raise ProtocolError("invalid_params", "'limit' must be between 1 and 200.")
        meta = self._store.load_notebook(nb_id)
        by_rel = {s.rel_path: s for s in meta.sources}
        paths = self._store.notebook_paths(nb_id)
        if not paths.sessions_path.is_file():
            return {"session": session_name, "turns": []}
        sess = Session(paths.sessions_path, session_name)
        rows = list(reversed(sess.history(limit=limit)))
        turns_out = []
        for turn_id, turn in rows:
            citations = []
            for ref in turn.refs:
                src = by_rel.get(ref.path)
                page_m = _PAGE_RE.match(ref.locator)
                citations.append(
                    {
                        "slot": ref.slot,
                        "source_id": src.source_id if src else "",
                        "source_path": ref.path,
                        "title": src.name if src else Path(ref.path).name,
                        "locator": ref.locator,
                        "span": ref.span,
                        "page": int(page_m.group(1)) if page_m else None,
                        "source_sha256": ref.source_sha256,
                        "passage": ref.passage,
                    }
                )
            turns_out.append(
                {
                    "id": turn_id,
                    "question": turn.question,
                    "answer": turn.answer,
                    "kind": turn.kind,
                    "citations": citations,
                }
            )
        return {"session": session_name, "turns": turns_out}

    def _handle_chat_search(self, req_id: str, params: dict[str, Any]) -> dict[str, Any]:
        from src.rag import engine

        nb_id = _require_str(params, "notebook_id", max_len=64)
        question = _require_str(params, "question", max_len=MAX_QUESTION_CHARS)
        settings = self._store.load_settings()
        limits = settings.options()
        k = params.get("k", limits.k)
        if not isinstance(k, int) or isinstance(k, bool) or not 1 <= k <= 50:
            raise ProtocolError("invalid_params", "'k' must be an integer between 1 and 50.")

        lang = "es" if engine.is_spanish(question) else "en"
        meta, allowed, by_rel = self._allowed_sources(nb_id)
        if not allowed:
            return self._no_sources_response(question, lang)

        paths = self._store.notebook_paths(nb_id)
        if not paths.db_path.is_file():
            return self._no_sources_response(question, lang)

        self._effective_embed_env()
        self._progress(req_id, "retrieve", "Searching selected sources", 0, 1)
        with self._engine_lock:
            with use_catalog_paths(paths):
                answer = engine.answer_question(question, k=k, allowed_sources=allowed)
                manifest = engine.read_manifest()
        inputs = manifest.get("inputs") or {}

        grounded = answer.shown_hits if answer.shown_hits is not None else []
        citations = []
        for slot, hit in enumerate(answer.hits, start=1):
            src = by_rel.get(hit.source_path)
            page_m = _PAGE_RE.match(hit.locator)
            citations.append(
                {
                    "slot": slot,
                    "source_id": src.source_id if src else "",
                    "source_path": hit.source_path,
                    "title": src.name if src else Path(hit.source_path).name,
                    "modality": hit.modality,
                    "locator": hit.locator,
                    "span": hit.locator,
                    "page": int(page_m.group(1)) if page_m else None,
                    "similarity": round(float(hit.similarity), 4),
                    "quote": engine.short_quote(hit.chunk_text, question),
                    "passage": hit.chunk_text,
                    "source_sha256": str(inputs.get(hit.source_path, src.sha256 if src else "")),
                }
            )
        if grounded:
            answer_text = "\n\n".join(
                f'[{i}] "{engine.short_quote(hit.chunk_text, question)}" ({by_rel[hit.source_path].name if hit.source_path in by_rel else hit.source_path}, {hit.locator})'
                for i, hit in enumerate(grounded[:2], start=1)
            )
        else:
            answer_text = engine.INSUFFICIENT["es" if answer.language == "es" else "en"]

        notices = [line for line in answer.notice.splitlines() if line.strip()]
        self._progress(req_id, "done", "Search complete", 1, 1)
        return {
            "question": question,
            "answer": answer_text,
            "kind": "search_only",
            "sufficient": bool(answer.sufficient),
            "language": answer.language,
            "decision": str(answer.decision),
            "notices": notices,
            "citations": citations,
            "used_writer": False,
            "is_remote_lan": False,
        }

    def _handle_chat_ask(self, req_id: str, params: dict[str, Any]) -> dict[str, Any]:
        from src.rag import engine
        from src.rag.agent import gather, missing_sides
        from src.rag.chat import plain_prose
        from src.rag.cite import anchor_digest
        from src.rag.draft import READING, Earlier, Reply, SourceRef, fit_prompt, guard_cited
        from src.rag.images import IMAGE_ALLOWANCE, page_images
        from src.rag.ranking import LOW_CONFIDENCE
        from src.rag.session import Session, source_hint, split_query, subject_for
        from src.rag.steer import ADVICE_REPLY, HYPOTHESIS_LABEL, advice_request, hypothesis_request

        nb_id = _require_str(params, "notebook_id", max_len=64)
        question = _require_str(params, "question", max_len=MAX_QUESTION_CHARS)
        session_name = _optional_str(params, "session", "default").strip() or "default"
        search_only = _optional_bool(params, "search_only", False)
        api_key = _optional_str(params, "api_key", "")

        if search_only:
            res = self._handle_chat_search(req_id, params)
            res["session"] = session_name
            return res

        lang = "es" if engine.is_spanish(question) else "en"
        meta, allowed, by_rel = self._allowed_sources(nb_id)
        if not allowed:
            res = self._no_sources_response(question, lang)
            res["session"] = session_name
            return res

        paths = self._store.notebook_paths(nb_id)
        if not paths.db_path.is_file():
            res = self._no_sources_response(question, lang)
            res["session"] = session_name
            return res

        settings = self._store.load_settings()
        limits = settings.options()
        self._effective_embed_env()

        if advice_request(question):
            return {
                "session": session_name,
                "question": question,
                "answer": ADVICE_REPLY,
                "kind": "insufficient",
                "sufficient": False,
                "language": lang,
                "notices": [],
                "citations": [],
                "used_writer": False,
                "is_remote_lan": False,
            }

        # Validate writer URL before spending time or sending anything.
        _, is_lan = validate_llm_url(settings.llm_url, allow_lan=settings.allow_lan_llm)

        sess = Session(paths.sessions_path, session_name, limits.history_chars)
        request_token = sess.begin()

        notices: list[str] = []
        with self._engine_lock:
            with use_catalog_paths(paths):
                with engine.catalog_read() as catalog:
                    prior = list(sess.turns)
                    search_q = split_query(question).search_text
                    subject = subject_for(search_q, prior)
                    resolved_query = f"{search_q} {subject}" if subject else search_q

                    def emit_step(step: Any) -> None:
                        self._progress(req_id, step.stage, step.detail, 0, 0)

                    evidence = gather(
                        search_q,
                        limits,
                        emit_step,
                        resolved_query,
                        allowed_sources=allowed,
                    )
                    if not evidence.anchors:
                        msg = engine.INSUFFICIENT[lang]
                        if evidence.hits:
                            notices.append(LOW_CONFIDENCE)
                        sess.remember(
                            Earlier(question, msg, (), "", "insufficient", (), None, resolved_query),
                            request_token,
                        )
                        return {
                            "session": session_name,
                            "question": question,
                            "answer": msg,
                            "kind": "insufficient",
                            "sufficient": False,
                            "language": lang,
                            "notices": notices,
                            "citations": [],
                            "used_writer": False,
                            "is_remote_lan": is_lan,
                        }

                    def pack(budget: Any) -> Any:
                        return fit_prompt(
                            question,
                            evidence.readings,
                            paths.root,
                            prior,
                            budget,
                            subject=subject,
                            reserve_anchors=bool(evidence.clauses),
                        )

                    images = []
                    budget = limits
                    prompt = pack(budget)
                    if limits.images:
                        images = page_images(
                            [r.anchor for r in prompt.readings if r.anchor is not None],
                            limits.images,
                            allowed_sources=allowed,
                        )
                        while images:
                            try:
                                budget = replace(
                                    limits,
                                    context_tokens=limits.context_tokens - len(images) * IMAGE_ALLOWANCE,
                                )
                                prompt = pack(budget)
                                break
                            except ValueError:
                                images.pop()
                        if not images:
                            budget = limits
                    images = [img for img in images if img.citation <= len(prompt.readings)]
                    readings = prompt.readings
                    packed = [r.anchor for r in readings if r.anchor is not None]
                    identity = catalog.identity
                    manifest = catalog.manifest or {}
                    snapshot_id = manifest.get("snapshot_id")
                    hashes = manifest.get("inputs", {})
                    refs = tuple(
                        SourceRef(
                            slot,
                            hit.source_path,
                            hit.locator,
                            hit.chunk_id,
                            str(hashes.get(hit.source_path, "")),
                            anchor_digest(hit.chunk_text),
                            reading.span,
                            reading.text,
                        )
                        for slot, (hit, reading) in enumerate(zip(packed, readings), 1)
                    )

        for missing in missing_sides(evidence.clauses, readings):
            notices.append(f"Missing evidence for: {missing}")
        if evidence.low_confidence:
            notices.append(engine.warning_reason(resolved_query, evidence.hits) or LOW_CONFIDENCE)
        notices.extend(prompt.notices)
        if limits.images and not images:
            notices.append("No page image available within budget. Used text only.")

        self._progress(req_id, "answer", "Generating cited answer", 0, 1)
        try:
            try:
                raw, _ = _complete_openai(
                    llm_url=settings.llm_url,
                    llm_model=settings.llm_model,
                    allow_lan=settings.allow_lan_llm,
                    api_key=api_key,
                    system=READING,
                    user=prompt.user,
                    limits=budget,
                    images=tuple(images),
                )
            except httpx.HTTPStatusError as exc:
                if not images or exc.response.status_code not in (400, 415, 422):
                    raise
                notices.append("Writer rejected image input. Retried with text only.")
                raw, _ = _complete_openai(
                    llm_url=settings.llm_url,
                    llm_model=settings.llm_model,
                    allow_lan=settings.allow_lan_llm,
                    api_key=api_key,
                    system=READING,
                    user=prompt.user,
                    limits=limits,
                )
        except Exception as exc:
            if isinstance(exc, httpx.HTTPStatusError):
                reason = f"HTTP {exc.response.status_code}"
            elif isinstance(exc, (httpx.HTTPError, httpx.InvalidURL)):
                reason = "writer unreachable"
            else:
                reason = str(exc)
            note = f"The model did not answer ({type(exc).__name__}: {reason})."
            notices.append(note)
            sess.remember(
                Earlier(question, note, (), "", "error", refs, snapshot_id, resolved_query),
                request_token,
            )
            return {
                "session": session_name,
                "question": question,
                "answer": note,
                "kind": "error",
                "sufficient": False,
                "language": lang,
                "notices": notices,
                "citations": self._format_refs(refs, by_rel),
                "used_writer": False,
                "is_remote_lan": is_lan,
            }

        cleaned = plain_prose(raw.text)
        support = None
        if limits.verify_citations:
            support = (
                (lambda sentence, sources: engine.passage_support(sentence, sources, identity=identity))
                if identity is not None
                else engine.passage_support
            )
        reply = guard_cited(cleaned, readings, lang, support=support)
        if reply.kind == "excerpt":
            quote = engine.short_quote(readings[0].text, search_q)
            label = "Pasaje más cercano" if lang == "es" else "Closest excerpt"
            reply = replace(reply, text=f"{label}\n{quote}", remembered="")
        if hypothesis_request(question) and not reply.text.startswith(HYPOTHESIS_LABEL):
            reply = replace(reply, text=f"{HYPOTHESIS_LABEL}\n{reply.text}")
        notices.extend(reply.notices)
        notices.extend(raw.notices)

        cited_ids = tuple(dict.fromkeys(packed[slot - 1].chunk_id for slot in reply.cited_slots))
        hint = source_hint(packed[reply.cited_slots[0] - 1]) if reply.kind == "cited" and reply.cited_slots else ""
        sess.remember(
            Earlier(
                question,
                reply.remembered or reply.text,
                cited_ids,
                hint,
                reply.kind,
                refs,
                snapshot_id,
                resolved_query,
            ),
            request_token,
        )
        self._progress(req_id, "done", "Answer complete", 1, 1)
        return {
            "session": session_name,
            "question": question,
            "answer": reply.text,
            "kind": reply.kind,
            "sufficient": reply.kind in ("cited", "mixed", "uncited"),
            "language": lang,
            "notices": notices,
            "citations": self._format_refs(refs, by_rel),
            "used_writer": True,
            "is_remote_lan": is_lan,
        }

    def _format_refs(
        self, refs: tuple[Any, ...], by_rel: dict[str, SourceRecord]
    ) -> list[dict[str, Any]]:
        out = []
        for ref in refs:
            src = by_rel.get(ref.path)
            page_m = _PAGE_RE.match(ref.locator)
            out.append(
                {
                    "slot": ref.slot,
                    "source_id": src.source_id if src else "",
                    "source_path": ref.path,
                    "title": src.name if src else Path(ref.path).name,
                    "modality": src.modality if src else "text",
                    "locator": ref.locator,
                    "span": ref.span,
                    "page": int(page_m.group(1)) if page_m else None,
                    "source_sha256": ref.source_sha256,
                    "passage": ref.passage,
                }
            )
        return out

    def _handle_study_artifact(self, req_id: str, params: dict[str, Any]) -> dict[str, Any]:
        from src.rag import engine
        from src.rag.chat import plain_prose
        from src.rag.cite import anchor_digest
        from src.rag.draft import READING, Reading, SourceRef, fit_prompt, guard_cited

        nb_id = _require_str(params, "notebook_id", max_len=64)
        kind = _require_str(params, "kind", max_len=32)
        if kind not in _STUDY_PROMPTS:
            raise ProtocolError("invalid_params", "'kind' must be 'summary', 'faq', or 'study_guide'.")
        settings = self._store.load_settings()
        lang = _optional_str(params, "language", settings.language)
        if lang not in ("es", "en"):
            lang = "es"
        api_key = _optional_str(params, "api_key", "")

        meta, allowed, by_rel = self._allowed_sources(nb_id)
        if not allowed:
            return self._no_sources_study_response(kind, lang)
        paths = self._store.notebook_paths(nb_id)
        if not paths.db_path.is_file():
            return self._no_sources_study_response(kind, lang)

        _, is_lan = validate_llm_url(settings.llm_url, allow_lan=settings.allow_lan_llm)
        limits = settings.options()

        # Gather representative chunks strictly from `allowed` sources only.
        readings: list[Reading] = []
        hashes: dict[str, str] = {}
        with self._engine_lock:
            with use_catalog_paths(paths):
                with engine.catalog_read() as catalog:
                    manifest = engine.read_manifest(catalog.open())
                    hashes = manifest.get("inputs") or {}
                    for rel in sorted(allowed):
                        chunks = engine.file_chunks(rel, allowed_sources=allowed)
                        for chunk in chunks[:2]:
                            readings.append(Reading(chunk.source_path, chunk.locator, chunk.chunk_text, False, chunk))
        if not readings:
            return self._no_sources_study_response(kind, lang)

        instruction = _STUDY_PROMPTS[kind][lang]
        prompt = fit_prompt(instruction, readings, paths.root, [], limits, reserve_anchors=True)
        refs = tuple(
            SourceRef(
                slot,
                r.source_path,
                r.anchor.locator if r.anchor else r.span,
                r.anchor.chunk_id if r.anchor else f"s-{slot}",
                str(hashes.get(r.source_path, "")),
                anchor_digest(r.text),
                r.span,
                r.text,
            )
            for slot, r in enumerate(prompt.readings, start=1)
        )
        self._progress(req_id, "answer", f"Generating {kind}", 0, 1)
        raw, _ = _complete_openai(
            llm_url=settings.llm_url,
            llm_model=settings.llm_model,
            allow_lan=settings.allow_lan_llm,
            api_key=api_key,
            system=READING,
            user=prompt.user,
            limits=limits,
        )
        reply = guard_cited(plain_prose(raw.text), prompt.readings, lang)
        self._progress(req_id, "done", f"{kind} ready", 1, 1)
        return {
            "kind": kind,
            "language": lang,
            "content": reply.text,
            "reply_kind": reply.kind,
            "notices": list(prompt.notices) + list(reply.notices) + list(raw.notices),
            "citations": self._format_refs(refs, by_rel),
            "is_remote_lan": is_lan,
        }

    # --- Viewer ---

    def _verify_live_source(
        self, src: SourceRecord, expected_sha256: str
    ) -> tuple[Path | None, str | None]:
        from src.rag.engine import _file_hash

        path = Path(src.original_path)
        if not path.is_file():
            return None, "Original document is no longer available on disk; showing saved passage."
        check_hash = expected_sha256.strip() or src.sha256.strip()
        if check_hash:
            try:
                actual = _file_hash(path)
            except OSError:
                return None, "Could not read original document; showing saved passage."
            if actual != check_hash:
                return (
                    None,
                    "Original document changed after indexing; showing saved passage because the original can no longer be verified.",
                )
        return path, None

    def _handle_viewer_open_citation(self, params: dict[str, Any]) -> dict[str, Any]:
        nb_id = _require_str(params, "notebook_id", max_len=64)
        source_id = _optional_str(params, "source_id", "").strip()
        locator = _optional_str(params, "locator", "")
        saved_passage = _optional_str(params, "passage", "")
        expected_sha = _optional_str(params, "source_sha256", "")
        highlight = _optional_str(params, "highlight", "")
        zoom = float(params.get("zoom", 1.5))
        if not 0.5 <= zoom <= 4.0:
            raise ProtocolError("invalid_params", "'zoom' must be between 0.5 and 4.0.")

        if not source_id:
            return {
                "kind": "text",
                "source_id": "",
                "title": _optional_str(params, "title", "Removed source"),
                "locator": locator,
                "content": saved_passage,
                "passage_text": saved_passage,
                "stale_notice": "Source was removed from this notebook; showing saved passage.",
            }

        try:
            src = self._store.find_source(nb_id, source_id)
        except KeyError:
            if saved_passage:
                return {
                    "kind": "text",
                    "source_id": source_id,
                    "title": _optional_str(params, "title", "Removed source"),
                    "locator": locator,
                    "content": saved_passage,
                    "passage_text": saved_passage,
                    "stale_notice": "Source was removed from this notebook; showing saved passage.",
                }
            raise ProtocolError("unknown_source", "Requested source does not belong to this notebook.") from None

        live_path, stale_notice = self._verify_live_source(src, expected_sha)
        if live_path is None:
            return {
                "kind": "text",
                "source_id": src.source_id,
                "title": src.name,
                "locator": locator,
                "content": saved_passage,
                "passage_text": saved_passage,
                "stale_notice": stale_notice,
            }

        if live_path.suffix.lower() == ".pdf":
            page = params.get("page")
            if page is not None and (not isinstance(page, int) or isinstance(page, bool) or page < 1):
                raise ProtocolError("invalid_params", "'page' must be a positive integer.")
            return self._render_pdf_file(
                src.source_id, live_path, locator, page, zoom, highlight or saved_passage, saved_passage
            )
        return self._read_non_pdf_file(src.source_id, live_path, locator, saved_passage)

    def _handle_viewer_render_page(self, params: dict[str, Any]) -> dict[str, Any]:
        nb_id = _require_str(params, "notebook_id", max_len=64)
        source_id = _require_str(params, "source_id", max_len=64)
        page = params.get("page", 1)
        if not isinstance(page, int) or isinstance(page, bool) or page < 1:
            raise ProtocolError("invalid_params", "'page' must be a positive integer.")
        zoom = float(params.get("zoom", 1.5))
        if not 0.5 <= zoom <= 4.0:
            raise ProtocolError("invalid_params", "'zoom' must be between 0.5 and 4.0.")
        highlight = _optional_str(params, "highlight", "")
        expected_sha = _optional_str(params, "source_sha256", "")
        saved_passage = _optional_str(params, "passage", "")

        src = self._store.find_source(nb_id, source_id)
        live_path, stale_notice = self._verify_live_source(src, expected_sha)
        if live_path is None:
            return {
                "kind": "text",
                "source_id": src.source_id,
                "title": src.name,
                "locator": f"p. {page}",
                "content": saved_passage,
                "passage_text": saved_passage,
                "stale_notice": stale_notice,
            }
        if live_path.suffix.lower() != ".pdf":
            raise ProtocolError("invalid_params", "render_page requires a PDF source.")
        return self._render_pdf_file(
            src.source_id, live_path, f"p. {page}", page, zoom, highlight, saved_passage
        )

    def _handle_viewer_read_text(self, params: dict[str, Any]) -> dict[str, Any]:
        nb_id = _require_str(params, "notebook_id", max_len=64)
        source_id = _require_str(params, "source_id", max_len=64)
        locator = _optional_str(params, "locator", "")
        expected_sha = _optional_str(params, "source_sha256", "")
        saved_passage = _optional_str(params, "passage", "")

        src = self._store.find_source(nb_id, source_id)
        live_path, stale_notice = self._verify_live_source(src, expected_sha)
        if live_path is None:
            return {
                "kind": "text",
                "source_id": src.source_id,
                "title": src.name,
                "locator": locator,
                "content": saved_passage,
                "passage_text": saved_passage,
                "stale_notice": stale_notice,
            }
        return self._read_non_pdf_file(src.source_id, live_path, locator, saved_passage)

    def _no_sources_study_response(self, kind: str, lang: str) -> dict[str, Any]:
        base = self._no_sources_response(kind, lang)
        return {
            "kind": kind,
            "language": lang,
            "content": base["answer"],
            "reply_kind": "no_sources",
            "notices": base["notices"],
            "citations": [],
            "is_remote_lan": False,
        }

    def _render_pdf_file(
        self,
        source_id: str,
        path: Path,
        locator: str,
        page: int | None,
        zoom: float,
        highlight: str,
        saved_passage: str,
    ) -> dict[str, Any]:
        import pymupdf

        if page is None:
            match = _PAGE_RE.match(locator)
            page = int(match.group(1)) if match else 1
        with pymupdf.open(path) as doc:
            page_count = len(doc)
            if page_count == 0:
                raise ProtocolError("empty_pdf", "PDF document has no pages.")
            clamped = max(1, min(page, page_count))
            pdf_page = doc[clamped - 1]
            highlighted = False
            needle = " ".join(highlight.split())[:180]
            # Strip chunk header prefix like `[pdf] path | p. 1` before searching page text.
            needle = re.sub(r"^\[pdf\]\s+[^|]+\|\s*p\.\s*\d+\s*", "", needle).strip()
            if needle:
                rects = pdf_page.search_for(needle)
                if not rects and len(needle) > 40:
                    rects = pdf_page.search_for(needle[:60])
                if rects:
                    for rect in rects[:12]:
                        annot = pdf_page.add_highlight_annot(rect)
                        annot.set_colors(stroke=(1.0, 0.88, 0.25))
                        annot.update()
                    highlighted = True
            pix = pdf_page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=True)
            rgba_b64 = base64.b64encode(bytes(pix.samples)).decode("ascii")
            page_text = (pdf_page.get_text() or "").strip()
        return {
            "kind": "pdf",
            "source_id": source_id,
            "title": path.name,
            "locator": f"p. {clamped}",
            "page": clamped,
            "page_count": page_count,
            "zoom": float(zoom),
            "width": int(pix.width),
            "height": int(pix.height),
            "rgba_b64": rgba_b64,
            "highlighted": highlighted,
            "passage_text": saved_passage or page_text,
            "page_text": page_text,
            "stale_notice": None,
        }

    def _read_non_pdf_file(
        self, source_id: str, path: Path, locator: str, saved_passage: str
    ) -> dict[str, Any]:
        from src.rag.engine import TABLE_SUFFIXES, read_table

        suffix = path.suffix.lower()
        range_match = _RANGE_RE.match(locator)
        if suffix in TABLE_SUFFIXES:
            frame = read_table(path)
            total_rows = len(frame)
            start_row, end_row = 1, min(total_rows, 60)
            if range_match and range_match.group(1) == "rows":
                start_row = max(1, int(range_match.group(2)))
                end_row = min(total_rows, max(start_row, int(range_match.group(3))))
            view_start = max(1, start_row - 3)
            view_end = min(total_rows, end_row + 3)
            cols = [str(c) for c in frame.columns]
            lines = ["row  | " + " | ".join(cols)]
            lines.append("-" * min(120, len(lines[0])))
            for idx in range(view_start, view_end + 1):
                row = frame.iloc[idx - 1]
                marker = ">" if start_row <= idx <= end_row else " "
                vals = " | ".join(str(row[c]) for c in frame.columns)
                lines.append(f"{marker}{idx:4d} | {vals}")
            return {
                "kind": "text",
                "source_id": source_id,
                "title": path.name,
                "locator": locator or f"rows:{start_row}-{end_row}",
                "start_line": start_row,
                "end_line": end_row,
                "total_lines": total_rows,
                "content": "\n".join(lines),
                "passage_text": saved_passage or "\n".join(lines),
                "stale_notice": None,
            }

        raw = path.read_text(encoding="utf-8", errors="replace")
        lines = raw.splitlines()
        start_line, end_line = 1, len(lines)
        if range_match and range_match.group(1) == "lines":
            start_line = max(1, int(range_match.group(2)))
            end_line = min(len(lines), max(start_line, int(range_match.group(3))))
        numbered = [
            f"{'>' if start_line <= num <= end_line else ' '}{num:4d} | {line}"
            for num, line in enumerate(lines, start=1)
        ]
        return {
            "kind": "text",
            "source_id": source_id,
            "title": path.name,
            "locator": locator or f"lines:1-{len(lines)}",
            "start_line": start_line,
            "end_line": end_line,
            "total_lines": len(lines),
            "content": "\n".join(numbered),
            "passage_text": saved_passage or "\n".join(lines[start_line - 1 : end_line]),
            "stale_notice": None,
        }

    # --- Phase 1 Compatibility Handlers (used by `--verify-bundled-backend`) ---

    def _ensure_proto_example(self) -> Path:
        import shutil

        dst = self._proto_workspace / "data-example"
        if not self._example_dir.is_dir():
            raise ProtocolError("missing_example_corpus", f"Starter corpus not found: {self._example_dir}")
        dst.mkdir(parents=True, exist_ok=True)
        for src_file in sorted(self._example_dir.iterdir()):
            if src_file.is_file() and not src_file.name.startswith("."):
                target = dst / src_file.name
                if not target.exists() or target.stat().st_size != src_file.stat().st_size:
                    shutil.copy2(src_file, target)
        return dst

    def _handle_proto_index_example(self, req_id: str, params: dict[str, Any]) -> dict[str, Any]:
        from src.rag import engine
        from src.rag.paths import CatalogPaths

        embed_model = params.get("embed_model")
        if embed_model is not None and (not isinstance(embed_model, str) or not embed_model.strip()):
            raise ProtocolError("invalid_params", "'embed_model' must be a non-empty string.")
        self._effective_embed_env(embed_model)
        self._progress(req_id, "prepare", "Preparing starter corpus", 0, 2)
        corpus_dir = self._ensure_proto_example()
        paths = CatalogPaths.for_root(self._proto_workspace, data_dir=corpus_dir)

        self._progress(req_id, "index", f"Indexing with {engine.embedding_model()}", 1, 2)
        with self._engine_lock:
            with use_catalog_paths(paths):
                manifest = engine.index_catalog(rebuild=True, data_dir=corpus_dir)

        self._proto_sources.clear()
        sources_out = []
        for idx, item in enumerate(manifest.get("files_indexed", []), start=1):
            rel = str(item.get("path", ""))
            resolved = (self._proto_workspace / rel).resolve()
            if not resolved.is_relative_to(self._proto_workspace.resolve()):
                continue
            sid = f"src-{idx}"
            self._proto_sources[sid] = resolved
            sources_out.append(
                {
                    "source_id": sid,
                    "path": rel,
                    "name": resolved.name,
                    "modality": str(item.get("modality", "text")),
                    "chunks": int(item.get("chunks", 0)),
                }
            )
        self._progress(req_id, "done", "Index ready", 2, 2)
        return {
            "chunk_count": int(manifest.get("chunk_count", 0)),
            "model_name": str(manifest.get("model_name", "")),
            "snapshot_id": str(manifest.get("snapshot_id", "")),
            "sources": sources_out,
        }

    def _handle_proto_ask(self, req_id: str, params: dict[str, Any]) -> dict[str, Any]:
        from src.rag import engine
        from src.rag.paths import CatalogPaths

        question = _require_str(params, "question", max_len=MAX_QUESTION_CHARS)
        k = params.get("k", 5)
        if not isinstance(k, int) or isinstance(k, bool) or not 1 <= k <= 50:
            raise ProtocolError("invalid_params", "'k' must be an integer between 1 and 50.")

        paths = CatalogPaths.for_root(self._proto_workspace, data_dir=self._proto_workspace / "data-example")
        if not paths.db_path.is_file():
            raise ProtocolError("no_index", "Catalog is not indexed yet. Index starter files first.")

        self._progress(req_id, "retrieve", "Searching indexed passages", 0, 1)
        with self._engine_lock:
            with use_catalog_paths(paths):
                answer = engine.answer_question(question, k=k)
        grounded = answer.shown_hits if answer.shown_hits is not None else []
        citations = []
        self._proto_last_hits.clear()
        for slot, hit in enumerate(answer.hits, start=1):
            resolved = (self._proto_workspace / hit.source_path).resolve()
            sid = next((k_id for k_id, p in self._proto_sources.items() if p == resolved), "")
            if not sid and resolved.is_file() and resolved.is_relative_to(self._proto_workspace.resolve()):
                sid = f"src-{len(self._proto_sources) + 1}"
                self._proto_sources[sid] = resolved
            page_m = _PAGE_RE.match(hit.locator)
            entry = {
                "slot": slot,
                "source_id": sid,
                "source_path": hit.source_path,
                "modality": hit.modality,
                "locator": hit.locator,
                "page": int(page_m.group(1)) if page_m else None,
                "similarity": round(float(hit.similarity), 4),
                "quote": engine.short_quote(hit.chunk_text, question),
                "chunk_text": hit.chunk_text,
            }
            self._proto_last_hits[f"{sid}|{hit.locator}"] = entry
            citations.append(entry)
        answer_text = (
            "\n\n".join(
                f'[{i}] "{engine.short_quote(hit.chunk_text, question)}" ({hit.source_path}, {hit.locator})'
                for i, hit in enumerate(grounded[:2], start=1)
            )
            if grounded
            else engine.INSUFFICIENT["es" if answer.language == "es" else "en"]
        )
        self._progress(req_id, "done", "Search complete", 1, 1)
        return {
            "question": question,
            "answer": answer_text,
            "sufficient": bool(answer.sufficient),
            "language": answer.language,
            "decision": str(answer.decision),
            "notice": answer.notice,
            "citations": citations,
        }

    def _handle_proto_view_source(self, params: dict[str, Any]) -> dict[str, Any]:
        source_id = params.get("source_id")
        if not isinstance(source_id, str) or source_id not in self._proto_sources:
            raise ProtocolError("unknown_source", "Requested source does not belong to this notebook.")
        locator = _optional_str(params, "locator", "")
        page = params.get("page")
        if page is not None and (not isinstance(page, int) or isinstance(page, bool) or page < 1):
            raise ProtocolError("invalid_params", "'page' must be a positive integer.")
        zoom = float(params.get("zoom", 1.5))
        if not 0.5 <= zoom <= 4.0:
            raise ProtocolError("invalid_params", "'zoom' must be between 0.5 and 4.0.")
        highlight = _optional_str(params, "highlight", "")
        path = self._proto_sources[source_id]
        cached = self._proto_last_hits.get(f"{source_id}|{locator}")
        if not path.is_file():
            return {
                "kind": "text",
                "source_id": source_id,
                "title": path.name,
                "locator": locator,
                "content": cached["chunk_text"] if cached else "",
                "stale_notice": "Original file is unavailable; showing saved passage.",
            }
        if path.suffix.lower() == ".pdf":
            return self._render_pdf_file(
                source_id, path, locator, page, zoom, highlight, cached["chunk_text"] if cached else ""
            )
        return self._read_non_pdf_file(
            source_id, path, locator, cached["chunk_text"] if cached else ""
        )

    def join_workers(self) -> None:
        for worker in list(self._workers):
            worker.join(timeout=30.0)
        self._workers.clear()


def _run_self_check() -> int:
    """Verify bundled Python + native dependencies import and basic engine checks pass."""
    import duckdb
    import openpyxl
    import pandas
    import pydantic
    import pymupdf
    import torch
    import trafilatura
    import transformers

    from src.rag import engine

    with tempfile.TemporaryDirectory() as tmp:
        pdf_path = Path(tmp) / "check.pdf"
        doc = pymupdf.open()
        page = doc.new_page()
        page.insert_text((72, 72), "Local Catalogue bundled backend check 17 percent.")
        doc.save(pdf_path)
        doc.close()

        with pymupdf.open(pdf_path) as check_doc:
            pix = check_doc[0].get_pixmap(alpha=True)
            assert pix.width > 0 and pix.height > 0

    report = {
        "ok": True,
        "python": platform.python_version(),
        "duckdb": duckdb.__version__,
        "pymupdf": pymupdf.__version__,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "pandas": pandas.__version__,
        "httpx": httpx.__version__,
        "pydantic": pydantic.__version__,
        "openpyxl": openpyxl.__version__,
        "trafilatura": trafilatura.__version__,
        "embed_dim": engine.EMBED_DIM,
    }
    print(json.dumps(report, ensure_ascii=False))
    return 0


def serve(stdin: TextIO, proto_out: TextIO, *, synchronous: bool = False) -> int:
    backend = DesktopBackend(proto_out)

    def execute_request(
        req_id: str, method: str, params: dict[str, Any], cancel_ev: threading.Event | None
    ) -> None:
        try:
            result = backend.dispatch(req_id, method, params, cancel_event=cancel_ev)
            backend.emit(
                {
                    "v": PROTOCOL_VERSION,
                    "id": req_id,
                    "type": "result",
                    "result": result,
                }
            )
        except ProtocolError as exc:
            backend.emit(
                {
                    "v": PROTOCOL_VERSION,
                    "id": req_id,
                    "type": "error",
                    "error": {"code": exc.code, "message": exc.message},
                }
            )
        except Exception as exc:
            _log(f"Unhandled error in request {req_id or '<unknown>'}: {type(exc).__name__}")
            backend.emit(
                {
                    "v": PROTOCOL_VERSION,
                    "id": req_id,
                    "type": "error",
                    "error": {
                        "code": "internal_error",
                        "message": f"{type(exc).__name__}: {exc}",
                    },
                }
            )
        finally:
            if cancel_ev is not None:
                backend.finish_cancel(req_id)

    work_q: queue.Queue[tuple[str, str, dict[str, Any], threading.Event] | None] = queue.Queue()
    worker: threading.Thread | None = None
    if not synchronous:
        def worker_loop() -> None:
            while True:
                item = work_q.get()
                if item is None:
                    work_q.task_done()
                    break
                r_id, r_method, r_params, r_cancel = item
                try:
                    execute_request(r_id, r_method, r_params, r_cancel)
                finally:
                    work_q.task_done()

        worker = threading.Thread(target=worker_loop, daemon=True, name="desktop-worker")
        worker.start()

    while True:
        raw = stdin.readline()
        if not raw:
            break
        line = raw.strip()
        if not line:
            continue
        req_id = ""
        try:
            req_id, method, params = _validate_request(line)
        except ProtocolError as exc:
            backend.emit(
                {
                    "v": PROTOCOL_VERSION,
                    "id": req_id,
                    "type": "error",
                    "error": {"code": exc.code, "message": exc.message},
                }
            )
            continue

        if synchronous or method in _CONTROL_METHODS:
            execute_request(req_id, method, params, None)
        else:
            cancel_ev = backend.register_cancel(req_id)
            work_q.put((req_id, method, params, cancel_ev))
            if method == "shutdown":
                break

        if backend.should_exit:
            break

    if worker is not None:
        work_q.put(None)
        worker.join(timeout=60.0)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m src.rag.desktop_backend")
    parser.add_argument(
        "--self-check",
        action="store_true",
        help="verify native imports and PDF rendering then exit",
    )
    args = parser.parse_args(argv)
    if args.self_check:
        return _run_self_check()

    # Reserve original stdout exclusively for protocol frames; route prints to stderr.
    proto_out = sys.stdout
    sys.stdout = sys.stderr
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    if os.name == "nt":
        # On Windows, importing OpenBLAS/NumPy/PyTorch native DLLs for the first
        # time from a non-main worker thread can deadlock in DllMain under the
        # OS loader lock. Preload core native extensions on the main thread before
        # spawning the background request worker.
        for _mod in ("numpy", "pandas", "duckdb", "pymupdf", "torch"):
            try:
                __import__(_mod)
            except Exception as exc:
                _log(f"Optional Windows preload of {_mod} skipped: {type(exc).__name__}")
    if os.environ.get("LOCAL_CATALOGUE_E2E_TRACE") == "1":
        import faulthandler

        faulthandler.dump_traceback_later(45, repeat=True, file=sys.stderr)
    return serve(sys.stdin, proto_out)


if __name__ == "__main__":
    raise SystemExit(main())
