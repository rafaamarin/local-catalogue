"""JSON-lines stdio backend for the Local Catalogue native desktop app.

Protocol invariant:
- `stdout` is strictly reserved for newline-delimited UTF-8 JSON protocol frames.
- `sys.stdout` is redirected to `sys.stderr` at startup so no library `print()`
  output can corrupt the protocol stream.
- No TCP/UDP ports are opened for Rust <-> Python communication.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import platform
import re
import sys
import tempfile
from pathlib import Path
from typing import Any, TextIO

PROTOCOL_VERSION = 1
MAX_REQUEST_BYTES = 1024 * 1024  # 1 MiB per JSON line
MAX_QUESTION_CHARS = 8000

_PAGE_RE = re.compile(r"^(?:p\.\s*|page:)(\d+)")
_LINE_RANGE_RE = re.compile(r"^(lines|rows):(\d+)-(\d+)")


class ProtocolError(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def _emit(stream: TextIO, payload: dict[str, Any]) -> None:
    line = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    stream.write(line + "\n")
    stream.flush()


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


def _default_data_root() -> Path:
    override = os.environ.get("LOCAL_CATALOGUE_DATA_DIR", "").strip()
    if override:
        return Path(override).expanduser().resolve()
    home = Path.home()
    if sys.platform == "darwin":
        return home / "Library" / "Application Support" / "local-catalogue"
    if os.name == "nt":
        appdata = os.environ.get("APPDATA", "").strip()
        if appdata:
            return Path(appdata) / "local-catalogue"
        return home / "AppData" / "Roaming" / "local-catalogue"
    xdg = os.environ.get("XDG_DATA_HOME", "").strip()
    if xdg:
        return Path(xdg) / "local-catalogue"
    return home / ".local" / "share" / "local-catalogue"


def _bundled_example_dir() -> Path:
    env_dir = os.environ.get("LOCAL_CATALOGUE_EXAMPLE_DIR", "").strip()
    if env_dir:
        candidate = Path(env_dir).expanduser().resolve()
        if candidate.is_dir():
            return candidate
    repo_root = Path(__file__).resolve().parents[2]
    return repo_root / "data-example"


class PrototypeBackend:
    """Phase 1 risk-prototype backend state using src/rag directly."""

    def __init__(self, proto_out: TextIO) -> None:
        self._out = proto_out
        self._data_root = _default_data_root()
        self._workspace_dir = self._data_root / "prototype"
        self._workspace_dir.mkdir(parents=True, exist_ok=True)
        self._example_dir = _bundled_example_dir()
        self._indexed_sources: dict[str, Path] = {}
        self._last_hits: dict[str, dict[str, Any]] = {}
        self._should_exit = False

    @property
    def should_exit(self) -> bool:
        return self._should_exit

    def _progress(
        self,
        req_id: str,
        stage: str,
        detail: str,
        current: int = 0,
        total: int = 0,
    ) -> None:
        _emit(
            self._out,
            {
                "v": PROTOCOL_VERSION,
                "id": req_id,
                "type": "progress",
                "stage": stage,
                "detail": detail,
                "current": current,
                "total": total,
            },
        )

    def _configure_engine_paths(self, root_dir: Path) -> Any:
        from src.rag import engine

        root_dir = root_dir.resolve()
        index_dir = root_dir / "rag_index"
        index_dir.mkdir(parents=True, exist_ok=True)
        engine._close_snapshot()
        engine.ROOT = root_dir
        engine.DATA_DIR = root_dir / "data-example"
        engine.INDEX_DIR = index_dir
        engine.DB_PATH = index_dir / "catalog.duckdb"
        engine.MANIFEST_PATH = index_dir / "manifest.json"
        return engine

    def _ensure_example_copy(self) -> Path:
        import shutil

        dst = self._workspace_dir / "data-example"
        if not self._example_dir.is_dir():
            raise ProtocolError(
                "missing_example_corpus",
                f"Starter corpus directory not found: {self._example_dir}",
            )
        dst.mkdir(parents=True, exist_ok=True)
        for src_file in sorted(self._example_dir.iterdir()):
            if src_file.is_file() and not src_file.name.startswith("."):
                target = dst / src_file.name
                if not target.exists() or target.stat().st_size != src_file.stat().st_size:
                    shutil.copy2(src_file, target)
        return dst

    def handle(self, req_id: str, method: str, params: dict[str, Any]) -> dict[str, Any]:
        if method == "ping":
            return self._handle_ping()
        if method == "index_example":
            return self._handle_index_example(req_id, params)
        if method == "ask":
            return self._handle_ask(req_id, params)
        if method == "view_source":
            return self._handle_view_source(params)
        if method == "shutdown":
            self._should_exit = True
            return {"ok": True}
        raise ProtocolError("unknown_method", f"Unknown method: {method}")

    def _handle_ping(self) -> dict[str, Any]:
        return {
            "protocol_version": PROTOCOL_VERSION,
            "python_version": platform.python_version(),
            "platform": sys.platform,
            "data_root": str(self._data_root),
            "example_dir": str(self._example_dir),
            "embed_model": os.environ.get("RAG_EMBED_MODEL", "google/embeddinggemma-2"),
        }

    def _handle_index_example(self, req_id: str, params: dict[str, Any]) -> dict[str, Any]:
        embed_model = params.get("embed_model")
        if embed_model is not None:
            if not isinstance(embed_model, str) or not embed_model.strip():
                raise ProtocolError("invalid_params", "'embed_model' must be a non-empty string.")
            os.environ["RAG_EMBED_MODEL"] = embed_model.strip()
        elif not os.environ.get("RAG_EMBED_MODEL", "").strip():
            os.environ["RAG_EMBED_MODEL"] = "google/embeddinggemma-2"

        self._progress(req_id, "prepare", "Preparing starter corpus", 0, 2)
        corpus_dir = self._ensure_example_copy()
        engine = self._configure_engine_paths(self._workspace_dir)

        self._progress(req_id, "index", f"Indexing with {engine.embedding_model()}", 1, 2)
        manifest = engine.index_catalog(rebuild=True, data_dir=corpus_dir)

        self._indexed_sources.clear()
        sources_out: list[dict[str, Any]] = []
        for idx, item in enumerate(manifest.get("files_indexed", []), start=1):
            rel = str(item.get("path", ""))
            resolved = (self._workspace_dir / rel).resolve()
            if not resolved.is_relative_to(self._workspace_dir.resolve()):
                continue
            source_id = f"src-{idx}"
            self._indexed_sources[source_id] = resolved
            sources_out.append(
                {
                    "source_id": source_id,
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

    def _source_id_for_path(self, rel_path: str) -> str:
        resolved = (self._workspace_dir / rel_path).resolve()
        for sid, path in self._indexed_sources.items():
            if path == resolved:
                return sid
        if resolved.is_file() and resolved.is_relative_to(self._workspace_dir.resolve()):
            sid = f"src-{len(self._indexed_sources) + 1}"
            self._indexed_sources[sid] = resolved
            return sid
        return ""

    def _handle_ask(self, req_id: str, params: dict[str, Any]) -> dict[str, Any]:
        question = params.get("question")
        if not isinstance(question, str) or not question.strip():
            raise ProtocolError("invalid_params", "'question' must be a non-empty string.")
        if len(question) > MAX_QUESTION_CHARS:
            raise ProtocolError("invalid_params", "'question' exceeds maximum length.")
        k = params.get("k", 5)
        if not isinstance(k, int) or isinstance(k, bool) or not 1 <= k <= 50:
            raise ProtocolError("invalid_params", "'k' must be an integer between 1 and 50.")

        engine = self._configure_engine_paths(self._workspace_dir)
        if not engine.DB_PATH.exists():
            raise ProtocolError("no_index", "Catalog is not indexed yet. Index starter files first.")

        self._progress(req_id, "retrieve", "Searching indexed passages", 0, 1)
        answer = engine.answer_question(question.strip(), k=k)
        grounded = answer.shown_hits if answer.shown_hits is not None else []

        citations: list[dict[str, Any]] = []
        self._last_hits.clear()
        for slot, hit in enumerate(answer.hits, start=1):
            source_id = self._source_id_for_path(hit.source_path)
            quote = engine.short_quote(hit.chunk_text, question.strip())
            page_match = _PAGE_RE.match(hit.locator)
            page_num = int(page_match.group(1)) if page_match else None
            entry = {
                "slot": slot,
                "source_id": source_id,
                "source_path": hit.source_path,
                "modality": hit.modality,
                "locator": hit.locator,
                "page": page_num,
                "similarity": round(float(hit.similarity), 4),
                "quote": quote,
                "chunk_text": hit.chunk_text,
            }
            self._last_hits[f"{source_id}|{hit.locator}"] = entry
            citations.append(entry)

        if grounded:
            summary_lines = [
                f'[{i}] "{engine.short_quote(hit.chunk_text, question.strip())}" ({hit.source_path}, {hit.locator})'
                for i, hit in enumerate(grounded[:2], start=1)
            ]
            answer_text = "\n\n".join(summary_lines)
        else:
            answer_text = engine.INSUFFICIENT["es" if answer.language == "es" else "en"]

        self._progress(req_id, "done", "Search complete", 1, 1)
        return {
            "question": question.strip(),
            "answer": answer_text,
            "sufficient": bool(answer.sufficient),
            "language": answer.language,
            "decision": str(answer.decision),
            "notice": answer.notice,
            "citations": citations,
        }

    def _handle_view_source(self, params: dict[str, Any]) -> dict[str, Any]:
        source_id = params.get("source_id")
        if not isinstance(source_id, str) or source_id not in self._indexed_sources:
            raise ProtocolError("unknown_source", "Requested source does not belong to this notebook.")
        locator = params.get("locator", "")
        if not isinstance(locator, str):
            raise ProtocolError("invalid_params", "'locator' must be a string.")
        page = params.get("page")
        if page is not None and (not isinstance(page, int) or isinstance(page, bool) or page < 1):
            raise ProtocolError("invalid_params", "'page' must be a positive integer.")
        zoom = params.get("zoom", 1.5)
        if not isinstance(zoom, (int, float)) or isinstance(zoom, bool) or not 0.5 <= float(zoom) <= 4.0:
            raise ProtocolError("invalid_params", "'zoom' must be between 0.5 and 4.0.")
        highlight = params.get("highlight", "")
        if not isinstance(highlight, str):
            raise ProtocolError("invalid_params", "'highlight' must be a string.")

        path = self._indexed_sources[source_id]
        cached_hit = self._last_hits.get(f"{source_id}|{locator}")
        if not path.is_file():
            return {
                "kind": "text",
                "source_id": source_id,
                "title": path.name,
                "locator": locator,
                "content": cached_hit["chunk_text"] if cached_hit else "",
                "stale_notice": "Original file is unavailable; showing saved passage.",
            }

        if path.suffix.lower() == ".pdf":
            return self._render_pdf_page(source_id, path, locator, page, float(zoom), highlight, cached_hit)

        text = path.read_text(encoding="utf-8", errors="replace")
        lines = text.splitlines()
        range_match = _LINE_RANGE_RE.match(locator)
        start_line, end_line = 1, len(lines)
        if range_match:
            start_line = max(1, int(range_match.group(2)))
            end_line = min(len(lines), int(range_match.group(3)))
        rendered_lines = [
            f"{num:4d} | {line}" for num, line in enumerate(lines, start=1)
        ]
        return {
            "kind": "text",
            "source_id": source_id,
            "title": path.name,
            "locator": locator or f"lines:1-{len(lines)}",
            "start_line": start_line,
            "end_line": end_line,
            "total_lines": len(lines),
            "content": "\n".join(rendered_lines),
            "passage_text": cached_hit["chunk_text"] if cached_hit else "\n".join(lines[start_line - 1 : end_line]),
            "stale_notice": None,
        }

    def _render_pdf_page(
        self,
        source_id: str,
        path: Path,
        locator: str,
        page: int | None,
        zoom: float,
        highlight: str,
        cached_hit: dict[str, Any] | None,
    ) -> dict[str, Any]:
        import pymupdf

        if page is None:
            match = _PAGE_RE.match(locator)
            page = int(match.group(1)) if match else 1
        with pymupdf.open(path) as doc:
            page_count = len(doc)
            if page_count == 0:
                raise ProtocolError("empty_pdf", "PDF document has no pages.")
            clamped_page = max(1, min(page, page_count))
            pdf_page = doc[clamped_page - 1]
            highlighted = False
            needle = " ".join(highlight.split())[:180]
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
            "locator": f"p. {clamped_page}",
            "page": clamped_page,
            "page_count": page_count,
            "width": int(pix.width),
            "height": int(pix.height),
            "rgba_b64": rgba_b64,
            "highlighted": highlighted,
            "passage_text": (cached_hit["chunk_text"] if cached_hit else page_text),
            "stale_notice": None,
        }


def _run_self_check() -> int:
    """Verify bundled Python + native dependencies import and basic engine checks pass."""
    import duckdb
    import httpx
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


def serve(stdin: TextIO, proto_out: TextIO) -> int:
    backend = PrototypeBackend(proto_out)
    for raw in stdin:
        line = raw.strip()
        if not line:
            continue
        req_id = ""
        try:
            req_id, method, params = _validate_request(line)
            result = backend.handle(req_id, method, params)
            _emit(
                proto_out,
                {
                    "v": PROTOCOL_VERSION,
                    "id": req_id,
                    "type": "result",
                    "result": result,
                },
            )
        except ProtocolError as exc:
            _emit(
                proto_out,
                {
                    "v": PROTOCOL_VERSION,
                    "id": req_id,
                    "type": "error",
                    "error": {"code": exc.code, "message": exc.message},
                },
            )
        except Exception as exc:
            _log(f"Unhandled error in request {req_id or '<unknown>'}: {type(exc).__name__}: {exc}")
            _emit(
                proto_out,
                {
                    "v": PROTOCOL_VERSION,
                    "id": req_id,
                    "type": "error",
                    "error": {
                        "code": "internal_error",
                        "message": f"{type(exc).__name__}: {exc}",
                    },
                },
            )
        if backend.should_exit:
            break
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
    return serve(sys.stdin, proto_out)


if __name__ == "__main__":
    raise SystemExit(main())
