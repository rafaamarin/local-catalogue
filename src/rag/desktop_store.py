"""Persistent notebook storage, settings, notes, CLI import, and on-prem network validation.

All desktop state lives inside `user_data_dir()` (or `LOCAL_CATALOGUE_DATA_DIR`),
keeping the terminal CLI's repository-root paths untouched.
"""

from __future__ import annotations

import ipaddress
import json
import os
import re
import shutil
import sys
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

from src.rag.engine import TABLE_SUFFIXES, TEXT_SUFFIXES, _file_hash
from src.rag.options import DEFAULT_WRITER_URL, Options
from src.rag.paths import CatalogPaths, user_data_dir

SUPPORTED_SUFFIXES = frozenset({".pdf"} | TABLE_SUFFIXES | TEXT_SUFFIXES)
DEFAULT_EMBED_MODEL = "google/embeddinggemma-2"
EMBED_DISK_MB_ESTIMATE = 650

_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
_NOTEBOOK_ID_RE = re.compile(r"^nb-[0-9a-f]{12}$")
_SOURCE_ID_RE = re.compile(r"^src-[0-9a-f]{12}$")
_NOTE_ID_RE = re.compile(r"^note-[0-9a-f]{12}$")

_LOCAL_WRITER_PROBES: tuple[tuple[str, str], ...] = (
    ("Ollama", "http://127.0.0.1:11434/v1/chat/completions"),
    ("llama.cpp / MLX (8080)", "http://127.0.0.1:8080/v1/chat/completions"),
    ("MLX / OpenAI-local (8000)", "http://127.0.0.1:8000/v1/chat/completions"),
    ("LM Studio (1234)", "http://127.0.0.1:1234/v1/chat/completions"),
)


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _atomic_write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _safe_filename(name: str) -> str:
    cleaned = _SAFE_NAME_RE.sub("_", name.strip()).strip("._")
    return cleaned or "document"


@dataclass
class DesktopSettings:
    language: str = "es"
    theme: str = "system"
    embed_model: str = DEFAULT_EMBED_MODEL
    embed_local_dir: str = ""
    llm_url: str = DEFAULT_WRITER_URL
    llm_model: str = ""
    allow_lan_llm: bool = False
    verify_citations: bool = False
    send_images: bool = False
    profile: str = "mac" if sys.platform == "darwin" else "cpu"
    onboarding_complete: bool = False

    def effective_embed_model(self) -> str:
        if self.embed_local_dir and Path(self.embed_local_dir).is_dir():
            return self.embed_local_dir
        return self.embed_model or DEFAULT_EMBED_MODEL

    def options(self) -> Options:
        base = (
            Options(k=3, history_chars=2000, evidence_chars=4000, context_tokens=8192, max_tokens=256)
            if self.profile == "cpu"
            else Options()
        )
        return Options(
            k=base.k,
            history_chars=base.history_chars,
            evidence_chars=base.evidence_chars,
            context_tokens=base.context_tokens,
            max_tokens=base.max_tokens,
            images=1 if self.send_images else 0,
            verify_citations=bool(self.verify_citations),
        )

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["is_remote_lan"] = is_remote_lan_url(self.llm_url)
        return data

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> DesktopSettings:
        defaults = cls()
        lang = raw.get("language", defaults.language)
        if lang not in ("es", "en"):
            lang = defaults.language
        theme = raw.get("theme", defaults.theme)
        if theme not in ("light", "dark", "system"):
            theme = defaults.theme
        profile = raw.get("profile", defaults.profile)
        if profile not in ("mac", "cpu"):
            profile = defaults.profile
        return cls(
            language=lang,
            theme=theme,
            embed_model=str(raw.get("embed_model") or defaults.embed_model).strip(),
            embed_local_dir=str(raw.get("embed_local_dir") or "").strip(),
            llm_url=str(raw.get("llm_url") or defaults.llm_url).strip(),
            llm_model=str(raw.get("llm_model") or "").strip(),
            allow_lan_llm=bool(raw.get("allow_lan_llm", False)),
            verify_citations=bool(raw.get("verify_citations", False)),
            send_images=bool(raw.get("send_images", False)),
            profile=profile,
            onboarding_complete=bool(raw.get("onboarding_complete", False)),
        )


def _is_loopback_host(host: str) -> bool:
    lowered = host.strip().lower().strip("[]")
    if lowered == "localhost":
        return True
    try:
        return ipaddress.ip_address(lowered).is_loopback
    except ValueError:
        return False


def _is_private_lan_host(host: str) -> bool:
    lowered = host.strip().lower().strip("[]")
    if lowered.endswith(".local") or lowered.endswith(".lan") or "." not in lowered:
        return True
    try:
        addr = ipaddress.ip_address(lowered)
        return addr.is_private or addr.is_link_local or addr.is_loopback
    except ValueError:
        return False


def is_remote_lan_url(url: str) -> bool:
    parsed = urlparse(url.strip())
    host = parsed.hostname or ""
    return bool(host) and not _is_loopback_host(host)


def validate_llm_url(url: str, *, allow_lan: bool) -> tuple[str, bool]:
    """Validate OpenAI-compatible server URL.

    Loopback-only by default. Non-loopback hosts require `allow_lan=True` and
    must be private/internal network addresses (never public cloud endpoints).
    Returns `(normalized_url, is_remote_lan)`.
    """
    cleaned = url.strip()
    parsed = urlparse(cleaned)
    if parsed.scheme not in ("http", "https"):
        raise ValueError("LLM server URL must use http:// or https://.")
    if not parsed.hostname:
        raise ValueError("LLM server URL must include a host.")
    if parsed.username or parsed.password:
        raise ValueError("Do not embed credentials in the server URL.")
    host = parsed.hostname
    if _is_loopback_host(host):
        return cleaned, False
    if not allow_lan:
        raise ValueError(
            "Only local loopback servers (127.0.0.1 / localhost) are allowed by default. "
            "Enable internal LAN server access explicitly in Settings to connect to another host."
        )
    if not _is_private_lan_host(host):
        raise ValueError(
            "Only local or private internal network (LAN) hosts are permitted. "
            "Public cloud endpoints are not allowed."
        )
    return cleaned, True


def models_endpoint_for(chat_url: str) -> str:
    cleaned = chat_url.strip().rstrip("/")
    if cleaned.endswith("/chat/completions"):
        return cleaned[: -len("/chat/completions")] + "/models"
    if cleaned.endswith("/v1"):
        return cleaned + "/models"
    return cleaned + "/v1/models"


def discover_local_writers(*, timeout: float = 0.8) -> list[dict[str, Any]]:
    """Probe standard loopback OpenAI-compatible endpoints without starting any server."""
    found: list[dict[str, Any]] = []
    seen_urls: set[str] = set()
    for label, chat_url in _LOCAL_WRITER_PROBES:
        if chat_url in seen_urls:
            continue
        seen_urls.add(chat_url)
        models_url = models_endpoint_for(chat_url)
        try:
            resp = httpx.get(models_url, timeout=timeout)
            resp.raise_for_status()
            body = resp.json()
        except (httpx.HTTPError, ValueError):
            continue
        raw_models = body.get("data") if isinstance(body, dict) else None
        ids: list[str] = []
        if isinstance(raw_models, list):
            for item in raw_models:
                if isinstance(item, dict) and isinstance(item.get("id"), str) and item["id"].strip():
                    ids.append(item["id"].strip())
        found.append(
            {
                "name": label,
                "chat_url": chat_url,
                "models_url": models_url,
                "models": ids,
            }
        )
    return found


def test_writer_connection(
    url: str,
    *,
    allow_lan: bool,
    model: str = "",
    api_key: str = "",
    timeout: float = 4.0,
) -> dict[str, Any]:
    normalized, is_lan = validate_llm_url(url, allow_lan=allow_lan)
    models_url = models_endpoint_for(normalized)
    headers: dict[str, str] = {}
    if api_key.strip():
        headers["Authorization"] = f"Bearer {api_key.strip()}"
    try:
        resp = httpx.get(models_url, headers=headers, timeout=timeout)
        resp.raise_for_status()
        body = resp.json()
    except httpx.HTTPStatusError as exc:
        return {
            "ok": False,
            "is_remote_lan": is_lan,
            "models": [],
            "message": f"Server returned HTTP {exc.response.status_code}.",
        }
    except (httpx.HTTPError, ValueError):
        return {
            "ok": False,
            "is_remote_lan": is_lan,
            "models": [],
            "message": "Server unreachable at configured URL.",
        }
    raw_models = body.get("data") if isinstance(body, dict) else None
    models: list[str] = []
    if isinstance(raw_models, list):
        for item in raw_models:
            if isinstance(item, dict) and isinstance(item.get("id"), str) and item["id"].strip():
                models.append(item["id"].strip())
    chosen = model.strip()
    if chosen and models and chosen not in models:
        return {
            "ok": False,
            "is_remote_lan": is_lan,
            "models": models,
            "message": f"Connected, but model '{chosen}' is not listed by the server.",
        }
    return {
        "ok": True,
        "is_remote_lan": is_lan,
        "models": models,
        "selected_model": chosen or (models[0] if len(models) == 1 else ""),
        "message": "Connection succeeded.",
    }


@dataclass
class SourceRecord:
    source_id: str
    name: str
    original_path: str
    rel_path: str
    modality: str = "text"
    enabled: bool = True
    status: str = "pending"  # pending | indexing | ready | error
    error: str | None = None
    chunks: int = 0
    bytes: int = 0
    sha256: str = ""
    imported_copy: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> SourceRecord:
        return cls(
            source_id=str(raw["source_id"]),
            name=str(raw["name"]),
            original_path=str(raw["original_path"]),
            rel_path=str(raw["rel_path"]),
            modality=str(raw.get("modality", "text")),
            enabled=bool(raw.get("enabled", True)),
            status=str(raw.get("status", "pending")),
            error=raw.get("error"),
            chunks=int(raw.get("chunks", 0)),
            bytes=int(raw.get("bytes", 0)),
            sha256=str(raw.get("sha256", "")),
            imported_copy=bool(raw.get("imported_copy", False)),
        )


@dataclass
class NoteRecord:
    note_id: str
    title: str
    content: str
    created_at: str
    updated_at: str
    citations: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> NoteRecord:
        return cls(
            note_id=str(raw["note_id"]),
            title=str(raw.get("title", "Untitled note")),
            content=str(raw.get("content", "")),
            created_at=str(raw.get("created_at", _now_iso())),
            updated_at=str(raw.get("updated_at", _now_iso())),
            citations=list(raw.get("citations") or []),
        )


@dataclass
class NotebookMeta:
    notebook_id: str
    name: str
    created_at: str
    updated_at: str
    sources: list[SourceRecord] = field(default_factory=list)
    chunk_count: int = 0
    model_name: str = ""
    snapshot_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "notebook_id": self.notebook_id,
            "name": self.name,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "sources": [s.to_dict() for s in self.sources],
            "chunk_count": self.chunk_count,
            "model_name": self.model_name,
            "snapshot_id": self.snapshot_id,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> NotebookMeta:
        return cls(
            notebook_id=str(raw["notebook_id"]),
            name=str(raw.get("name", "Notebook")),
            created_at=str(raw.get("created_at", _now_iso())),
            updated_at=str(raw.get("updated_at", _now_iso())),
            sources=[SourceRecord.from_dict(item) for item in raw.get("sources") or []],
            chunk_count=int(raw.get("chunk_count", 0)),
            model_name=str(raw.get("model_name", "")),
            snapshot_id=str(raw.get("snapshot_id", "")),
        )


class DesktopStore:
    """Manages desktop settings, isolated notebooks, sources, notes, and CLI copy-imports."""

    def __init__(self, data_root: Path | None = None) -> None:
        self.data_root = (data_root or user_data_dir()).expanduser().resolve()
        self.notebooks_dir = self.data_root / "notebooks"
        self.models_dir = self.data_root / "models"
        self.settings_path = self.data_root / "settings.json"
        self.notebooks_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)

    # --- Settings ---

    def load_settings(self) -> DesktopSettings:
        if not self.settings_path.is_file():
            return DesktopSettings()
        try:
            raw = json.loads(self.settings_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                return DesktopSettings.from_dict(raw)
        except (OSError, ValueError):
            pass
        return DesktopSettings()

    def save_settings(self, settings: DesktopSettings) -> DesktopSettings:
        _atomic_write_json(self.settings_path, settings.to_dict())
        return settings

    def update_settings(self, patch: dict[str, Any]) -> DesktopSettings:
        current = self.load_settings()
        merged = current.to_dict()
        merged.update(patch)
        updated = DesktopSettings.from_dict(merged)
        # Validate URL when user explicitly changes llm_url or disables allow_lan_llm.
        if "llm_url" in patch or "allow_lan_llm" in patch:
            validate_llm_url(updated.llm_url, allow_lan=updated.allow_lan_llm)
        return self.save_settings(updated)

    # --- Notebooks ---

    def _validate_notebook_id(self, notebook_id: str) -> Path:
        if not isinstance(notebook_id, str) or not _NOTEBOOK_ID_RE.fullmatch(notebook_id):
            raise ValueError("Invalid notebook_id.")
        nb_dir = (self.notebooks_dir / notebook_id).resolve()
        if not nb_dir.is_relative_to(self.notebooks_dir.resolve()) or not nb_dir.is_dir():
            raise KeyError(f"Notebook not found: {notebook_id}")
        return nb_dir

    def notebook_dir(self, notebook_id: str) -> Path:
        return self._validate_notebook_id(notebook_id)

    def notebook_paths(self, notebook_id: str) -> CatalogPaths:
        nb_dir = self._validate_notebook_id(notebook_id)
        return CatalogPaths.for_root(nb_dir)

    def load_notebook(self, notebook_id: str) -> NotebookMeta:
        nb_dir = self._validate_notebook_id(notebook_id)
        meta_path = nb_dir / "notebook.json"
        if not meta_path.is_file():
            raise KeyError(f"Notebook metadata missing: {notebook_id}")
        raw = json.loads(meta_path.read_text(encoding="utf-8"))
        return NotebookMeta.from_dict(raw)

    def save_notebook(self, meta: NotebookMeta) -> NotebookMeta:
        nb_dir = self._validate_notebook_id(meta.notebook_id)
        meta.updated_at = _now_iso()
        _atomic_write_json(nb_dir / "notebook.json", meta.to_dict())
        return meta

    def list_notebooks(self) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        if not self.notebooks_dir.is_dir():
            return items
        for entry in sorted(self.notebooks_dir.iterdir()):
            if not entry.is_dir() or not _NOTEBOOK_ID_RE.fullmatch(entry.name):
                continue
            meta_path = entry / "notebook.json"
            if not meta_path.is_file():
                continue
            try:
                meta = NotebookMeta.from_dict(json.loads(meta_path.read_text(encoding="utf-8")))
            except (OSError, ValueError, KeyError):
                continue
            items.append(
                {
                    "notebook_id": meta.notebook_id,
                    "name": meta.name,
                    "created_at": meta.created_at,
                    "updated_at": meta.updated_at,
                    "source_count": len(meta.sources),
                    "ready_count": sum(1 for s in meta.sources if s.status == "ready"),
                    "enabled_count": sum(1 for s in meta.sources if s.enabled),
                    "chunk_count": meta.chunk_count,
                    "model_name": meta.model_name,
                }
            )
        items.sort(key=lambda item: item["updated_at"], reverse=True)
        return items

    def create_notebook(self, name: str) -> NotebookMeta:
        cleaned = name.strip()
        if not cleaned or len(cleaned) > 120:
            raise ValueError("Notebook name must be between 1 and 120 characters.")
        nb_id = f"nb-{uuid.uuid4().hex[:12]}"
        nb_dir = self.notebooks_dir / nb_id
        nb_dir.mkdir(parents=True, exist_ok=True)
        (nb_dir / "rag_index").mkdir(exist_ok=True)
        (nb_dir / "notes").mkdir(exist_ok=True)
        now = _now_iso()
        meta = NotebookMeta(
            notebook_id=nb_id,
            name=cleaned,
            created_at=now,
            updated_at=now,
        )
        _atomic_write_json(nb_dir / "notebook.json", meta.to_dict())
        return meta

    def rename_notebook(self, notebook_id: str, name: str) -> NotebookMeta:
        cleaned = name.strip()
        if not cleaned or len(cleaned) > 120:
            raise ValueError("Notebook name must be between 1 and 120 characters.")
        meta = self.load_notebook(notebook_id)
        meta.name = cleaned
        return self.save_notebook(meta)

    def delete_notebook(self, notebook_id: str) -> None:
        """Delete the notebook directory only. Never deletes any user source file."""
        nb_dir = self._validate_notebook_id(notebook_id)
        shutil.rmtree(nb_dir)

    # --- Sources ---

    def _modality_for_suffix(self, suffix: str) -> str:
        low = suffix.lower()
        if low == ".pdf":
            return "pdf"
        if low in TABLE_SUFFIXES:
            return "table"
        return "text"

    def add_sources(self, notebook_id: str, raw_paths: list[str]) -> dict[str, Any]:
        meta = self.load_notebook(notebook_id)
        existing_originals = {str(Path(s.original_path).resolve()) for s in meta.sources}
        added: list[dict[str, Any]] = []
        skipped: list[dict[str, str]] = []

        candidates: list[Path] = []
        for raw in raw_paths:
            p = Path(raw).expanduser()
            if not p.exists():
                skipped.append({"path": raw, "reason": "not found"})
                continue
            resolved = p.resolve()
            if resolved.is_dir():
                for child in sorted(resolved.rglob("*")):
                    if child.is_file() and not child.name.startswith("."):
                        candidates.append(child)
            elif resolved.is_file():
                candidates.append(resolved)

        for file_path in candidates:
            suffix = file_path.suffix.lower()
            if suffix not in SUPPORTED_SUFFIXES:
                skipped.append({"path": str(file_path), "reason": f"unsupported format {suffix or '(none)'}"})
                continue
            resolved_str = str(file_path.resolve())
            if resolved_str in existing_originals:
                skipped.append({"path": resolved_str, "reason": "already in notebook"})
                continue
            sid = f"src-{uuid.uuid4().hex[:12]}"
            rel = f"sources/{sid}/{_safe_filename(file_path.name)}"
            record = SourceRecord(
                source_id=sid,
                name=file_path.name,
                original_path=resolved_str,
                rel_path=rel,
                modality=self._modality_for_suffix(suffix),
                enabled=True,
                status="pending",
                bytes=file_path.stat().st_size,
            )
            meta.sources.append(record)
            existing_originals.add(resolved_str)
            added.append(record.to_dict())

        self.save_notebook(meta)
        return {
            "notebook_id": notebook_id,
            "added": added,
            "skipped": skipped,
            "sources": [s.to_dict() for s in meta.sources],
        }

    def remove_source(self, notebook_id: str, source_id: str) -> NotebookMeta:
        """Remove a source from notebook metadata without deleting the user's original file."""
        if not _SOURCE_ID_RE.fullmatch(source_id):
            raise ValueError("Invalid source_id.")
        meta = self.load_notebook(notebook_id)
        before = len(meta.sources)
        meta.sources = [s for s in meta.sources if s.source_id != source_id]
        if len(meta.sources) == before:
            raise KeyError(f"Source not found: {source_id}")
        return self.save_notebook(meta)

    def set_source_enabled(self, notebook_id: str, source_id: str, enabled: bool) -> SourceRecord:
        if not _SOURCE_ID_RE.fullmatch(source_id):
            raise ValueError("Invalid source_id.")
        meta = self.load_notebook(notebook_id)
        for src in meta.sources:
            if src.source_id == source_id:
                src.enabled = bool(enabled)
                self.save_notebook(meta)
                return src
        raise KeyError(f"Source not found: {source_id}")

    def find_source(self, notebook_id: str, source_id: str) -> SourceRecord:
        if not _SOURCE_ID_RE.fullmatch(source_id):
            raise ValueError("Invalid source_id.")
        meta = self.load_notebook(notebook_id)
        for src in meta.sources:
            if src.source_id == source_id:
                return src
        raise KeyError(f"Source not found in notebook: {source_id}")

    # --- CLI Catalog Copy-Import ---

    def import_cli_catalog(self, cli_root: Path, name: str = "") -> NotebookMeta:
        """Copy an existing CLI catalog into a new notebook without touching the original."""
        src_root = Path(cli_root).expanduser().resolve()
        if not src_root.is_dir():
            raise ValueError(f"CLI catalog directory not found: {src_root}")
        src_index = src_root / "rag_index"
        src_db = src_index / "catalog.duckdb"
        src_manifest = src_index / "manifest.json"
        if not src_db.is_file():
            raise ValueError(
                f"No CLI index found at {src_db}. Run `python -m src.rag index` first or pick another folder."
            )

        notebook_name = name.strip() or f"Imported · {src_root.name}"
        meta = self.create_notebook(notebook_name)
        nb_dir = self.notebook_dir(meta.notebook_id)
        dst_index = nb_dir / "rag_index"
        dst_index.mkdir(exist_ok=True)

        # Copy DuckDB catalog, manifest, and sessions without altering the original.
        shutil.copy2(src_db, dst_index / "catalog.duckdb")
        if src_manifest.is_file():
            shutil.copy2(src_manifest, dst_index / "manifest.json")
        src_sessions = src_index / "sessions.sqlite3"
        if src_sessions.is_file():
            shutil.copy2(src_sessions, dst_index / "sessions.sqlite3")

        # Read embedded manifest from the copied DuckDB so we never touch the original.
        import duckdb

        with duckdb.connect(str(dst_index / "catalog.duckdb"), read_only=True) as con:
            row = con.execute("SELECT payload FROM catalog_metadata").fetchone()
        manifest = json.loads(row[0]) if row else {}

        inputs = manifest.get("inputs") or {}
        files_indexed = manifest.get("files_indexed") or []
        copied_sources: list[SourceRecord] = []
        for item in files_indexed:
            rel = str(item.get("path", "")).strip()
            if not rel:
                continue
            orig_file = (src_root / rel).resolve()
            if not orig_file.is_relative_to(src_root) or not orig_file.is_file():
                continue
            # Preserve exact relative path inside notebook dir so existing DuckDB source_path & live_reference match!
            dst_file = (nb_dir / rel).resolve()
            if not dst_file.is_relative_to(nb_dir.resolve()):
                continue
            dst_file.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(orig_file, dst_file)
            sid = f"src-{uuid.uuid4().hex[:12]}"
            copied_sources.append(
                SourceRecord(
                    source_id=sid,
                    name=dst_file.name,
                    original_path=str(dst_file),
                    rel_path=rel,
                    modality=str(item.get("modality", "text")),
                    enabled=True,
                    status="ready",
                    chunks=int(item.get("chunks", 0)),
                    bytes=int(item.get("bytes", dst_file.stat().st_size)),
                    sha256=str(inputs.get(rel) or _file_hash(dst_file)),
                    imported_copy=True,
                )
            )

        meta.sources = copied_sources
        meta.chunk_count = int(manifest.get("chunk_count", 0))
        meta.model_name = str(manifest.get("model_name", ""))
        meta.snapshot_id = str(manifest.get("snapshot_id", ""))
        return self.save_notebook(meta)

    # --- Notes ---

    def _notes_path(self, notebook_id: str) -> Path:
        nb_dir = self._validate_notebook_id(notebook_id)
        return nb_dir / "notes" / "notes.json"

    def list_notes(self, notebook_id: str) -> list[NoteRecord]:
        path = self._notes_path(notebook_id)
        if not path.is_file():
            return []
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                notes = [NoteRecord.from_dict(item) for item in raw]
                notes.sort(key=lambda n: n.updated_at, reverse=True)
                return notes
        except (OSError, ValueError, KeyError):
            pass
        return []

    def save_note(
        self,
        notebook_id: str,
        *,
        title: str,
        content: str,
        note_id: str | None = None,
        citations: list[dict[str, Any]] | None = None,
    ) -> NoteRecord:
        cleaned_title = title.strip() or "Untitled note"
        if len(cleaned_title) > 160:
            raise ValueError("Note title must be <= 160 characters.")
        notes = self.list_notes(notebook_id)
        now = _now_iso()
        if note_id:
            if not _NOTE_ID_RE.fullmatch(note_id):
                raise ValueError("Invalid note_id.")
            for existing in notes:
                if existing.note_id == note_id:
                    existing.title = cleaned_title
                    existing.content = content
                    existing.updated_at = now
                    if citations is not None:
                        existing.citations = list(citations)
                    _atomic_write_json(self._notes_path(notebook_id), [n.to_dict() for n in notes])
                    return existing
        record = NoteRecord(
            note_id=f"note-{uuid.uuid4().hex[:12]}",
            title=cleaned_title,
            content=content,
            created_at=now,
            updated_at=now,
            citations=list(citations or []),
        )
        notes.insert(0, record)
        _atomic_write_json(self._notes_path(notebook_id), [n.to_dict() for n in notes])
        return record

    def delete_note(self, notebook_id: str, note_id: str) -> None:
        if not _NOTE_ID_RE.fullmatch(note_id):
            raise ValueError("Invalid note_id.")
        notes = self.list_notes(notebook_id)
        remaining = [n for n in notes if n.note_id != note_id]
        if len(remaining) == len(notes):
            raise KeyError(f"Note not found: {note_id}")
        _atomic_write_json(self._notes_path(notebook_id), [n.to_dict() for n in remaining])

    def export_notes_markdown(
        self,
        notebook_id: str,
        *,
        note_ids: list[str] | None = None,
        out_path: Path | None = None,
    ) -> dict[str, Any]:
        meta = self.load_notebook(notebook_id)
        notes = self.list_notes(notebook_id)
        if note_ids:
            wanted = set(note_ids)
            notes = [n for n in notes if n.note_id in wanted]
        parts = [f"# {meta.name} — Notes\n"]
        for note in notes:
            parts.append(f"## {note.title}\n")
            parts.append(note.content.strip() + "\n")
            if note.citations:
                parts.append("### Sources\n")
                for cit in note.citations:
                    slot = cit.get("slot", "")
                    path = cit.get("source_path") or cit.get("path") or ""
                    loc = cit.get("locator") or ""
                    parts.append(f"- [{slot}] {path} ({loc})")
                parts.append("")
        markdown = "\n".join(parts).strip() + "\n"
        written_path = None
        if out_path is not None:
            target = Path(out_path).expanduser().resolve()
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(markdown, encoding="utf-8")
            written_path = str(target)
        return {"markdown": markdown, "count": len(notes), "written_path": written_path}

    # --- Offline Model Folder Import ---

    def import_model_folder(self, src_folder: Path, *, copy: bool = True) -> dict[str, Any]:
        src = Path(src_folder).expanduser().resolve()
        if not src.is_dir():
            raise ValueError(f"Model directory not found: {src}")
        artifacts = [
            f
            for f in src.iterdir()
            if f.is_file()
            and f.suffix in {".bin", ".json", ".model", ".safetensors", ".txt", ".tiktoken", ".vocab"}
        ]
        if not artifacts or not (src / "config.json").is_file():
            raise ValueError(
                "Selected folder does not look like a Hugging Face model directory (missing config.json or weights)."
            )
        if copy:
            dst_name = _safe_filename(src.name)
            dst = self.models_dir / dst_name
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(src, dst)
            model_path = str(dst)
        else:
            model_path = str(src)
        settings = self.update_settings({"embed_local_dir": model_path})
        return {
            "model_path": model_path,
            "artifact_count": len(artifacts),
            "settings": settings.to_dict(),
        }
