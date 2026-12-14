"""Catalog citation targets. No embeddings and no socket."""

from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.rag.draft import SourceRef
    from src.rag.engine import Hit


@dataclass(frozen=True)
class Citation:
    index: int
    path: str
    locator: str
    text: str
    label: str = ""
    target: str = ""


def resolve_catalog_path(name: str, root: Path) -> Path | None:
    """File under `root` for a catalog source name or a findings basename."""
    cleaned = name.strip()
    if not cleaned:
        return None
    root_resolved = Path(root).resolve()
    direct = (root_resolved / cleaned).resolve()
    if _inside(direct, root_resolved) and direct.is_file():
        return direct
    base = Path(cleaned).name
    if not base or base in {".", ".."}:
        return None
    data = root_resolved / "data"
    if not data.is_dir():
        return None
    matches: list[Path] = []
    for dirpath, _dirs, files in os.walk(data):
        if base not in files:
            continue
        found = (Path(dirpath) / base).resolve()
        if _inside(found, root_resolved) and found.is_file():
            matches.append(found)
    if not matches:
        return None
    matches.sort()
    for match in matches:
        if "literature" in match.parts:
            return match
    return matches[0]


def file_uri(path: Path) -> str:
    return Path(path).resolve().as_uri()


def catalog_target(name: str, root: Path) -> tuple[str, str]:
    """Relative posix path and file URI, or two empty strings when unresolved."""
    resolved = resolve_catalog_path(name, root)
    if resolved is None:
        return "", ""
    relative = resolved.relative_to(Path(root).resolve()).as_posix()
    return relative, file_uri(resolved)


def exact_catalog_target(name: str, root: Path) -> tuple[str, str]:
    root = root.resolve()
    path = Path(name)
    if path.is_absolute() or ".." in path.parts:
        return "", ""
    resolved = (root / path).resolve()
    if not _inside(resolved, root) or not resolved.is_file():
        return "", ""
    return path.as_posix(), resolved.as_uri()


def anchor_digest(text: str) -> str:
    body = re.sub(r"^\[(?:pdf|table|text|dataset)\] [^\n]*\n", "", text, count=1)
    return hashlib.sha256(" ".join(body.split()).encode()).hexdigest()


def live_reference(ref: SourceRef, snapshot_id: str | None, root: Path,
                   manifest: dict | None = None) -> tuple[str, Hit] | None:
    from src.rag import engine

    relative, target = exact_catalog_target(ref.path, root)
    if not target or not ref.source_sha256 or not snapshot_id:
        return None
    try:
        with engine.catalog_read() as catalog:
            manifest = manifest if manifest is not None else engine.read_manifest(catalog.open())
            if manifest.get("inputs", {}).get(relative) != ref.source_sha256:
                return None
            if engine._file_hash(root / relative) != ref.source_sha256:
                return None
            candidates = [hit for hit in engine.file_chunks(relative)
                          if anchor_digest(hit.chunk_text) == ref.anchor_sha256]
    except (OSError, RuntimeError, engine.duckdb.Error):
        return None
    if manifest.get("snapshot_id") == snapshot_id:
        candidates = [hit for hit in candidates
                      if hit.chunk_id == ref.chunk_id and hit.locator == ref.locator]
    return (target, candidates[0]) if len(candidates) == 1 else None


def osc8(target: str, label: str) -> str:
    """OSC 8 hyperlink. An OSC 8 emulator opens `target` on a click."""
    if not target or not label:
        return label
    return f"\033]8;;{target}\033\\{label}\033]8;;\033\\"


def document_view(source: str, locator: str, text: str) -> str:
    """Plain document pane: path, locator, then the cited passage."""
    head = f"{source} · {locator}" if locator else source
    return f"{head}\n{text}\n"


def _inside(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True
