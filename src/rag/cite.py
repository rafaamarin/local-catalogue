"""Catalog citation targets. No embeddings and no socket."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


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
