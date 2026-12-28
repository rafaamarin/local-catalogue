"""Configurable data directories for Local Catalogue.

The CLI keeps its repository-root defaults (`ROOT/data`, `ROOT/rag_index`).
The desktop app stores notebooks, indexes, sessions, notes, and settings inside
the OS user data directory (or `LOCAL_CATALOGUE_DATA_DIR` when overridden).
"""

from __future__ import annotations

import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from src.rag.session import SESSION_DB

REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class CatalogPaths:
    root: Path
    data_dir: Path
    index_dir: Path
    db_path: Path
    manifest_path: Path
    sessions_path: Path

    @classmethod
    def for_root(
        cls,
        root: Path,
        *,
        data_dir: Path | None = None,
        index_dir: Path | None = None,
    ) -> CatalogPaths:
        resolved_root = Path(root).expanduser().resolve()
        resolved_data = (
            Path(data_dir).expanduser().resolve()
            if data_dir is not None
            else resolved_root / "data"
        )
        resolved_index = (
            Path(index_dir).expanduser().resolve()
            if index_dir is not None
            else resolved_root / "rag_index"
        )
        return cls(
            root=resolved_root,
            data_dir=resolved_data,
            index_dir=resolved_index,
            db_path=resolved_index / "catalog.duckdb",
            manifest_path=resolved_index / "manifest.json",
            sessions_path=resolved_index / SESSION_DB.name,
        )


def default_cli_paths() -> CatalogPaths:
    """Exact repository-root paths used by the terminal CLI."""
    return CatalogPaths.for_root(REPO_ROOT)


def user_data_dir() -> Path:
    """Per-OS user data directory for desktop notebooks, indexes, sessions, and settings."""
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


@contextmanager
def use_catalog_paths(paths: CatalogPaths) -> Iterator[CatalogPaths]:
    """Temporarily direct `src.rag.engine` at `paths`, restoring prior globals on exit."""
    from src.rag import engine

    with engine._snapshot_lock:
        previous = (
            engine.ROOT,
            engine.DATA_DIR,
            engine.INDEX_DIR,
            engine.DB_PATH,
            engine.MANIFEST_PATH,
        )
        engine._close_snapshot()
        engine.ROOT = paths.root
        engine.DATA_DIR = paths.data_dir
        engine.INDEX_DIR = paths.index_dir
        engine.DB_PATH = paths.db_path
        engine.MANIFEST_PATH = paths.manifest_path
    try:
        yield paths
    finally:
        with engine._snapshot_lock:
            engine._close_snapshot()
            (
                engine.ROOT,
                engine.DATA_DIR,
                engine.INDEX_DIR,
                engine.DB_PATH,
                engine.MANIFEST_PATH,
            ) = previous
