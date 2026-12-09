"""One SQLite file per notebook: rows, FTS5, and sqlite-vec."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from src.notebook.models import embedding_width

_SCHEMA = """
CREATE TABLE IF NOT EXISTS sources (
    id INTEGER PRIMARY KEY,
    title TEXT NOT NULL,
    file_path TEXT NOT NULL,
    is_active INTEGER NOT NULL DEFAULT 1 CHECK (is_active IN (0, 1))
);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY,
    source_id INTEGER NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
    page_num INTEGER NOT NULL,
    content TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS chunks_source_id ON chunks(source_id);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    content,
    content='chunks',
    content_rowid='id'
);
CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
    INSERT INTO chunks_fts(rowid, content) VALUES (new.id, new.content);
END;
CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, content)
    VALUES ('delete', old.id, old.content);
    DELETE FROM chunks_vec WHERE chunk_id = old.id;
END;
CREATE TRIGGER IF NOT EXISTS chunks_au AFTER UPDATE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, content)
    VALUES ('delete', old.id, old.content);
    INSERT INTO chunks_fts(rowid, content) VALUES (new.id, new.content);
END;
"""


def connect(path: str | Path) -> sqlite3.Connection:
    """Open a notebook database with foreign keys and sqlite-vec loaded."""
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    load_vec(conn)
    return conn


def load_vec(conn: sqlite3.Connection) -> None:
    """Load the bundled sqlite-vec extension. Raises if the Mac build cannot."""
    import sqlite_vec

    conn.enable_load_extension(True)
    try:
        sqlite_vec.load(conn)
    finally:
        conn.enable_load_extension(False)


def create_schema(conn: sqlite3.Connection, dim: int | None = None) -> None:
    """Create the four tables. `chunks_vec` uses the embedder's float width."""
    width = embedding_width() if dim is None else dim
    if width < 1:
        raise ValueError("embedding width must be positive")
    conn.executescript(_SCHEMA)
    conn.execute(
        f"CREATE VIRTUAL TABLE IF NOT EXISTS chunks_vec USING vec0("
        f"chunk_id INTEGER PRIMARY KEY, embedding FLOAT[{int(width)}])"
    )
    conn.commit()


def add_source(
    conn: sqlite3.Connection,
    title: str,
    file_path: str,
    *,
    active: bool = True,
) -> int:
    cursor = conn.execute(
        "INSERT INTO sources(title, file_path, is_active) VALUES (?, ?, ?)",
        (title, file_path, 1 if active else 0),
    )
    conn.commit()
    return int(cursor.lastrowid)


def set_source_active(conn: sqlite3.Connection, source_id: int, active: bool) -> None:
    conn.execute(
        "UPDATE sources SET is_active = ? WHERE id = ?",
        (1 if active else 0, source_id),
    )
    conn.commit()


def add_chunk(
    conn: sqlite3.Connection,
    source_id: int,
    page_num: int,
    content: str,
    embedding: list[float] | None = None,
) -> int:
    cursor = conn.execute(
        "INSERT INTO chunks(source_id, page_num, content) VALUES (?, ?, ?)",
        (source_id, page_num, content),
    )
    chunk_id = int(cursor.lastrowid)
    if embedding is not None:
        write_embedding(conn, chunk_id, embedding)
    conn.commit()
    return chunk_id


def write_embedding(
    conn: sqlite3.Connection,
    chunk_id: int,
    embedding: list[float],
) -> None:
    from sqlite_vec import serialize_float32

    conn.execute("DELETE FROM chunks_vec WHERE chunk_id = ?", (chunk_id,))
    conn.execute(
        "INSERT INTO chunks_vec(chunk_id, embedding) VALUES (?, ?)",
        (chunk_id, serialize_float32(embedding)),
    )


def delete_source(conn: sqlite3.Connection, source_id: int) -> None:
    conn.execute("DELETE FROM sources WHERE id = ?", (source_id,))
    conn.commit()
