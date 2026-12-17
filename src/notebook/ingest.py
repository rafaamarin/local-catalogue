"""Read a file, split it, embed the chunks, and store them in the notebook."""

from __future__ import annotations

import sqlite3
from collections.abc import Callable, Sequence
from pathlib import Path

from src.notebook.extract import extract_html, extract_pdf, extract_url
from src.notebook.schema import add_chunk, add_source
from src.notebook.split import PageText, TextChunk, chunk_pages

Embedder = Callable[[list[str]], list[list[float]]]


def pages_for_path(path: Path) -> list[PageText]:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return extract_pdf(path)
    if suffix in {".html", ".htm"}:
        return extract_html(path.read_text(encoding="utf-8"))
    if suffix in {".md", ".txt"}:
        return [PageText(page_num=1, text=path.read_text(encoding="utf-8"))]
    raise ValueError(f"unsupported source type: {path.suffix}")


def chunks_for_pages(pages: Sequence[PageText], *, chunk_size: int = 800) -> list[TextChunk]:
    return chunk_pages(list(pages), chunk_size=chunk_size)


def store_chunks(
    conn: sqlite3.Connection,
    *,
    title: str,
    file_path: str,
    chunks: Sequence[TextChunk],
    embed: Embedder,
    active: bool = True,
) -> int:
    source_id = add_source(conn, title, file_path, active=active)
    if not chunks:
        return source_id
    vectors = embed([chunk.content for chunk in chunks])
    if len(vectors) != len(chunks):
        raise ValueError("embedder returned a different number of vectors than chunks")
    for chunk, vector in zip(chunks, vectors, strict=True):
        add_chunk(conn, source_id, chunk.page_num, chunk.content, vector)
    return source_id


def ingest_documents(
    conn: sqlite3.Connection,
    paths: Sequence[Path],
    embed: Embedder,
    *,
    chunk_size: int = 800,
) -> list[int]:
    """Ingest every path, then drop the MLX cache from the embedding batches."""
    try:
        ids: list[int] = []
        for path in paths:
            pages = pages_for_path(Path(path))
            chunks = chunks_for_pages(pages, chunk_size=chunk_size)
            ids.append(
                store_chunks(
                    conn,
                    title=Path(path).stem,
                    file_path=str(path),
                    chunks=chunks,
                    embed=embed,
                )
            )
        return ids
    finally:
        try:
            import mlx.core as mx
        except ImportError:
            pass
        else:
            mx.clear_cache()


def ingest_url(
    conn: sqlite3.Connection,
    url: str,
    embed: Embedder,
    *,
    title: str | None = None,
    chunk_size: int = 800,
) -> int:
    try:
        pages = extract_url(url)
        chunks = chunks_for_pages(pages, chunk_size=chunk_size)
        return store_chunks(
            conn,
            title=title or url,
            file_path=url,
            chunks=chunks,
            embed=embed,
        )
    finally:
        try:
            import mlx.core as mx
        except ImportError:
            pass
        else:
            mx.clear_cache()
