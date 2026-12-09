"""Active-source hybrid search, Reciprocal Rank Fusion, and the context packer."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, replace

from src.notebook.schema import connect

RRF_K = 60
PACK_MIN = 5
PACK_MAX = 8
TOKEN_BUDGET = 16384
_TOKEN_CHARS = 4
_WORD_RE = re.compile(r"\w+", re.UNICODE)


@dataclass(frozen=True)
class Retrieved:
    id: int
    source_id: int
    title: str
    page_num: int
    content: str
    score: float


@dataclass(frozen=True)
class PackedContext:
    chunks: tuple[Retrieved, ...]
    token_count: int


def estimate_tokens(text: str) -> int:
    """Character budget the packer itself uses. Four characters, at least one."""
    if not text:
        return 0
    return max(1, (len(text) + _TOKEN_CHARS - 1) // _TOKEN_CHARS)


def block_text(chunk: Retrieved) -> str:
    return (
        f"[Fuente: {chunk.title} | Pág: {chunk.page_num} | ID: {chunk.id}]\n"
        f"{chunk.content}"
    )


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[int]],
    *,
    k: int = RRF_K,
) -> list[tuple[int, float]]:
    """Cormack RRF. Ranks start at 1. A miss in one list adds nothing for that list."""
    scores: dict[int, float] = {}
    order: list[int] = []
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            if item not in scores:
                order.append(item)
                scores[item] = 0.0
            scores[item] += 1.0 / (k + rank)
    order.sort(key=lambda item: scores[item], reverse=True)
    return [(item, scores[item]) for item in order]


def fts_match(query: str) -> str:
    tokens = _WORD_RE.findall(query)
    if not tokens:
        return ""
    return " OR ".join(f'"{token}"' for token in tokens)


def search_fts(conn: object, query: str, *, limit: int = 20) -> list[int]:
    match = fts_match(query)
    if not match:
        return []
    rows = conn.execute(  # type: ignore[attr-defined]
        """
        SELECT chunks.id
        FROM chunks_fts
        JOIN chunks ON chunks.id = chunks_fts.rowid
        JOIN sources ON sources.id = chunks.source_id
        WHERE chunks_fts MATCH ? AND sources.is_active = 1
        ORDER BY bm25(chunks_fts)
        LIMIT ?
        """,
        (match, limit),
    ).fetchall()
    return [int(row[0]) for row in rows]


def search_vec(conn: object, vector: Sequence[float], *, limit: int = 20) -> list[int]:
    active = conn.execute(  # type: ignore[attr-defined]
        """
        SELECT chunks.id
        FROM chunks
        JOIN sources ON sources.id = chunks.source_id
        WHERE sources.is_active = 1
        """
    ).fetchall()
    ids = [int(row[0]) for row in active]
    if not ids:
        return []
    total = int(
        conn.execute("SELECT COUNT(*) FROM chunks_vec").fetchone()[0]  # type: ignore[attr-defined]
    )
    if total < 1:
        return []
    from sqlite_vec import serialize_float32

    # sqlite-vec applies k to the whole table before chunk_id IN. A small k
    # made of only the active rows drops an active hit when closer inactive
    # vectors fill that window.
    placeholders = ",".join("?" * len(ids))
    rows = conn.execute(  # type: ignore[attr-defined]
        f"""
        SELECT chunk_id
        FROM chunks_vec
        WHERE embedding MATCH ? AND k = {total} AND chunk_id IN ({placeholders})
        ORDER BY distance
        """,
        (serialize_float32(list(vector)), *ids),
    ).fetchall()
    return [int(row[0]) for row in rows][:limit]


def hybrid_search(
    conn: object,
    query: str,
    vector: Sequence[float],
    *,
    limit: int = 20,
) -> list[Retrieved]:
    """Fuse vector and BM25 ranks. Inactive sources never enter either list."""
    lexical = search_fts(conn, query, limit=limit)
    dense = search_vec(conn, vector, limit=limit)
    fused = reciprocal_rank_fusion([dense, lexical])[:limit]
    if not fused:
        return []
    scores = {item: score for item, score in fused}
    placeholders = ",".join("?" * len(scores))
    rows = conn.execute(  # type: ignore[attr-defined]
        f"""
        SELECT chunks.id, chunks.source_id, sources.title, chunks.page_num, chunks.content
        FROM chunks
        JOIN sources ON sources.id = chunks.source_id
        WHERE chunks.id IN ({placeholders}) AND sources.is_active = 1
        """,
        tuple(scores),
    ).fetchall()
    by_id = {
        int(row[0]): Retrieved(
            id=int(row[0]),
            source_id=int(row[1]),
            title=str(row[2]),
            page_num=int(row[3]),
            content=str(row[4]),
            score=scores[int(row[0])],
        )
        for row in rows
    }
    return [by_id[item] for item, _score in fused if item in by_id]


def pack_context(
    chunks: Sequence[Retrieved],
    *,
    token_budget: int = TOKEN_BUDGET,
) -> PackedContext:
    """Keep at most 8 chunks. With more than 8 candidates, keep at least 5.

    Fewer than 5 is returned only when fewer active hits exist. Content is
    trimmed from the longest block until the packer's own token count fits.
    """
    if not chunks:
        return PackedContext((), 0)
    cap = min(PACK_MAX, len(chunks))
    floor = PACK_MIN if len(chunks) > PACK_MAX else cap
    chosen = [chunks[index] for index in range(cap)]
    while len(chosen) > floor and _cost(chosen) > token_budget:
        chosen.pop()
    chosen = list(chosen)
    steps = 0
    while chosen and _cost(chosen) > token_budget and steps < 100000:
        steps += 1
        index = max(range(len(chosen)), key=lambda item: len(chosen[item].content))
        content = chosen[index].content
        if not content:
            break
        shrink = max(1, len(content) // 4)
        chosen[index] = replace(chosen[index], content=content[:-shrink])
    return PackedContext(tuple(chosen), _cost(chosen))


def _cost(chunks: Sequence[Retrieved]) -> int:
    return sum(estimate_tokens(block_text(chunk)) for chunk in chunks)


def open_search(path: str, query: str, vector: Sequence[float]) -> list[Retrieved]:
    """Open `path`, run hybrid search, and close the connection."""
    conn = connect(path)
    try:
        return hybrid_search(conn, query, vector)
    finally:
        conn.close()
