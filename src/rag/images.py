"""Rendered PDF pages keyed by the same source and page as text evidence."""
from __future__ import annotations

import base64
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import duckdb

from src.rag.ranking import page_key

IMAGE_ALLOWANCE = 1024

if TYPE_CHECKING:
    from src.rag.engine import Hit


@dataclass(frozen=True)
class PageImage:
    citation: int
    page: int
    jpeg: bytes

    def parts(self) -> list[dict]:
        data = base64.b64encode(self.jpeg).decode("ascii")
        return [
            {"type": "text", "text": f"Source [{self.citation}], PDF page {self.page}"},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{data}"}},
        ]


def index_pages(con: duckdb.DuckDBPyConnection, root: Path, sources: set[str]) -> None:
    import pymupdf

    con.execute("""CREATE TABLE page_images(
                   source_path VARCHAR, page INTEGER, jpeg BLOB, image_area DOUBLE, chars INTEGER,
                   PRIMARY KEY (source_path, page))""")
    for source in sorted(sources):
        with pymupdf.open(root / source) as document:
            for page in document:
                scale = 768 / max(page.rect.width, page.rect.height)
                pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
                area = sum(abs(page.rect & pymupdf.Rect(im["bbox"])) for im in page.get_image_info())
                con.execute("INSERT INTO page_images VALUES (?, ?, ?, ?, ?)",
                            [source, page.number + 1, pix.tobytes("jpeg", jpg_quality=78),
                             area / abs(page.rect), len(page.get_text())])


def page_images(anchors: list[Hit], limit: int) -> list[PageImage]:
    from src.rag.engine import connect

    if not limit:
        return []
    images = []
    seen = set()
    with connect(read_only=True) as con:
        if not con.execute("SELECT 1 FROM duckdb_tables() WHERE table_name='page_images'").fetchone():
            return []
        for i, hit in enumerate(anchors, 1):
            source, page = page_key(hit)
            if hit.modality != "pdf" or not page.isdecimal():
                continue
            n = int(page)
            rows = con.execute("""SELECT page, image_area, chars FROM page_images
                                  WHERE source_path=? AND page BETWEEN ? AND ?""",
                               [source, n - 1, n + 1]).fetchall()
            stats = {p: (area, chars) for p, area, chars in rows}
            if n not in stats:
                continue
            # Prefer a picture-heavy facing page for prose-only caption pages.
            facing = n - 1 if n % 2 else n + 1
            if re.search(r"\b(at right|next page|following page)\b", hit.chunk_text, re.I):
                facing = n + 1
            elif re.search(r"\b(at left|previous page)\b", hit.chunk_text, re.I):
                facing = n - 1
            pages = [n]
            if facing in stats and stats[facing][0] >= 0.25 and stats[facing][1] < 400:
                pages = [facing, n] if stats[n][0] < 0.05 else [n, facing]
            for target in pages:
                if (source, target) in seen:
                    continue
                seen.add((source, target))
                jpeg, = con.execute("SELECT jpeg FROM page_images WHERE source_path=? AND page=?",
                                    [source, target]).fetchone()
                images.append(PageImage(i, target, jpeg))
                if len(images) == limit:
                    return images
    return images
