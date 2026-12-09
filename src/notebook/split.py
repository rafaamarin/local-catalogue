"""Recursive splitting that keeps headings and a 15% overlap."""

from __future__ import annotations

import re
from dataclasses import dataclass

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$", re.MULTILINE)
_PARAGRAPH_RE = re.compile(r"\n\s*\n")


@dataclass(frozen=True)
class PageText:
    page_num: int
    text: str


@dataclass(frozen=True)
class TextChunk:
    page_num: int
    heading: str | None
    content: str


def overlap_size(chunk_size: int) -> int:
    """Fifteen percent of the target size, rounded to the nearest character."""
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    return int(round(chunk_size * 0.15))


def split_sections(markdown: str) -> list[tuple[str | None, str]]:
    """Split markdown into (heading, section) pairs. The heading line stays in the text."""
    stripped = markdown.strip()
    if not stripped:
        return []
    matches = list(_HEADING_RE.finditer(stripped))
    if not matches:
        return [(None, stripped)]
    sections: list[tuple[str | None, str]] = []
    if matches[0].start() > 0:
        preamble = stripped[: matches[0].start()].strip()
        if preamble:
            sections.append((None, preamble))
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(stripped)
        heading = match.group(2).strip()
        body = stripped[match.start() : end].strip()
        if body:
            sections.append((heading, body))
    return sections


def recursive_split(text: str, chunk_size: int) -> list[str]:
    """Split on headings, then paragraphs, then character windows.

    Successive windows of a piece that is still too long overlap by
    `overlap_size(chunk_size)` characters. A snap to a nearby separator
    may move the cut by that separator.
    """
    cleaned = text.strip()
    if not cleaned:
        return []
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    if len(cleaned) <= chunk_size:
        return [cleaned]
    paragraphs = [part.strip() for part in _PARAGRAPH_RE.split(cleaned) if part.strip()]
    if len(paragraphs) > 1 and all(len(part) <= chunk_size for part in paragraphs):
        return _merge_atoms(paragraphs, chunk_size)
    return _windows(cleaned, chunk_size)


def chunk_pages(pages: list[PageText], *, chunk_size: int = 800) -> list[TextChunk]:
    """Attach each section's page number and heading to every chunk of that section."""
    chunks: list[TextChunk] = []
    for page in pages:
        for heading, section in split_sections(page.text):
            for piece in recursive_split(section, chunk_size):
                chunks.append(
                    TextChunk(page_num=page.page_num, heading=heading, content=piece)
                )
    return chunks


def _windows(text: str, chunk_size: int) -> list[str]:
    overlap = overlap_size(chunk_size)
    parts: list[str] = []
    start = 0
    length = len(text)
    while start < length:
        end = min(length, start + chunk_size)
        if end < length:
            end = _snap(text, start, end)
        piece = text[start:end]
        if piece:
            parts.append(piece)
        if end >= length:
            break
        next_start = end - overlap
        if next_start <= start:
            next_start = end
        start = next_start
    return parts


def _snap(text: str, start: int, end: int) -> int:
    """Move the cut back to a separator when one sits in the last half of the window."""
    window = text[start:end]
    for separator in ("\n\n", "\n", ". ", " "):
        index = window.rfind(separator)
        if index >= len(window) // 2:
            return start + index + len(separator)
    return end


def _merge_atoms(atoms: list[str], chunk_size: int) -> list[str]:
    """Pack short paragraphs. A paragraph that fills a window is already overlapped."""
    if not atoms:
        return []
    overlap = overlap_size(chunk_size)
    merged: list[str] = []
    buffer = ""
    for atom in atoms:
        if len(atom) >= chunk_size:
            if buffer:
                merged.append(buffer)
                buffer = ""
            merged.append(atom)
            continue
        candidate = f"{buffer}\n\n{atom}" if buffer else atom
        if len(candidate) <= chunk_size:
            buffer = candidate
            continue
        if buffer:
            merged.append(buffer)
            tail = buffer[-overlap:] if overlap else ""
            buffer = f"{tail}{atom}" if tail and not atom.startswith(tail) else atom
            if len(buffer) > chunk_size:
                merged.extend(_windows(buffer, chunk_size))
                buffer = ""
        else:
            buffer = atom
    if buffer:
        merged.append(buffer)
    return merged
