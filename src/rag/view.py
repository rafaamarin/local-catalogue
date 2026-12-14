"""Terminal view for `python -m src.rag ask`.

`Answer.text` stays the plain record. This module only paints the panel
and the trace cards.
"""

from __future__ import annotations

import shutil
import textwrap
from dataclasses import dataclass
from pathlib import Path

from src.rag.cite import exact_catalog_target, osc8
from src.rag.engine import CLOSING, INSUFFICIENT, Answer, Hit, short_quote, supporting_hits
from src.rag.ranking import Decision, LOW_CONFIDENCE
from src.rag.theme import color_scope, links_enabled, paint, visible_width

BAR_WIDTH = 10
# short_quote keeps this many characters of left context before the anchor.
QUOTE_FOCUS = 80


@dataclass(frozen=True)
class _Row:
    text: str
    role: str | None = None


def render_ask(
    question: str,
    answer: Answer,
    width: int | None = None,
    *,
    color: bool = False,
    root: Path | None = None,
) -> str:
    with color_scope(color):
        if width is None:
            width = shutil.get_terminal_size(fallback=(80, 24)).columns
        width = max(40, int(width))
        lang = "es" if answer.language == "es" else "en"
        title, traces = ("Respuesta", "Trazas") if lang == "es" else ("Answer", "Traces")
        grounded = answer.shown_hits if answer.shown_hits is not None else (
            supporting_hits(question, answer.hits) if answer.sufficient else [])
        grounded = grounded[:2]

        lines = _wrap(question.strip(), width)
        if answer.notice or answer.decision == Decision.LOW:
            lines.extend(paint("warn", line) for line in (answer.notice or LOW_CONFIDENCE).splitlines())
        lines.append("")
        lines.extend(
            _box(
                title,
                _panel_body(question, grounded, lang, width - 4, answer.sufficient),
                width,
            )
        )
        lines.append("")
        lines.append(paint("accent", traces, bold=True))
        for index, hit in enumerate(answer.hits, start=1):
            lines.extend(_card(index, hit, question, width, root))
            if index != len(answer.hits):
                lines.append("")
        return "\n".join(lines)


def _panel_body(
    question: str,
    grounded: list[Hit],
    lang: str,
    inner: int,
    sufficient: bool,
) -> list[_Row]:
    if not sufficient:
        return [_Row(line) for line in _sentences(INSUFFICIENT[lang], inner)]
    if not grounded:
        return [_Row(line) for line in _sentences(CLOSING[lang], inner)]
    body: list[_Row] = []
    for index, hit in enumerate(grounded):
        if index:
            body.append(_Row(""))
        body.extend(
            _Row(line, "quote")
            for line in _wrap_quote(_present_quote(hit.chunk_text, question), inner)
        )
        body.append(_Row(""))
        body.append(_Row(_meta(hit.source_path, hit.locator, inner, hit.similarity), "dim"))
    body.append(_Row(""))
    body.extend(_Row(line) for line in _sentences(CLOSING[lang], inner))
    return body


def _card(
    index: int,
    hit: Hit,
    question: str,
    width: int,
    root: Path | None = None,
) -> list[str]:
    prefix = f"{index}  "
    head = (
        paint("accent", str(index))
        + "  "
        + _bar(hit.similarity)
        + f"  {hit.similarity:.2f}  "
        + paint("dim", hit.modality)
    )
    indent = " " * len(prefix)
    quote_width = max(4, width - len(indent) - 2)
    excerpt = _clip(_present_quote(hit.chunk_text, question), quote_width)
    quote = indent + paint("quote", f'"{excerpt}"')
    meta = indent + paint(
        "dim",
        _linked_meta(hit.source_path, hit.locator, width - len(indent), root),
    )
    return [head, quote, meta]


def _linked_meta(path: str, locator: str, width: int, root: Path | None) -> str:
    plain = _meta(path, locator, width)
    if root is None or not links_enabled():
        return plain
    _relative, uri = exact_catalog_target(path, root)
    if not uri:
        return plain
    label = _path_label(path, locator, width)
    if label and label in plain:
        return plain.replace(label, osc8(uri, label), 1)
    return osc8(uri, plain)


def _path_label(path: str, locator: str, width: int) -> str:
    tail = f" · {locator}"
    room = width - len(tail)
    if room >= 4:
        return _shorten_path(path, room)
    return _shorten_path(path, max(1, width))


def _bar(score: float) -> str:
    filled = round(max(0.0, min(1.0, score)) * BAR_WIDTH)
    blocks = "█" * filled
    track = "░" * (BAR_WIDTH - filled)
    role = "good" if score >= 0.5 else "warn"
    return paint(role, blocks) + paint("rule", track)


def _present_quote(chunk_text: str, question: str) -> str:
    full = " ".join(chunk_text.split())
    excerpt = short_quote(chunk_text, question)
    if not excerpt:
        return ""
    start = full.find(excerpt)
    if start < 0:
        return excerpt
    end = start + len(excerpt)
    if start > 0:
        excerpt = "…" + excerpt
    if end < len(full):
        excerpt = excerpt + "…"
    return excerpt


def _clip(excerpt: str, width: int) -> str:
    if width < 1:
        return ""
    if len(excerpt) <= width:
        return excerpt
    if width == 1:
        return "…"
    focus = min(QUOTE_FOCUS, len(excerpt) - 1)
    start = max(0, focus - width // 2)
    end = start + width
    if end > len(excerpt):
        end = len(excerpt)
        start = max(0, end - width)
    piece = excerpt[start:end]
    if start > 0 and end < len(excerpt):
        piece = "…" + piece[1:-1] + "…"
    elif start > 0:
        piece = "…" + piece[1:]
    else:
        piece = piece[:-1] + "…"
    return piece


def _meta(path: str, locator: str, width: int, similarity: float | None = None) -> str:
    score = "" if similarity is None else f" · {similarity:.2f}"
    tail = f" · {locator}{score}"
    room = width - len(tail)
    if room >= 4:
        line = _shorten_path(path, room) + tail
    else:
        line = _shorten_path(path, max(1, width)) + tail
    if len(line) <= width:
        return line
    if width <= 1:
        return "…"[:width]
    return "…" + line[-(width - 1) :]


def _shorten_path(path: str, max_len: int) -> str:
    if max_len < 1:
        return ""
    if len(path) <= max_len:
        return path
    name = path.rsplit("/", 1)[-1]
    shortened = "…/" + name
    if len(shortened) <= max_len:
        return shortened
    if max_len == 1:
        return "…"
    return "…" + name[-(max_len - 1) :]


def _sentences(text: str, width: int) -> list[str]:
    parts = text.split(". ")
    lines: list[str] = []
    for index, part in enumerate(parts):
        sentence = part if part.endswith(".") or index == len(parts) - 1 else part + "."
        lines.extend(_wrap(sentence, width))
    return lines


def _wrap_quote(excerpt: str, width: int) -> list[str]:
    return _wrap(f'"{excerpt}"', width, subsequent_indent=" ")


def _wrap(text: str, width: int, subsequent_indent: str = "") -> list[str]:
    if width < 1:
        return [text]
    wrapped = textwrap.wrap(
        text,
        width=width,
        subsequent_indent=subsequent_indent,
        break_long_words=True,
        break_on_hyphens=False,
    )
    return wrapped or [""]


def _box(title: str, body: list[_Row], width: int) -> list[str]:
    inner = width - 4
    room = max(1, width - 5)
    label = title[:room]
    dashes = max(0, width - 5 - len(label))
    top = (
        paint("rule", "┌─ ")
        + paint("accent", label, bold=True)
        + paint("rule", f" {'─' * dashes}┐")
    )
    rows = body or [_Row("")]
    middle = [_frame(_paint_fit(row, inner)) for row in rows]
    bottom = paint("rule", "└" + "─" * (width - 2) + "┘")
    return [top, *middle, bottom]


def _paint_fit(row: _Row, inner: int) -> str:
    fitted = _fit(row.text, inner)
    shown = paint(row.role, fitted) if row.role else fitted
    gap = inner - visible_width(shown)
    if gap > 0:
        shown += " " * gap
    return shown


def _frame(content: str) -> str:
    return paint("rule", "│") + " " + content + " " + paint("rule", "│")


def _fit(line: str, inner: int) -> str:
    if len(line) <= inner:
        return line
    if inner <= 1:
        return "…"[:inner]
    return line[: inner - 1] + "…"
