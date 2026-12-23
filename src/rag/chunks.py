"""Split catalog text into chunks without loading the embedding stack.

PDF pages split on headings and tables. Dataset tables group by study_label.
Out-of-scope PDFs are decided from literature_catalog.csv.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

import pandas as pd

# A section body longer than this falls back to a character window.
PDF_CHARS = 1400
PDF_OVERLAP = 180

PRIORITY_COLUMNS = (
    "record_id",
    "study_label",
    "column_name",
    "reported_value",
    "cell_value",
    "doi",
    "title",
    "authors",
    "year",
    "journal",
    "source_file",
)

# The named sections match even when they are not all caps and have no colon.
_HEADING_RE = re.compile(
    r"^(Abstract|Introduction|Methods|Results|Discussion|References)\b"
)
_SPACE_RUN_RE = re.compile(r" {2,}")


def split_text(text: str, size: int, overlap: int) -> list[str]:
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= size:
        return [cleaned]
    parts: list[str] = []
    start = 0
    length = len(cleaned)
    while start < length:
        end = min(length, start + size)
        if end < length:
            cut = cleaned.rfind("\n", start + size // 2, end)
            if cut == -1:
                cut = cleaned.rfind(" ", start + size // 2, end)
            if cut != -1:
                end = cut
        piece = cleaned[start:end].strip()
        if piece:
            parts.append(piece)
        if end >= length:
            break
        next_start = end - overlap
        if next_start <= start:
            next_start = end
        start = next_start
    return parts


def _is_table_line(line: str) -> bool:
    if "\t" in line:
        return True
    return len(_SPACE_RUN_RE.findall(line)) >= 2


def _is_all_caps_line(line: str) -> bool:
    stripped = line.strip()
    if not stripped or len(stripped) > 80:
        return False
    return stripped == stripped.upper() and any(char.isalpha() for char in stripped)


def _is_explicit_heading(line: str) -> bool:
    stripped = line.strip()
    if not stripped or len(stripped) > 80:
        return False
    return stripped.endswith(":") or _HEADING_RE.match(stripped) is not None


def _is_heading_line(line: str) -> bool:
    if _is_explicit_heading(line):
        return True
    stripped = line.strip()
    return _is_all_caps_line(line) and sum(char.isalpha() for char in stripped) >= 4


def _locator(page_number: int, heading: str | None, suffix: str = "") -> str:
    if heading is None:
        base = f"p. {page_number}"
    else:
        base = f"p. {page_number} § {heading}"
    return base + suffix


def _unique_locators(chunks: list[tuple[str, str]]) -> list[tuple[str, str]]:
    # chunk_id is sha1(source|locator). A repeated locator would drop the
    # later window on insert, so only duplicates gain a " cN" suffix.
    used: set[str] = set()
    unique: list[tuple[str, str]] = []
    for locator, body in chunks:
        candidate = locator
        index = 1
        while candidate in used:
            candidate = f"{locator} c{index}"
            index += 1
        used.add(candidate)
        unique.append((candidate, body))
    return unique


def split_page(text: str, page_number: int) -> list[tuple[str, str]]:
    """Split one page on headings and table blocks.

    A table line is not a heading, even when it is short and all caps.
    Otherwise each spaced header row would split the table, and an all-caps
    table would emit no chunks at all.
    """
    lines = text.replace("\x00", " ").splitlines()
    chunks: list[tuple[str, str]] = []
    heading: str | None = None
    heading_emitted = False
    prose: list[str] = []
    index = 0

    def emit_prose() -> None:
        nonlocal prose, heading_emitted
        if not prose:
            return
        body = "\n".join(prose).strip()
        prose = []
        if not body:
            return
        if len(body) > PDF_CHARS:
            parts = split_text(body, PDF_CHARS, PDF_OVERLAP)
        else:
            parts = [body]
        for part in parts:
            chunk_body = f"{heading}\n{part}" if heading else part
            chunks.append((_locator(page_number, heading), chunk_body))
        if heading is not None:
            heading_emitted = True

    def flush_orphan_heading() -> None:
        nonlocal heading, heading_emitted
        if heading is not None and not heading_emitted:
            chunks.append((_locator(page_number, None), heading))
            heading_emitted = True

    while index < len(lines):
        line = lines[index]
        if _is_table_line(line):
            emit_prose()
            table: list[str] = []
            while index < len(lines) and _is_table_line(lines[index]):
                table.append(lines[index])
                index += 1
            body_lines = [heading] if heading else []
            body_lines.extend(table)
            body = "\n".join(body_lines)
            if body.strip():
                chunks.append((_locator(page_number, heading, " table"), body))
                if heading is not None:
                    heading_emitted = True
            continue
        if _is_all_caps_line(line) and not _is_explicit_heading(line):
            end = index
            while (
                end < len(lines)
                and _is_all_caps_line(lines[end])
                and not _is_table_line(lines[end])
                and not _is_explicit_heading(lines[end])
            ):
                end += 1
            has_following_body = any(l.strip() for l in lines[end:])
            if end - index >= 2 or not _is_heading_line(line) or not has_following_body:
                prose.extend(lines[index:end])
                index = end
                continue
        if _is_heading_line(line):
            emit_prose()
            flush_orphan_heading()
            heading = line.strip()
            heading_emitted = False
            index += 1
            continue
        prose.append(line)
        index += 1
    emit_prose()
    flush_orphan_heading()
    return _unique_locators(chunks)


def layout_chunks(blocks: list[tuple], page_number: int) -> list[tuple[str, str]]:
    """Keep coherent PDF paragraphs, including captions before credit lines.

    Line-oriented PDFs fall back to the heading/table splitter. Join soft
    wraps and ignore isolated folios before deciding which strategy to use.
    """
    lines = [b[4].replace("\x00", " ").strip() for b in blocks if b[4].strip()]
    if lines and lines[0] == str(page_number):
        lines.pop(0)

    def clean(text: str) -> str:
        return re.sub(r"\u00ad\s*", "", text)

    if not lines or sum(len(t) >= 120 for t in lines) < len(lines) / 5:
        return split_page(clean("\n".join(lines)), page_number)
    chunks = []
    pending = []
    for i, line in enumerate(lines):
        if len(line) < 100:
            pending.append(line)
            continue
        caption = i + 1 < len(lines) and lines[i + 1].casefold().startswith("credit")
        text = clean("\n".join([*pending, line]))
        pending.clear()
        for part in split_text(text, PDF_CHARS, PDF_OVERLAP):
            chunks.append((_locator(page_number, None, " caption" if caption else ""), part))
    if pending:
        chunks.append((_locator(page_number, None), clean("\n".join(pending))))
    return _unique_locators(chunks)


def render_cell(value: object, limit: int) -> str | None:
    try:
        if pd.isna(value):
            return None
    except TypeError:
        if value is None:
            return None
    text = " ".join(str(value).split())
    if not text or text.lower() == "nan":
        return None
    if len(text) > limit:
        return text[: limit - 3] + "..."
    return text


def format_row(columns: list[str], row: pd.Series, row_number: int) -> str:
    ordered = [col for col in PRIORITY_COLUMNS if col in columns]
    ordered.extend(col for col in columns if col not in ordered)
    parts = [f"row={row_number}"]
    for col in ordered:
        limit = 200 if col in PRIORITY_COLUMNS else 120
        text = render_cell(row[col], limit)
        if text is None:
            continue
        parts.append(f"{col}={text}")
    return " | ".join(parts)


def _study_label(value: object) -> str:
    try:
        if pd.isna(value):
            return ""
    except TypeError:
        if value is None:
            return ""
    return str(value)


def group_study_rows(
    df: pd.DataFrame, source: str, modality: str
) -> list[tuple[str, str]]:
    """One chunk per study_label, in first-seen order.

    ``source`` is the catalog path. The locator is the label, so the path is
    not repeated in the body. Smaller tables return nothing here; the caller
    keeps its row windows. Groups are not character-windowed.
    """
    del source
    if modality != "dataset" or "study_label" not in df.columns:
        return []
    columns = [str(col) for col in df.columns]
    header = "columns: " + ", ".join(columns)
    groups: dict[str, list[str]] = {}
    order: list[str] = []
    for pos, (_, row) in enumerate(df.iterrows(), start=1):
        label = _study_label(row["study_label"])
        if label not in groups:
            groups[label] = []
            order.append(label)
        groups[label].append(format_row(columns, row, pos))
    chunks: list[tuple[str, str]] = []
    for label in order:
        body = header + "\n" + "\n".join(groups[label])
        chunks.append((label, body))
    return chunks


def skipped_as_out_of_scope(pdf_path_name: str, catalog_csv: Path) -> bool:
    """True when the catalog row for this PDF file name has in_scope false.

    Accepts False, false, and FALSE. A PDF with no catalog row stays in scope.
    A missing catalog file has no such row, so it returns False.
    """
    catalog = Path(catalog_csv)
    if not catalog.is_file():
        return False
    name = Path(str(pdf_path_name)).name
    with catalog.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            source = row.get("source_file")
            if source is None or source != name:
                continue
            scope = row.get("in_scope")
            return (scope or "").strip().lower() == "false"
    return False
