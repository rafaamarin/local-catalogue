"""Filter finding rows and render a deterministic Markdown note.

No retrieval. A row is kept only when its printed value is inside its quote.
"""

from __future__ import annotations

import csv
import re
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FINDINGS = ROOT / "data" / "processed" / "for_eda" / "pilot_findings.csv"
NOTES_DIR = ROOT / "notes"

TABLE_COLUMNS = (
    "record_id",
    "study_label",
    "group",
    "timepoint",
    "statistic",
    "reported_value",
    "unit_text",
    "definition_used",
    "page_or_table",
    "notes",
)
FINDINGS_CSV_COLUMNS = (
    "record_id",
    "study_label",
    "outcome",
    "group",
    "timepoint",
    "statistic",
    "reported_value",
    "unit_text",
    "definition_used",
    "page_or_table",
    "exact_quote",
    "notes",
)
# These fields keep two rows from being one pooled result. reported_value is
# added only when both rows cite the same quote.
POOL_FIELDS = ("study_label", "definition_used", "unit_text", "group", "timepoint")

__all__ = [
    "DEFAULT_FINDINGS",
    "FINDINGS_CSV_COLUMNS",
    "NOTES_DIR",
    "accept_candidate",
    "group_match",
    "load_findings",
    "note_slug",
    "propose_candidate",
    "propose_from_path",
    "query_findings",
    "render_candidate",
    "render_note",
    "write_note",
]

# A period between digits is a decimal (7.52), not a sentence break.
_SENTENCE_SPLIT = re.compile(r"[?!\r\n]|(?<!\d)\.|\.(?!\d)")
_PERCENT = re.compile(r"\d+(?:[.,]\d+)?%")
_MONTHS = re.compile(r"\d+(?:[.,·]\d+)?\s*months")


def group_match(query: str, group: str) -> bool:
    """True when query is a space-stripped, case-folded substring of group."""
    needle = (query or "").replace(" ", "").casefold()
    haystack = (group or "").replace(" ", "").casefold()
    if not needle:
        return False
    return needle in haystack


def load_findings(path) -> list[dict]:
    with Path(path).open(newline="", encoding="utf-8") as handle:
        rows = [line for line in handle if line.strip() and not line.lstrip().startswith("#")]
    return list(csv.DictReader(rows))


def query_findings(
    rows,
    *,
    outcome=None,
    group=None,
    statistic=None,
    timepoint=None,
) -> tuple[list[dict], list[dict]]:
    accepted: list[dict] = []
    rejected: list[dict] = []
    for row in rows:
        if outcome is not None and _cell(row, "outcome") != outcome:
            continue
        if statistic is not None and _cell(row, "statistic") != statistic:
            continue
        if timepoint is not None and _cell(row, "timepoint") != timepoint:
            continue
        if group is not None and not group_match(group, _cell(row, "group")):
            continue
        if _cell(row, "reported_value") in _cell(row, "exact_quote"):
            accepted.append(row)
        else:
            rejected.append(row)
    return accepted, rejected


def render_note(
    accepted,
    rejected,
    *,
    outcome=None,
    group=None,
    statistic=None,
    timepoint=None,
) -> str:
    flags = _flags(outcome=outcome, group=group, statistic=statistic, timepoint=timepoint)
    lines = [_title(flags), "", "## Question", ""]
    if flags:
        lines.append(_question(flags))
        lines.append("")
    lines.extend(_findings(accepted))
    lines.extend(_do_not_pool(accepted))
    lines.extend(_rejected(rejected))
    return "\n".join(lines).rstrip() + "\n"


def note_slug(*, outcome=None, group=None, statistic=None, timepoint=None) -> str:
    flags = _flags(outcome=outcome, group=group, statistic=statistic, timepoint=timepoint)
    return "-".join(segment.lower().replace(" ", "") for segment in _title_segments(flags))


def propose_candidate(
    page_text: str,
    outcome: str,
    group: str,
    statistic: str,
    timepoint: str,
) -> dict | None:
    """First sentence that names the group token and a percent or months figure."""
    for sentence in _sentences(page_text):
        if not group_match(group, sentence):
            continue
        reported = _first_unit_token(sentence)
        if reported is None:
            continue
        return {
            "outcome": outcome,
            "group": group,
            "statistic": statistic,
            "timepoint": timepoint,
            "reported_value": reported,
            "exact_quote": sentence,
        }
    return None


def accept_candidate(candidate) -> bool:
    """True only when the printed value is a substring of the quote."""
    if not isinstance(candidate, dict):
        return False
    reported = candidate.get("reported_value")
    quote = candidate.get("exact_quote")
    if not isinstance(reported, str) or not isinstance(quote, str):
        return False
    return reported in quote


def render_candidate(candidate: dict) -> str:
    accepted = "yes" if accept_candidate(candidate) else "no"
    lines = [
        "## Candidate",
        "",
        f"- outcome: {_cell(candidate, 'outcome')}",
        f"- group: {_cell(candidate, 'group')}",
        f"- statistic: {_cell(candidate, 'statistic')}",
        f"- timepoint: {_cell(candidate, 'timepoint')}",
        f"- reported_value: {_cell(candidate, 'reported_value')}",
        f"- accepted: {accepted}",
        "",
        *_blockquote(_cell(candidate, "exact_quote")),
        "",
    ]
    return "\n".join(lines)


def propose_from_path(
    path,
    *,
    outcome: str = "",
    group: str = "",
    statistic: str = "",
    timepoint: str = "",
) -> str:
    """Read a UTF-8 page and render a candidate. Does not touch findings."""
    page_text = Path(path).read_text(encoding="utf-8")
    candidate = propose_candidate(page_text, outcome, group, statistic, timepoint)
    if candidate is None:
        return "No candidate.\n"
    return render_candidate(candidate)


def write_note(text: str, *, notes_dir, on: date, slug: str) -> Path:
    directory = Path(notes_dir)
    directory.mkdir(parents=True, exist_ok=True)
    stem = f"{on.isoformat()}-{slug}"
    path = directory / f"{stem}.md"
    suffix = 2
    while path.exists():
        path = directory / f"{stem}-{suffix}.md"
        suffix += 1
    path.write_text(text, encoding="utf-8")
    return path


def _sentences(page_text: str) -> list[str]:
    parts = _SENTENCE_SPLIT.split(page_text or "")
    return [part.strip() for part in parts if part.strip()]


def _first_unit_token(sentence: str) -> str | None:
    found = []
    percent = _PERCENT.search(sentence)
    months = _MONTHS.search(sentence)
    if percent is not None:
        found.append((percent.start(), 0, percent.group(0)))
    if months is not None:
        found.append((months.start(), 1, months.group(0)))
    if not found:
        return None
    found.sort()
    return found[0][2]


def _cell(row: dict, key: str) -> str:
    value = row.get(key)
    if value is None:
        return ""
    return str(value)


def _flags(*, outcome, group, statistic, timepoint) -> list[tuple[str, str]]:
    items: list[tuple[str, str]] = []
    if outcome is not None:
        items.append(("outcome", outcome))
    if group is not None:
        items.append(("group", group))
    if statistic is not None:
        items.append(("statistic", statistic))
    if timepoint is not None:
        items.append(("timepoint", timepoint))
    return items


def _title_segments(flags: list[tuple[str, str]]) -> list[str]:
    return [value for _name, value in flags]


def _title(flags: list[tuple[str, str]]) -> str:
    segments = _title_segments(flags)
    if not segments:
        return "#"
    return "# " + " / ".join(segments)


def _question(flags: list[tuple[str, str]]) -> str:
    return ", ".join(f"{name}={value}" for name, value in flags)


def _md_cell(value: str) -> str:
    return value.replace("\r\n", " ").replace("\n", " ").replace("\r", " ").replace("|", "\\|")


def _table(rows: list[dict]) -> list[str]:
    header = "| " + " | ".join(TABLE_COLUMNS) + " |"
    rule = "| " + " | ".join("---" for _ in TABLE_COLUMNS) + " |"
    body = []
    for row in rows:
        cells = [_md_cell(_cell(row, column)) for column in TABLE_COLUMNS]
        body.append("| " + " | ".join(cells) + " |")
    return [header, rule, *body]


def _blockquote(quote: str) -> list[str]:
    return [f"> {line}" for line in (quote.splitlines() or [""])]


def _findings(accepted: list[dict]) -> list[str]:
    lines = ["## Findings", ""]
    if not accepted:
        lines.append("No rows in the findings table match this query.")
        lines.append("")
        return lines
    lines.extend(_table(accepted))
    lines.append("")
    for row in accepted:
        lines.append(f"### {_cell(row, 'record_id')}")
        lines.append("")
        lines.extend(_blockquote(_cell(row, "exact_quote")))
        lines.append("")
    return lines


def _pair_fields(left: dict, right: dict) -> list[str]:
    fields = [name for name in POOL_FIELDS if _cell(left, name) != _cell(right, name)]
    same_quote = _cell(left, "exact_quote") == _cell(right, "exact_quote")
    if same_quote and _cell(left, "reported_value") != _cell(right, "reported_value"):
        fields.append("reported_value")
    return fields


def _do_not_pool(accepted: list[dict]) -> list[str]:
    lines = ["## Do not pool", ""]
    bullets = []
    for index, left in enumerate(accepted):
        for right in accepted[index + 1:]:
            fields = _pair_fields(left, right)
            if not fields:
                continue
            bullets.append(
                f"- {_cell(left, 'record_id')} vs {_cell(right, 'record_id')}: {', '.join(fields)}"
            )
    lines.append("\n".join(bullets) if bullets else "Nothing to separate.")
    lines.append("")
    return lines


def _rejected(rejected: list[dict]) -> list[str]:
    lines = ["## Rejected", ""]
    if not rejected:
        lines.append("None.")
        lines.append("")
        return lines
    for row in rejected:
        lines.append(f"- {_cell(row, 'record_id')}: reported_value is not in the quote")
    lines.append("")
    return lines
