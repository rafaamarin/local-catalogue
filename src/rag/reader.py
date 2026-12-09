"""Stdin session over a filtered findings table.

No retrieval, no readline history, and no embedding import. The caller
passes the finding rows, the filter, and the note renderer.
"""

from __future__ import annotations

HELP = (
    "/show N    print quote and notes for finding N from the last query\n"
    "/help      show this help\n"
    "/quit      leave\n"
)
PROMPT = "›\n"
_FIELDS = ("outcome", "group", "statistic", "timepoint")


def run_session(inputs, write, *, rows, query, render) -> int:
    """Read stripped lines until /quit or the iterator ends. Return 0."""
    accepted = None
    write(PROMPT)
    for raw in inputs:
        line = raw.strip()
        if line == "/quit":
            return 0
        if not line:
            write(PROMPT)
            continue
        if line == "/help":
            write(HELP)
        elif line.startswith("/"):
            _command(line, accepted, write)
        else:
            accepted = _query_line(line, rows, query, render, accepted, write)
        write(PROMPT)
    return 0


def _command(line: str, accepted, write) -> None:
    parts = line.split()
    if parts[0] != "/show":
        write("Unknown command. /help lists them.\n")
        return
    if len(parts) != 2:
        write("Usage: /show N\n")
        return
    number = _finding_number(parts[1])
    if number is None:
        write("Usage: /show N\n")
        return
    if accepted is None:
        write("Ask a question first.\n")
        return
    if number < 1 or number > len(accepted):
        write(f"There is no finding {number}. The last answer has {len(accepted)}.\n")
        return
    write(_panel(accepted[number - 1]))


def _query_line(line, rows, query, render, accepted, write):
    parsed = _parse_fields(line)
    if isinstance(parsed, str):
        write(f"Unknown field: {parsed}\n")
        return accepted
    flags = {name: parsed.get(name) for name in _FIELDS}
    found, rejected = query(rows, **flags)
    write(render(found, rejected, **flags))
    return list(found)


def _parse_fields(line: str) -> dict[str, str] | str:
    fields: dict[str, str] = {}
    for token in line.split():
        if "=" not in token:
            return token
        name, value = token.split("=", 1)
        if name not in _FIELDS:
            return name
        fields[name] = value
    return fields


def _finding_number(token: str) -> int | None:
    body = token[1:] if token[:1] in "+-" else token
    if not body.isdecimal():
        return None
    return int(token)


def _panel(row: dict) -> str:
    quote = _cell(row, "exact_quote")
    text = "\n".join(
        (
            f"record_id: {_cell(row, 'record_id')}",
            f"reported_value: {_cell(row, 'reported_value')}",
            f"page_or_table: {_cell(row, 'page_or_table')}",
            f"notes: {_cell(row, 'notes')}",
            "exact_quote:",
            quote,
        )
    )
    if not text.endswith("\n"):
        text += "\n"
    return text


def _cell(row: dict, key: str) -> str:
    value = row.get(key)
    if value is None:
        return ""
    return str(value)
