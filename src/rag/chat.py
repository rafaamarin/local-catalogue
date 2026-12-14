"""Persistent terminal session: retrieve, then explain from those fragments.

The loop itself does not import the embedding stack or open a socket.
The caller supplies the turn function, the source list, and reindexing.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.rag.cite import catalog_target, osc8
from src.rag.draft import SourceRef
from src.rag.session import SessionConflict
from src.rag.theme import links_enabled, paint

HELP = (
    "Ask in your own words. Follow-ups can use earlier questions and sources.\n"
    "A findings filter is: outcome=open group=A statistic=percent timepoint=6-month\n"
    "/ask QUESTION  search without the writer\n"
    "/sources   list indexed files\n"
    "/open N    open trace N and print the cited passage\n"
    "/thread    show the current prompt window\n"
    "/sessions  list local conversations\n"
    "/resume NAME  switch to a saved conversation\n"
    "/last      show the latest reply and sources\n"
    "/history [before-id]  show committed turns\n"
    "/new [NAME] start a fresh conversation\n"
    "/guide     how to start the model, ask, and open a citation\n"
    "/index     rebuild the catalog index\n"
    "/help      show this help\n"
    "/quit      leave\n"
)
BANNER = "catalog · /help /quit\n"
PROMPT = "› "
PROGRESS = "Working …"
HOWTO = (
    "How to use this session\n"
    "\n"
    "This session does not start the server. The URL is RAG_LLM_URL.\n"
    "\n"
    "Ask in your own words. A findings filter is optional:\n"
    "outcome=open group=A statistic=percent timepoint=6-month\n"
    "\n"
    "Use /open N on Linux, Windows or macOS. On a Mac with links enabled,\n"
    "Cmd-click the path on a trace card to open the file. /open N opens that file\n"
    "and prints the cited passage. The explanation reads the pages around the passage.\n"
    "\n"
    "/thread prints the turns this session still holds and does not call the model.\n"
    "\n"
    "Answers stay inside the catalog. A figure is shown only when that text is in\n"
    "the pages around the cited passage. This session does not diagnose or\n"
    "recommend treatment.\n"
)
_FINDING_FIELDS = ("outcome", "group", "statistic", "timepoint")


@dataclass
class Trace:
    text: str
    source: str
    locator: str
    label: str = ""
    target: str = ""
    ref: SourceRef | None = None
    snapshot_id: str | None = None
    historical: bool = False


@dataclass
class QueryProgress:
    """idle, then in_progress while a question runs, then finished."""

    state: str = "idle"

    def start(self) -> str:
        self.state = "in_progress"
        return PROGRESS + "\n"

    def finish(self) -> None:
        self.state = "finished"


@dataclass
class Turn:
    text: str
    traces: list[Trace]


def _banner() -> str:
    body = BANNER[:-1] if BANNER.endswith("\n") else BANNER
    return paint("title", "catalog") + paint("dim", body.removeprefix("catalog")) + "\n"


def _prompt() -> str:
    mark, _, pad = PROMPT.partition(" ")
    return paint("accent", mark, bold=True) + " " + pad


def explanation_text(body: str, *, failed: bool = False) -> str:
    shown = paint("warn", body) if failed else body
    return paint("accent", "Explanation", bold=True) + "\n" + shown


def run_chat(inputs, write, *, ask, sources, reindex, opener=None, thread=None, sessions=None, new=None,
             initial_traces=(), revalidate=None, search=None, resume=None, last=None, history=None,
             interactive=True, diagnostic=None) -> int:
    """Read lines until /quit or the iterator ends. Return 0."""
    diagnostic = diagnostic or write
    if interactive:
        write(_banner())
        write(_prompt())
    traces = list(initial_traces)
    try:
        for raw in inputs:
            line = raw.strip()
            if line == "/quit":
                return 0
            if not line:
                if interactive:
                    write(_prompt())
                continue
            try:
                if line == "/help":
                    write(_help())
                elif line == "/sources":
                    write(_ended(sources()))
                elif line == "/index":
                    write(_ended(reindex()))
                    if revalidate:
                        traces = [revalidate(trace) for trace in traces]
                elif line == "/guide":
                    write(_ended(HOWTO))
                elif line == "/sessions" and sessions:
                    write(_ended(sessions()))
                elif (line == "/new" or line.startswith("/new ")) and new:
                    write(_ended(new(line[4:].strip())))
                    traces = []
                elif (line == "/resume" or line.startswith("/resume ")) and resume:
                    name = line[7:].strip()
                    if not name:
                        raise ValueError("Usage: /resume NAME")
                    turn = resume(name)
                    traces = list(turn.traces)
                    write(_ended(turn.text))
                elif line == "/last" and last:
                    turn = last()
                    traces = list(turn.traces)
                    write(_ended(turn.text))
                elif (line == "/history" or line.startswith("/history ")) and history:
                    token = line[8:].strip()
                    if token and (not token.isascii() or not token.isdecimal()):
                        raise ValueError("Usage: /history [before-id]")
                    write(_ended(history(int(token) if token else None)))
                elif line == "/thread":
                    text = thread() if thread is not None else "This session has no turns yet."
                    write(_ended(text))
                elif line.startswith("/ask ") and search:
                    write(_ended(search(line[5:].strip()).text))
                elif line.startswith("/"):
                    traces = _command(line, traces, write, opener, revalidate)
                else:
                    progress = QueryProgress()
                    if interactive:
                        write(_ended(paint("dim", progress.start().rstrip("\n"))))
                    try:
                        turn = ask(line)
                    except KeyboardInterrupt:
                        progress.finish()
                        return 0
                    except SessionConflict as exc:
                        progress.finish()
                        diagnostic(f"{exc}\nQuestion: {line}\n")
                    except Exception as exc:
                        progress.finish()
                        diagnostic(f"{paint('bad', 'Error:')} {exc}\n")
                    else:
                        progress.finish()
                        traces = list(turn.traces)
                        write(_ended(turn.text))
            except (OSError, RuntimeError, ValueError) as exc:
                diagnostic(f"{exc}\n")
            if interactive:
                write(_prompt())
    except KeyboardInterrupt:
        return 0
    return 0


def _help() -> str:
    body = HELP[:-1] if HELP.endswith("\n") else HELP
    suffix = "\n" if HELP.endswith("\n") else ""
    return paint("dim", body) + suffix


def is_findings_line(line: str) -> bool:
    for token in line.split():
        name, sep, _value = token.partition("=")
        if sep and name in _FINDING_FIELDS:
            return True
    return False


def plain_prose(text: str) -> str:
    """Drop markdown markers so an explanation reads as terminal text."""
    lines: list[str] = []
    for raw in text.splitlines():
        line = raw.replace("**", "").replace("`", "").strip()
        if line.startswith("#"):
            line = line.lstrip("#").strip()
        elif line.startswith("- "):
            line = line[2:]
        lines.append(line)
    return "\n".join(lines).strip()


def finding_cards(
    rows: list[dict],
    *,
    root: Path | None = None,
    links: bool = False,
) -> tuple[str, list[Trace]]:
    """Cards for accepted finding rows. No markdown table.

    Without `root` the trace source stays the record id, matching the plain card.
    With `root`, the trace points at the catalog file and the record can be a link.
    """
    if not rows:
        return "No rows in the findings table match this query.", []
    lines: list[str] = []
    traces: list[Trace] = []
    for index, row in enumerate(rows, start=1):
        record = str(row.get("record_id") or "")
        value = str(row.get("reported_value") or "")
        quote = str(row.get("exact_quote") or "")
        locator = str(row.get("page_or_table") or "")
        notes = str(row.get("notes") or "")
        source_file = str(row.get("source_file") or "")
        relative, target = ("", "")
        if root is not None and source_file:
            relative, target = catalog_target(source_file, root)
        record_shown = paint("accent", record)
        if links and target:
            record_shown = osc8(target, record_shown)
        lines.append(
            f"{paint('accent', str(index))}  {record_shown}  {paint('value', value)}"
        )
        lines.append("   " + paint("quote", '"' + quote + '"'))
        lines.append(paint("dim", f"   {locator}  {notes}".rstrip()))
        lines.append("")
        traces.append(
            Trace(
                text=quote,
                source=relative or record,
                locator=locator,
                label=record,
                target=target,
            )
        )
    return "\n".join(lines).rstrip(), traces


def format_sources(manifest: dict) -> str:
    lines = [paint("dim", f"{manifest.get('chunk_count', 0)} chunks")]
    files = list(manifest.get("files_indexed") or [])
    files.sort(key=lambda item: (str(item.get("modality", "")), str(item.get("path", ""))))
    for item in files:
        modality = f"{item.get('modality', ''):8}"
        chunks = f"{int(item.get('chunks', 0)):4}"
        lines.append(f"{paint('dim', modality)} {paint('dim', chunks)}  {item.get('path', '')}")
    return "\n".join(lines)


def _command(line: str, traces: list[Trace], write, opener=None, revalidate=None) -> list[Trace]:
    parts = line.split()
    if parts[0] != "/open":
        write("Unknown command. /help lists them.\n")
        return traces
    if len(parts) != 2 or not parts[1].isdecimal():
        write("Usage: /open N\n")
        return traces
    number = int(parts[1])
    if not traces:
        write("Ask a question first.\n")
        return traces
    if number < 1 or number > len(traces):
        write(f"There is no trace {number}. The last answer has {len(traces)}.\n")
        return traces
    trace = traces[number - 1]
    if revalidate:
        trace = traces[number - 1] = revalidate(trace)
    write(open_document(trace))
    if not trace.target:
        write("No file for this trace.\n")
        return traces
    if opener is None:
        return traces
    try:
        opener(trace.target)
    except Exception:
        write("Could not open the file.\n")
    return traces


def trace_lines(traces: list[Trace]) -> str:
    """Use the same numbering for the prompt, clickable sources and /open."""
    lines = []
    for n, trace in enumerate(traces, 1):
        source = osc8(trace.target, trace.source) if links_enabled() else trace.source
        status = "Historical" if trace.historical else "Read"
        lines.append(f"[{n}] {status} {trace.locator} · {source}")
    return "\n".join(lines)


def open_document(trace: Trace) -> str:
    """Document pane. The passage is plain; the source is a link when enabled."""
    source = paint("accent", trace.source)
    if links_enabled() and trace.target:
        source = osc8(trace.target, source)
    locator = paint("dim", " · " + trace.locator) if trace.locator else ""
    title = "Historical passage · source changed or unavailable" if trace.historical else "Document"
    heading = paint("accent", title, bold=True)
    return f"{heading}\n{source}{locator}\n{trace.text}\n"


def _ended(text: str) -> str:
    if not text:
        return "\n"
    return text if text.endswith("\n") else text + "\n"
