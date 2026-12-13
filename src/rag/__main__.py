"""CLI: python -m src.rag index|ask|draft|chat|eval|check|investigate|read"""

from __future__ import annotations

import argparse
import os
import re
from pathlib import Path

import httpx

from src.rag.draft import Earlier, THREAD_CAP, thread_text
from src.rag.session import Session, resolve, source_hint

_COMPLETION_URL = "http://127.0.0.1:8080/v1/chat/completions"
_CHAT_SUFFIX = "/chat/completions"
_MODEL_REQUIRED = (
    "Set RAG_LLM_MODEL to the model id the server was started with. "
    "The server must already be running."
)
_SERVE_REFUSAL = (
    "This command does not start a server. "
    "Set RAG_LLM_URL to the server that is already running."
)
_TAG_RE = re.compile(r"\[(\d+)\]")


def completion_url() -> str:
    return os.environ.get("RAG_LLM_URL", _COMPLETION_URL)


def completion_model() -> str:
    chosen = os.environ.get("RAG_LLM_MODEL", "").strip()
    if chosen:
        return chosen
    return _loaded_model_id()


def _loaded_model_id() -> str:
    chat = completion_url()
    if not chat.endswith(_CHAT_SUFFIX):
        raise RuntimeError(_MODEL_REQUIRED)
    url = f"{chat[: -len(_CHAT_SUFFIX)]}/models"
    try:
        response = httpx.get(url, timeout=5)
        response.raise_for_status()
        body = response.json()
    except Exception as exc:
        raise RuntimeError(_MODEL_REQUIRED) from exc
    chosen = _listed_model_id(body)
    if chosen is None:
        data = body.get("data") if isinstance(body, dict) else None
        if isinstance(data, list) and len(data) == 0:
            raise RuntimeError(
                "Server /v1/models listed no models. "
                "Set RAG_LLM_MODEL to the model id the server was started with."
            )
        raise RuntimeError(_MODEL_REQUIRED)
    return chosen


def _listed_model_id(body: object) -> str | None:
    """Prefer the one loaded id. One unmarked id is enough. Anything else is unset."""
    if not isinstance(body, dict):
        return None
    data = body.get("data")
    if not isinstance(data, list):
        return None
    ids: list[str] = []
    loaded: list[str] = []
    for item in data:
        if not isinstance(item, dict):
            continue
        model_id = item.get("id")
        if not isinstance(model_id, str) or not model_id.strip():
            continue
        ids.append(model_id)
        if item.get("loaded") is True:
            loaded.append(model_id)
    if len(loaded) == 1:
        return loaded[0]
    if loaded:
        return None
    if len(ids) == 1:
        return ids[0]
    return None


def completion_payload(system: str, user: str) -> dict:
    return {
        "model": completion_model(),
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "max_tokens": 512,
        # MedGemma 2 via mlx-lm otherwise spends the 512-token budget on
        # reasoning and returns content=null (finish_reason=length).
        "chat_template_kwargs": {"enable_thinking": False},
    }


def complete_chat(system: str, user: str) -> str:
    """POST one chat completion to the OpenAI-compatible server already running."""
    payload = completion_payload(system, user)
    response = httpx.post(
        completion_url(),
        json=payload,
        timeout=180,
    )
    response.raise_for_status()
    try:
        content = response.json()["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        raise RuntimeError("The model returned an empty completion.") from None
    if not isinstance(content, str) or content == "":
        raise RuntimeError("The model returned an empty completion.")
    return content


def _remember(recall, question: str, answer: str, cited: tuple[str, ...], hint: str = "") -> None:
    if recall is None:
        return
    recall.remember(Earlier(question, answer, cited, hint))


def _cited_ids(paragraph: str, packed) -> tuple[str, ...]:
    found: list[str] = []
    seen: set[str] = set()
    for match in _TAG_RE.finditer(paragraph):
        index = int(match.group(1))
        if index < 1 or index > len(packed):
            continue
        chunk_id = packed[index - 1].chunk_id
        if chunk_id in seen:
            continue
        seen.add(chunk_id)
        found.append(chunk_id)
    return tuple(found)


def _mentioned_records(answer: str, rows: list) -> tuple[str, ...]:
    found: list[str] = []
    seen: set[str] = set()
    for row in rows:
        record = str(row.get("record_id") or "")
        if not record or record in seen or record not in answer:
            continue
        seen.add(record)
        found.append(record)
    return tuple(found)


def _open_target(target: str) -> None:
    import subprocess
    from urllib.parse import unquote, urlparse

    parsed = urlparse(target)
    if parsed.scheme != "file":
        raise OSError(f"not a file URI: {target}")
    subprocess.run(["open", unquote(parsed.path)], check=True)


def _chat(name: str | None, budget: int) -> int:
    import importlib.util
    import sys

    from src.rag.chat import format_sources, run_chat
    from src.rag.theme import set_enabled, terminal_color

    if importlib.util.find_spec("transformers") is None:
        raise SystemExit("Use the project environment:\n.venv/bin/python -m src.rag chat")
    root = Path(__file__).resolve().parents[2]
    db_path = root / "rag_index" / "catalog.duckdb"
    if not db_path.exists():
        raise SystemExit("No index yet. Run: .venv/bin/python -m src.rag index")
    from src.rag.engine import read_manifest, require_current_index

    try:
        require_current_index(read_manifest())
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from None

    def write(text: str) -> None:
        sys.stdout.write(text)
        sys.stdout.flush()

    def lines():
        try:
            import readline  # noqa: F401
        except ImportError:
            pass
        while True:
            try:
                yield input("")
            except EOFError:
                return
            except KeyboardInterrupt:
                return

    def sources() -> str:
        return format_sources(read_manifest())

    def reindex() -> str:
        from src.rag.engine import index_catalog

        manifest = index_catalog(rebuild=True, data_dir=root / read_manifest()["data_dir"])
        return f"chunk_count={manifest['chunk_count']}"

    color = terminal_color()
    set_enabled(color)
    try:
        recall = Session(root / "rag_index/sessions.sqlite3", name, budget)
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    write(f"Session · {recall.name}\n")
    try:
        return run_chat(
            lines(),
            write,
            ask=lambda line: _chat_turn(line, color=color, root=root, recall=recall),
            sources=sources,
            reindex=reindex,
            opener=_open_target,
            thread=lambda: thread_text(recall.turns),
            sessions=recall.listing,
            new=recall.new,
        )
    finally:
        set_enabled(False)


def _chat_turn(line: str, *, color: bool = False, root: Path | None = None, recall=None):
    from src.rag.chat import Trace, Turn, explanation_text, finding_cards, is_findings_line, plain_prose
    from src.rag.steer import ADVICE_REPLY, advice_request

    if advice_request(line):
        _remember(recall, line, ADVICE_REPLY, ())
        return Turn(explanation_text(ADVICE_REPLY), [])
    if is_findings_line(line):
        return _findings_turn(line, Trace, Turn, finding_cards, plain_prose, color, root, recall)
    return _catalog_turn(line, Trace, Turn, plain_prose, color, root, recall)


def _cited_traces(trace_type, hits, root: Path | None):
    from src.rag.cite import catalog_target

    traces = []
    for hit in hits:
        source, target = hit.source_path, ""
        if root is not None:
            relative, uri = catalog_target(hit.source_path, root)
            if relative:
                source, target = relative, uri
        traces.append(
            trace_type(
                text=hit.chunk_text,
                source=source,
                locator=hit.locator,
                target=target,
            )
        )
    return traces


def _explained(paragraph: str, passage: str, explanation_text) -> str:
    """Answer first. The cited passage stays available underneath."""
    return f"{explanation_text(paragraph)}\n\n{passage}"


def _catalog_turn(
    question: str,
    trace_type,
    turn_type,
    plain,
    color: bool = False,
    root: Path | None = None,
    recall=None,
):
    from src.rag.chat import explanation_text
    from src.rag.draft import (
        READING,
        catalog_readings,
        guard_text,
        pack_hits,
        panel_and_support,
        read_lines,
        reading_message,
    )
    from src.rag.engine import INSUFFICIENT, file_chunks, retrieve
    from src.rag.steer import HYPOTHESIS_LABEL, hypothesis_request, steer_reply
    from src.rag.theme import color_scope, paint

    with color_scope(color):
        query = resolve(question, recall.turns if recall else [])
        hits = retrieve(query, k=8)
        panel, grounded, language = panel_and_support(query, hits, color=color, root=root)
        if not grounded:
            _remember(recall, question, INSUFFICIENT[language], ())
            traces = _cited_traces(trace_type, hits, root)
            body = panel
            if hypothesis_request(question):
                body = f"{explanation_text(HYPOTHESIS_LABEL)}\n\n{panel}"
            return turn_type(body, traces)

        # Prompt [n], the trace cards, and /open N are this packed list:
        # grounded only, at most four, weakest first. Nothing else is openable.
        packed = pack_hits(grounded)
        readings = catalog_readings(packed, file_chunks)
        panel, _, language = panel_and_support(query, packed, color=color, root=root)
        traces = _cited_traces(trace_type, packed, root)
        corpus = "\n".join(reading.text for reading in readings)
        lines = read_lines(readings, root)
        prior = None if recall is None else recall.turns

        def complete() -> str:
            raw = complete_chat(READING, reading_message(question, readings, root, prior))
            return guard_text(plain(raw), corpus, language)

        def shown(paragraph: str, *, failed: bool = False) -> str:
            body = _explained(
                paragraph,
                panel,
                lambda text: explanation_text(text, failed=failed),
            )
            if not lines:
                return body
            return paint("dim", lines) + "\n\n" + body

        try:
            paragraph = steer_reply(question, complete)
        except SystemExit:
            return turn_type(panel, traces)
        except Exception as exc:
            note = f"The model did not answer ({exc.__class__.__name__}: {exc})."
            _remember(recall, question, note, ())
            return turn_type(shown(note, failed=True), traces)
        cited = _cited_ids(paragraph, packed)
        hint = next((source_hint(h) for h in packed if h.chunk_id in cited), "")
        _remember(recall, question, paragraph, cited, hint)
        return turn_type(shown(paragraph), traces)


def _findings_turn(
    line: str,
    _trace_type,
    turn_type,
    cards,
    plain,
    color: bool = False,
    root: Path | None = None,
    recall=None,
):
    from src.rag.chat import explanation_text
    from src.rag.draft import SYSTEM, earlier_block, guard_text, user_message_from_note
    from src.rag.investigate import DEFAULT_FINDINGS, load_findings, query_findings, render_note
    from src.rag.reader import _parse_fields
    from src.rag.steer import steer_reply
    from src.rag.theme import color_scope

    with color_scope(color):
        parsed = _parse_fields(line)
        if isinstance(parsed, str):
            _remember(recall, line, f"Unknown field: {parsed}", ())
            return turn_type(f"Unknown field: {parsed}", [])
        flags = {name: parsed.get(name) for name in ("outcome", "group", "statistic", "timepoint")}
        accepted, rejected = query_findings(load_findings(DEFAULT_FINDINGS), **flags)
        shown, traces = cards(accepted, root=root, links=color)
        if rejected:
            names = ", ".join(str(row.get("record_id") or "") for row in rejected)
            shown = f"{shown}\n\nLeft out, value not in the quote: {names}"
        if not accepted:
            _remember(recall, line, shown, ())
            return turn_type(shown, traces)
        note = render_note(accepted, rejected, **flags)

        def complete() -> str:
            message = user_message_from_note(line, note)
            block = "" if recall is None else earlier_block(recall.turns)
            if block:
                message = f"{block}\n\n{message}"
            raw = complete_chat(SYSTEM, message)
            return guard_text(plain(raw), note, "en")

        try:
            paragraph = steer_reply(line, complete)
        except SystemExit:
            return turn_type(shown, traces)
        except Exception as exc:
            failure = f"The model did not answer ({exc.__class__.__name__}: {exc})."
            _remember(recall, line, failure, _mentioned_records(failure, accepted))
            return turn_type(
                _explained(failure, shown, lambda text: explanation_text(text, failed=True)),
                traces,
            )
        _remember(recall, line, paragraph, _mentioned_records(paragraph, accepted))
        return turn_type(_explained(paragraph, shown, explanation_text), traces)


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m src.rag")
    sub = parser.add_subparsers(dest="cmd", required=True)

    index_parser = sub.add_parser("index", help="rebuild the local catalog index")
    index_parser.add_argument("--data", type=Path, default=None)

    ask_parser = sub.add_parser("ask", help="ask one question against the index")
    ask_parser.add_argument("question")
    ask_parser.add_argument("-k", type=int, default=8)

    draft_parser = sub.add_parser("draft", help="ask, then one paragraph from the local model")
    draft_parser.add_argument("question", nargs="?")
    draft_parser.add_argument("-k", type=int, default=8)
    draft_parser.add_argument("--outcome", default=None, help="exact outcome match on a findings table")
    draft_parser.add_argument("--group", default=None, help="group substring; spaces ignored")
    draft_parser.add_argument("--statistic", default=None, help="exact statistic match")
    draft_parser.add_argument("--timepoint", default=None, help="exact timepoint match")
    draft_parser.add_argument("--findings", type=Path, default=None, help="findings CSV")

    chat_parser = sub.add_parser("chat", help="stay open: retrieve, then explain with the local model")
    chat_parser.add_argument("--guide", action="store_true", help="print the how-to and exit")

    chat_parser.add_argument("--session", help="resume a named local conversation")
    chat_parser.add_argument("--history-chars", type=int, default=os.getenv("RAG_HISTORY_CHARS", THREAD_CAP))

    evaluate = sub.add_parser("eval", help="measure PDF page retrieval without the writer")
    evaluate.add_argument("--set", type=Path)
    evaluate.add_argument("--followups", choices=("raw", "legacy", "resolved"))
    evaluate.add_argument("--k", type=int, default=5, help="MRR and recall cutoff (always fetch at least 5)")
    evaluate.add_argument("--split", choices=("dev", "heldout", "all"), default="dev")
    evaluate.add_argument("--label", help="result filename stem under eval/results/")

    sub.add_parser("check", help="assert retrieval against the example note")

    investigate_parser = sub.add_parser("investigate", help="filter a findings table into a note")
    investigate_parser.add_argument("--outcome", default=None, help="exact outcome match")
    investigate_parser.add_argument("--group", default=None, help="group substring; spaces ignored")
    investigate_parser.add_argument("--statistic", default=None, help="exact statistic match")
    investigate_parser.add_argument("--timepoint", default=None, help="exact timepoint match")
    investigate_parser.add_argument("--findings", type=Path, default=None, help="findings CSV")
    investigate_parser.add_argument("--write", action="store_true", help="write the note under notes/")
    investigate_parser.add_argument(
        "--propose-from",
        type=Path,
        default=None,
        help="propose a candidate from a UTF-8 text file; do not read findings",
    )

    sub.add_parser("read", help="filter a findings table from stdin")

    sub.add_parser("serve", help="refuses: does not start a server")

    args = parser.parse_args()
    if args.cmd == "index":
        from src.rag.engine import index_catalog

        manifest = index_catalog(rebuild=True, data_dir=args.data)
        print(f"chunk_count={manifest['chunk_count']}")
        return
    if args.cmd == "ask":
        from src.rag.engine import answer_question
        from src.rag.theme import terminal_color
        from src.rag.view import render_ask

        answer = answer_question(args.question, k=args.k)
        root = Path(__file__).resolve().parents[2]
        print(render_ask(args.question, answer, color=terminal_color(), root=root))
        return
    if args.cmd == "draft":
        from src.rag.draft import (
            SYSTEM,
            draft_tail,
            guard_text,
            user_message_from_note,
        )

        finding_flags = (args.outcome, args.group, args.statistic, args.timepoint)
        if args.question is None and all(flag is None for flag in finding_flags):
            raise SystemExit("draft needs a question or a findings filter")
        if any(flag is not None for flag in finding_flags):
            from src.rag.investigate import (
                DEFAULT_FINDINGS,
                load_findings,
                query_findings,
                render_note,
            )

            findings_path = args.findings if args.findings is not None else DEFAULT_FINDINGS
            accepted, rejected = query_findings(
                load_findings(findings_path),
                outcome=args.outcome,
                group=args.group,
                statistic=args.statistic,
                timepoint=args.timepoint,
            )
            note = render_note(
                accepted,
                rejected,
                outcome=args.outcome,
                group=args.group,
                statistic=args.statistic,
                timepoint=args.timepoint,
            )
            parts = [
                f"{name}={value}"
                for name, value in (
                    ("outcome", args.outcome),
                    ("group", args.group),
                    ("statistic", args.statistic),
                    ("timepoint", args.timepoint),
                )
                if value is not None
            ]
            from src.rag.engine import is_spanish

            question = args.question or ", ".join(parts)
            print(note, end="", flush=True)
            try:
                raw = complete_chat(SYSTEM, user_message_from_note(question, note))
            except Exception as exc:
                print(draft_tail(f"The model did not answer ({exc.__class__.__name__}: {exc})."))
                return
            paragraph = guard_text(
                raw,
                note,
                "es" if is_spanish(question) else "en",
            )
            print(draft_tail(paragraph))
            return
        from src.rag.steer import ADVICE_REPLY, advice_request

        if advice_request(args.question):
            print(ADVICE_REPLY)
            return
        from src.rag.draft import (
            READING,
            catalog_readings,
            draft_reading,
            guard_text,
            pack_hits,
            panel_and_support,
            reading_message,
        )
        from src.rag.engine import file_chunks, retrieve
        from src.rag.theme import terminal_color

        root = Path(__file__).resolve().parents[2]
        panel, grounded, language = panel_and_support(
            args.question,
            retrieve(args.question, k=args.k),
            color=terminal_color(),
            root=root,
        )
        print(panel, flush=True)
        if not grounded:
            return
        packed = pack_hits(grounded)
        readings = catalog_readings(packed, file_chunks)
        corpus = "\n".join(reading.text for reading in readings)
        try:
            raw = complete_chat(READING, reading_message(args.question, readings, root))
        except Exception as exc:
            print(
                draft_reading(
                    f"The model did not answer ({exc.__class__.__name__}: {exc}).",
                    readings,
                    root,
                )
            )
            return
        paragraph = guard_text(raw, corpus, language)
        print(draft_reading(paragraph, readings, root))
        return
    if args.cmd == "chat":
        if args.guide:
            from src.rag.chat import HOWTO

            print(HOWTO, end="")
            return
        if args.history_chars < 0:
            parser.error("--history-chars cannot be negative")
        raise SystemExit(_chat(args.session, args.history_chars))
    if args.cmd == "eval":
        from src.rag.evaluation import run_eval

        try:
            default = "nasa_followups_v1" if args.followups else "nasa_v1"
            run_eval(args.set or Path(f"eval/{default}.jsonl"), args.split, args.k, args.label, args.followups)
        except (OSError, ValueError, RuntimeError) as exc:
            raise SystemExit(str(exc)) from None
        return
    if args.cmd == "check":
        from src.rag.check import run_check

        run_check()
        return
    if args.cmd == "investigate":
        from src.rag.investigate import propose_from_path

        if args.propose_from is not None:
            print(
                propose_from_path(
                    args.propose_from,
                    outcome="" if args.outcome is None else args.outcome,
                    group="" if args.group is None else args.group,
                    statistic="" if args.statistic is None else args.statistic,
                    timepoint="" if args.timepoint is None else args.timepoint,
                ),
                end="",
            )
            return

        from datetime import date

        from src.rag.investigate import (
            DEFAULT_FINDINGS,
            NOTES_DIR,
            load_findings,
            note_slug,
            query_findings,
            render_note,
            write_note,
        )

        findings_path = args.findings if args.findings is not None else DEFAULT_FINDINGS
        accepted, rejected = query_findings(
            load_findings(findings_path),
            outcome=args.outcome,
            group=args.group,
            statistic=args.statistic,
            timepoint=args.timepoint,
        )
        text = render_note(
            accepted,
            rejected,
            outcome=args.outcome,
            group=args.group,
            statistic=args.statistic,
            timepoint=args.timepoint,
        )
        if args.write:
            path = write_note(
                text,
                notes_dir=NOTES_DIR,
                on=date.today(),
                slug=note_slug(
                    outcome=args.outcome,
                    group=args.group,
                    statistic=args.statistic,
                    timepoint=args.timepoint,
                ),
            )
            print(path)
            return
        print(text, end="")
        return
    if args.cmd == "read":
        import sys

        from src.rag.investigate import (
            DEFAULT_FINDINGS,
            load_findings,
            query_findings,
            render_note,
        )
        from src.rag.reader import run_session

        raise SystemExit(
            run_session(
                sys.stdin,
                sys.stdout.write,
                rows=load_findings(DEFAULT_FINDINGS),
                query=query_findings,
                render=render_note,
            )
        )
    if args.cmd == "serve":
        raise SystemExit(
            _SERVE_REFUSAL
        )
    raise SystemExit(f"unknown command {args.cmd}")


if __name__ == "__main__":
    main()
