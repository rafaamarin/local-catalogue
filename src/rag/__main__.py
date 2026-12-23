"""CLI: python -m src.rag index|ask|draft|chat|eval|check|investigate|read"""

from __future__ import annotations

import argparse
import os
import re
from dataclasses import replace
from collections.abc import Sequence
from typing import TYPE_CHECKING
from pathlib import Path

import httpx

from src.rag.draft import Completion, Earlier, Reply, SourceRef, thread_text
from src.rag.options import Options, add_options, options, writer_url
from src.rag.session import (
    Request,
    Session,
    active_chat,
    maintain,
    session_db,
    source_hint,
    split_query,
    subject_for,
)

if TYPE_CHECKING:
    from src.rag.images import PageImage

_CHAT_SUFFIX = "/chat/completions"
_MODEL_REQUIRED = (
    "Set RAG_LLM_MODEL to the model id the server was started with. "
    "The server must already be running."
)
_SERVE_REFUSAL = (
    "This command does not start a server. "
    "Set RAG_LLM_URL to the server that is already running."
)


def completion_url() -> str:
    return writer_url()


def completion_model() -> str:
    chosen = os.environ.get("RAG_LLM_MODEL", "").strip()
    if chosen:
        return chosen
    return _loaded_model_id()


def _models() -> object:
    chat = completion_url()
    if not chat.endswith(_CHAT_SUFFIX):
        raise RuntimeError(_MODEL_REQUIRED)
    url = f"{chat[: -len(_CHAT_SUFFIX)]}/models"
    try:
        response = httpx.get(url, timeout=5)
        response.raise_for_status()
        return response.json()
    except (httpx.HTTPError, ValueError) as exc:
        raise RuntimeError("Writer unreachable at RAG_LLM_URL. Check the configured server.") from exc


def _loaded_model_id() -> str:
    try:
        body = _models()
    except RuntimeError as exc:
        raise RuntimeError(f"{exc} {_MODEL_REQUIRED}") from None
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


def completion_payload(system: str, user: str, limits: Options = Options(),
                       images: Sequence[PageImage] = ()) -> dict:
    if len(system.encode()) + len(user.encode()) > limits.input_bytes:
        raise ValueError("Prompt exceeds the input budget. Increase --context-tokens.")
    content: str | list[dict] = user
    if images:
        content = [{"type": "text", "text": user}]
        for image in images:
            content.extend(image.parts())
    return {
        "model": completion_model(),
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": content},
        ],
        "max_tokens": limits.max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
    }


def complete_chat(system: str, user: str, limits: Options = Options(),
                  images: Sequence[PageImage] = ()) -> Completion:
    """POST one chat completion to the OpenAI-compatible server already running."""
    payload = completion_payload(system, user, limits, images)
    response = httpx.post(
        completion_url(),
        json=payload,
        timeout=180,
    )
    response.raise_for_status()
    try:
        choice = response.json()["choices"][0]
        content = choice["message"]["content"]
    except (KeyError, IndexError, TypeError):
        raise RuntimeError("The model returned an empty completion.") from None
    finish = choice.get("finish_reason")
    if not isinstance(content, str) or not content.strip():
        if finish == "length":
            raise RuntimeError("Writer stopped at its length limit without returning text.")
        raise RuntimeError("The model returned an empty completion.")
    return Completion(content, finish)


def _remember(recall, question: str, answer: str, cited: tuple[str, ...], hint: str = "",
              *, request: Request | None = None, kind: str = "",
              refs: tuple[SourceRef, ...] = (), snapshot_id: str | None = None, search_text: str = "") -> None:
    if recall is None:
        return
    turn = Earlier(question, answer, cited, hint, kind, refs, snapshot_id, search_text)
    if request is None:
        recall.remember(turn)
    else:
        recall.remember(turn, request)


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
    import sys
    from urllib.parse import urlparse
    from urllib.request import url2pathname

    parsed = urlparse(target)
    if parsed.scheme != "file" or parsed.netloc not in ("", "localhost"):
        raise OSError("Expected a local file URI.")
    path = url2pathname(parsed.path)
    if sys.platform == "win32":
        os.startfile(path)
    else:
        subprocess.run(["open" if sys.platform == "darwin" else "xdg-open", path], check=True)


def _writer_failure(exc: Exception) -> str:
    # HTTP exceptions can include the complete configured URL.
    if isinstance(exc, httpx.HTTPStatusError):
        reason = f"HTTP {exc.response.status_code}"
    elif isinstance(exc, (httpx.HTTPError, httpx.InvalidURL)):
        reason = "writer unreachable"
    else:
        reason = str(exc)
    return f"The model did not answer ({type(exc).__name__}: {reason})."


def _start(data: Path | None, name: str | None, limits: Options) -> int:
    import shlex

    from src.rag import engine

    if engine.DB_PATH.exists():
        manifest = engine.read_manifest()
        scope = engine.ROOT / manifest["data_dir"]
        if data is not None and data.resolve() != scope.resolve():
            raise ValueError(f"Existing catalog uses {manifest['data_dir']}. "
                             "Use index --data explicitly to change scope.")
        os.environ.setdefault("RAG_EMBED_MODEL", manifest["model_name"])
        engine.require_current_index(manifest)
        if engine.input_fingerprints(scope) != manifest["inputs"]:
            command = shlex.quote(manifest["data_dir"])
            print(f"Catalog inputs changed. Rebuild with /index or python -m src.rag index --data {command}.")
    else:
        scope = data if data is not None else engine.ROOT / "data-example"
        os.environ.setdefault("RAG_EMBED_MODEL", "google/embeddinggemma-2")
        print(f"Indexing {engine.rel_path(scope)} with {engine.embedding_model()}.", flush=True)
        engine.index_catalog(data_dir=scope)
    try:
        body = _models()
        if not os.getenv("RAG_LLM_MODEL", "").strip() and _listed_model_id(body) is None:
            raise RuntimeError("Writer model is unresolved. Set RAG_LLM_MODEL to the loaded id.")
    except RuntimeError as exc:
        print(f"{exc} Search is available now.")
        return _chat(name, limits, search_only=True)
    return _chat(name, limits)


def _catalog_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _chat(name: str | None, limits: Options, *, search_only: bool = False, progress: bool = False) -> int:
    path = session_db(_catalog_root())
    try:
        if search_only:
            return _interactive_chat(name, limits, search_only=True, progress=progress)
        with active_chat(path):
            return _interactive_chat(name, limits, progress=progress)
    except (RuntimeError, ValueError, OSError) as exc:
        raise SystemExit(str(exc)) from None


def _interactive_chat(name: str | None, limits: Options, *, search_only: bool = False,
                      progress: bool = False) -> int:
    import importlib.util
    import sys

    from src.rag.chat import Turn, format_sources, run_chat, trace_lines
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

    interactive = sys.stdin.isatty() and sys.stdout.isatty()
    color = interactive and terminal_color()

    def diagnostic(text: str) -> None:
        print(text, end="", file=sys.stderr, flush=True)

    def emit(step) -> None:
        if interactive or progress:
            diagnostic(f"  {step.stage} · {step.detail}\n")

    set_enabled(color)
    try:
        def search(line: str):
            return Turn(_ask_text(line, limits.k, root, color), [])

        if search_only:
            return run_chat(lines(), write, ask=search, search=search, sources=sources, reindex=reindex,
                            interactive=interactive, diagnostic=diagnostic)
        recall = Session(session_db(root), name, limits.history_chars)
        if interactive:
            write(recall.banner() + "\n")

        def resume(name: str):
            banner = recall.resume(name)
            return Turn(banner, _saved_traces(recall.latest(), root))

        def last():
            turn = recall.latest()
            if turn is None:
                return Turn("No committed turns.", [])
            traces = _saved_traces(turn, root)
            return Turn("\n".join(filter(None, (f"Question: {turn.question}", turn.answer,
                                                 trace_lines(traces)))), traces)

        def history(before: int | None):
            rows = recall.history(before=before)
            if not rows:
                return "No committed turns on this page."
            bodies = [f"Turn {turn_id} · {turn.kind}\nQuestion: {turn.question}\n{turn.answer}"
                      for turn_id, turn in rows]
            if len(rows) == 10:
                bodies.append(f"Older turns: /history {rows[-1][0]}")
            return "\n\n".join(bodies)

        def thread():
            recall.refresh()
            return thread_text(_verified_prior(recall.turns, root))

        return run_chat(
            lines(),
            write,
            ask=lambda line: _chat_turn(line, color=color, root=root, recall=recall, limits=limits,
                                        emit=emit),
            search=search,
            sources=sources,
            reindex=reindex,
            opener=_open_target,
            thread=thread,
            sessions=recall.listing,
            new=recall.new,
            initial_traces=_saved_traces(recall.latest(), root),
            resume=resume, last=last, history=history,
            revalidate=lambda trace: _revalidate_trace(trace, root),
            interactive=interactive, diagnostic=diagnostic,
        )
    finally:
        set_enabled(False)


def _ask_text(question: str, k: int, root: Path, color: bool) -> str:
    from src.rag.engine import answer_question
    from src.rag.view import render_ask

    return render_ask(question, answer_question(question, k=k), color=color, root=root)


def _chat_turn(line: str, *, color: bool = False, root: Path | None = None, recall=None,
               limits: Options = Options(), emit=None):
    from src.rag.chat import Trace, Turn, explanation_text, finding_cards, is_findings_line, plain_prose
    from src.rag.steer import ADVICE_REPLY, advice_request

    request = recall.begin() if isinstance(recall, Session) else None
    if advice_request(line):
        _remember(recall, line, ADVICE_REPLY, (), request=request, kind="insufficient")
        return Turn(explanation_text(ADVICE_REPLY), [])
    if is_findings_line(line):
        return _findings_turn(line, Trace, Turn, finding_cards, plain_prose, color, root, recall, limits, request)
    return _catalog_turn(line, Trace, Turn, plain_prose, color, root, recall, limits, emit, request)


def _cited_traces(trace_type, hits, root: Path | None):
    from src.rag.cite import exact_catalog_target

    traces = []
    for hit in hits:
        source, target = hit.source_path, ""
        if root is not None:
            relative, uri = exact_catalog_target(hit.source_path, root)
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


def _revalidate_trace(trace, root: Path):
    from src.rag.cite import live_reference

    if trace.ref is None:
        return trace
    live = live_reference(trace.ref, trace.snapshot_id, root)
    return replace(trace, target=live[0] if live else "", historical=live is None)


def _saved_traces(turn: Earlier | None, root: Path):
    from src.rag.chat import Trace

    if turn is None:
        return []
    return [_revalidate_trace(Trace(ref.passage, ref.path, ref.span,
                                    ref=ref, snapshot_id=turn.snapshot_id), root)
            for ref in turn.refs]


def _verified_prior(turns, root: Path | None):
    from src.rag.cite import live_reference

    prior = []
    for turn in turns:
        if turn.kind == "":
            prior.append(turn)
            continue
        hint = ""
        verified = {}
        if turn.kind == "cited" and root:
            for ref in turn.refs:
                if ref.chunk_id in turn.cited and (live := live_reference(ref, turn.snapshot_id, root)):
                    verified[ref.chunk_id] = live[1]
        kind = turn.kind
        if kind == "cited":
            if turn.cited and verified.keys() == set(turn.cited):
                hint = source_hint(verified[turn.cited[0]])
            else:
                kind = "legacy"
        prior.append(replace(turn, hint=hint, kind=kind))
    return prior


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
    limits: Options = Options(),
    emit=None,
    request: Request | None = None,
):
    from src.rag.agent import Step, gather, missing_sides
    from src.rag.ranking import LOW_CONFIDENCE
    from src.rag.chat import explanation_text, trace_lines
    from src.rag.draft import (
        READING,
        guard_cited,
        fit_prompt,
        panel_and_support,
    )
    from src.rag.engine import (INSUFFICIENT, catalog_read, is_spanish, passage_support, short_quote,
                                 warning_reason)
    from src.rag.steer import HYPOTHESIS_LABEL, hypothesis_request
    from src.rag.theme import color_scope, paint

    with color_scope(color):
        from src.rag.cite import anchor_digest

        with catalog_read() as catalog:
            prior = _verified_prior(recall.turns if recall else [], root)
            search = split_query(question).search_text
            subject = subject_for(search, prior)
            query = f"{search} {subject}" if subject else search
            emit = emit or (lambda step: None)
            evidence = gather(search, limits, emit, query)
            if not evidence.anchors:
                panel, _, language = panel_and_support(search, evidence.hits, color=color, root=root)
                _remember(recall, question, INSUFFICIENT[language], (), request=request, kind="insufficient",
                          search_text=query)
                traces = _cited_traces(trace_type, evidence.hits, root)
                body = f"{LOW_CONFIDENCE}\n{panel}" if evidence.hits else panel
                if hypothesis_request(question):
                    body = f"{explanation_text(HYPOTHESIS_LABEL)}\n\n{body}"
                return turn_type(body, traces)

            def pack(budget):
                return fit_prompt(question, evidence.readings, root, prior, budget, subject=subject,
                                  reserve_anchors=bool(evidence.clauses))

            images = []
            budget = limits
            prompt = pack(budget)
            if limits.images:
                from src.rag.images import IMAGE_ALLOWANCE, page_images

                images = page_images([r.anchor for r in prompt.readings], limits.images)
                while images:
                    try:
                        budget = replace(limits, context_tokens=limits.context_tokens - len(images) * IMAGE_ALLOWANCE)
                        prompt = pack(budget)
                        break
                    except ValueError:
                        images.pop()
                if not images:
                    budget = limits
            images = [image for image in images if image.citation <= len(prompt.readings)]
            readings = prompt.readings
            packed = [reading.anchor for reading in readings]
            identity = catalog.identity
            manifest = catalog.manifest or {}
            snapshot_id = manifest.get("snapshot_id")
            hashes = manifest.get("inputs", {})
            refs = tuple(SourceRef(slot, hit.source_path, hit.locator, hit.chunk_id,
                                   hashes.get(hit.source_path, ""), anchor_digest(hit.chunk_text),
                                   reading.span, reading.text)
                         for slot, (hit, reading) in enumerate(zip(packed, readings), 1)) if snapshot_id else ()

        language = "es" if is_spanish(question) else "en"
        traces = _cited_traces(trace_type, packed, root)
        for trace, reading in zip(traces, readings):
            trace.text, trace.locator = reading.text, reading.span
        for trace, ref in zip(traces, refs):
            trace.ref, trace.snapshot_id = ref, snapshot_id
        lines = trace_lines(traces)
        for missing in missing_sides(evidence.clauses, readings):
            lines += f"\nMissing evidence for: {missing}"
        if evidence.low_confidence:
            lines += "\n" + (warning_reason(query, evidence.hits) or LOW_CONFIDENCE)
        for image in images:
            lines += f"\n  [{image.citation}] Image · p. {image.page}"
        for notice in prompt.notices:
            lines += "\n" + notice

        def complete() -> Reply:
            emit(Step("answer", "local writer"))
            notices = ()
            if limits.images and not images:
                notices = ("No page image available within budget. Used text only.",)
            try:
                raw = complete_chat(READING, prompt.user, limits=budget, images=images)
            except httpx.HTTPStatusError as exc:
                if not images or exc.response.status_code not in (400, 415, 422):
                    raise
                notices = ("Writer rejected image input. Retried with text only.",)
                raw = complete_chat(READING, prompt.user, limits=limits)
            cleaned = plain(raw.text)
            support = (
                (lambda sentence, sources: passage_support(sentence, sources, identity=identity))
                if identity is not None else passage_support
            ) if limits.verify_citations else None
            reply = guard_cited(cleaned, readings, language, support=support)
            if subject and prior and reply.kind in ("cited", "uncited", "mixed"):
                def normalize(text):
                    cleaned = re.sub(r"\s+([.!?,;:])", r"\1", re.sub(r"\[\d+\]", "", text))
                    return " ".join(cleaned.strip(" .").casefold().split())
                last = next((turn for turn in reversed(prior)
                             if turn.kind not in ("error", "insufficient", "finding")), None)
                if last and normalize(raw.text) == normalize(last.answer):
                    reply = Reply("excerpt", INSUFFICIENT[language], notices=reply.notices)
            if reply.kind == "excerpt":
                quote = short_quote(readings[0].text, search)
                label = "Pasaje más cercano" if language == "es" else "Closest excerpt"
                reply = replace(reply, text=f"{label}\n{quote}", remembered="")
            if hypothesis_request(question) and not reply.text.startswith(HYPOTHESIS_LABEL):
                remembered = (f"{HYPOTHESIS_LABEL}\n{reply.remembered}"
                              if reply.remembered and not reply.remembered.startswith(HYPOTHESIS_LABEL)
                              else reply.remembered)
                reply = replace(reply, text=f"{HYPOTHESIS_LABEL}\n{reply.text}", remembered=remembered)
            return replace(reply, notices=notices + reply.notices + raw.notices)

        def shown(paragraph: str, *, failed: bool = False) -> str:
            body = explanation_text(paragraph, failed=failed)
            if failed:
                body += "\n\n" + short_quote(readings[0].text, search)
            return paint("dim", lines) + "\n\n" + body

        try:
            reply = complete()
        except SystemExit:
            return turn_type(lines, traces)
        except Exception as exc:
            note = _writer_failure(exc)
            _remember(recall, question, note, (), request=request, kind="error",
                      refs=refs, snapshot_id=snapshot_id, search_text=query)
            return turn_type(shown(note, failed=True), traces)
        cited = tuple(dict.fromkeys(packed[slot-1].chunk_id for slot in reply.cited_slots))
        hint = source_hint(packed[reply.cited_slots[0]-1]) if reply.kind == "cited" else ""
        answer = "\n".join((reply.text, *reply.notices))
        _remember(recall, question, reply.remembered or answer, cited, hint, request=request, kind=reply.kind,
                  refs=refs, snapshot_id=snapshot_id, search_text=query)
        return turn_type(shown(answer), traces)


def _findings_turn(
    line: str,
    _trace_type,
    turn_type,
    cards,
    plain,
    color: bool = False,
    root: Path | None = None,
    recall=None,
    limits: Options = Options(),
    request: Request | None = None,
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
            _remember(recall, line, f"Unknown field: {parsed}", (), request=request, kind="finding")
            return turn_type(f"Unknown field: {parsed}", [])
        flags = {name: parsed.get(name) for name in ("outcome", "group", "statistic", "timepoint")}
        accepted, rejected = query_findings(load_findings(DEFAULT_FINDINGS), **flags)
        shown, traces = cards(accepted, root=root, links=color)
        if rejected:
            names = ", ".join(str(row.get("record_id") or "") for row in rejected)
            shown = f"{shown}\n\nLeft out, value not in the quote: {names}"
        if not accepted:
            _remember(recall, line, shown, (), request=request, kind="finding")
            return turn_type(shown, traces)
        note = render_note(accepted, rejected, **flags)

        def complete() -> str:
            message = user_message_from_note(line, note)
            block = "" if recall is None else earlier_block(recall.turns)
            if block:
                message = f"{block}\n\n{message}"
            raw = complete_chat(SYSTEM, message, limits=limits)
            return "\n".join((guard_text(plain(raw.text), note, "en"), *raw.notices))

        try:
            paragraph = steer_reply(line, complete)
        except SystemExit:
            return turn_type(shown, traces)
        except Exception as exc:
            failure = _writer_failure(exc)
            _remember(recall, line, failure, _mentioned_records(failure, accepted), request=request, kind="finding")
            return turn_type(
                _explained(failure, shown, lambda text: explanation_text(text, failed=True)),
                traces,
            )
        _remember(recall, line, paragraph, _mentioned_records(paragraph, accepted), request=request, kind="finding")
        return turn_type(_explained(paragraph, shown, explanation_text), traces)


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m src.rag")
    sub = parser.add_subparsers(dest="cmd", required=True)

    index_parser = sub.add_parser("index", help="update or rebuild the local catalog index")
    index_parser.add_argument("--data", type=Path, default=None)
    index_parser.add_argument("--rebuild", action="store_true", help="recompute all embeddings from scratch")

    ask_parser = sub.add_parser("ask", help="ask one question against the index")
    ask_parser.add_argument("question")
    add_options(ask_parser, search_only=True)

    draft_parser = sub.add_parser("draft", help="retrieve evidence and write a cited answer")
    draft_parser.add_argument("question", nargs="?")
    add_options(draft_parser)
    draft_parser.add_argument("--progress", action="store_true", help="emit stage events to stderr")
    draft_parser.add_argument("--outcome", default=None, help="exact outcome match on a findings table")
    draft_parser.add_argument("--group", default=None, help="group substring; spaces ignored")
    draft_parser.add_argument("--statistic", default=None, help="exact statistic match")
    draft_parser.add_argument("--timepoint", default=None, help="exact timepoint match")
    draft_parser.add_argument("--findings", type=Path, default=None, help="findings CSV")

    start_parser = sub.add_parser("start", help="open an existing catalog or index the starter files")
    start_parser.add_argument("--data", type=Path)
    start_parser.add_argument("--session")
    add_options(start_parser)

    chat_parser = sub.add_parser("chat", help="stay open: retrieve, then explain with the local model")
    chat_parser.add_argument("--guide", action="store_true", help="print the how-to and exit")

    chat_parser.add_argument("--session", help="resume a named local conversation")
    chat_parser.add_argument("--search-only", action="store_true", help="keep retrieval warm without a writer")
    maintenance = chat_parser.add_mutually_exclusive_group()
    maintenance.add_argument("--backup-to", type=Path)
    maintenance.add_argument("--restore-from", type=Path)
    add_options(chat_parser)
    chat_parser.add_argument("--progress", action="store_true", help="emit stage events to stderr")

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
    if args.cmd in ("ask", "draft", "chat", "start"):
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        try:
            limits = options(args)
        except ValueError as exc:
            parser.error(str(exc))
    if args.cmd == "start":
        try:
            raise SystemExit(_start(args.data, args.session, limits))
        except (RuntimeError, ValueError, OSError) as exc:
            raise SystemExit(str(exc)) from None
    if args.cmd == "index":
        from src.rag.engine import index_catalog

        try:
            manifest = index_catalog(rebuild=True, data_dir=args.data, force=args.rebuild)
        except (RuntimeError, OSError, ValueError) as exc:
            raise SystemExit(str(exc)) from None
        print(f"chunk_count={manifest['chunk_count']}")
        return
    if args.cmd == "ask":
        from src.rag.theme import terminal_color

        root = Path(__file__).resolve().parents[2]
        try:
            print(_ask_text(args.question, limits.k, root, terminal_color()))
        except (RuntimeError, OSError, ValueError) as exc:
            raise SystemExit(str(exc)) from None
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
                raw = complete_chat(SYSTEM, user_message_from_note(question, note), limits=limits)
            except Exception as exc:
                print(draft_tail(_writer_failure(exc)))
                return
            paragraph = guard_text(
                raw.text,
                note,
                "es" if is_spanish(question) else "en",
            )
            print(draft_tail("\n".join((paragraph, *raw.notices))))
            return
        from src.rag.chat import Trace, Turn, plain_prose
        from src.rag.steer import ADVICE_REPLY, advice_request
        from src.rag.theme import terminal_color

        if advice_request(args.question):
            print(ADVICE_REPLY)
            return
        import sys

        def emit(step):
            if args.progress or sys.stdout.isatty():
                print(f"  {step.stage} · {step.detail}", file=sys.stderr, flush=True)

        try:
            turn = _catalog_turn(args.question, Trace, Turn, plain_prose, terminal_color(),
                                 Path(__file__).resolve().parents[2], limits=limits, emit=emit)
        except (RuntimeError, OSError, ValueError) as exc:
            raise SystemExit(str(exc)) from None
        print(turn.text)
        return
    if args.cmd == "chat":
        if args.backup_to or args.restore_from:
            path = session_db(_catalog_root())
            try:
                print(maintain(path, args.restore_from or args.backup_to,
                               restore=args.restore_from is not None))
            except (RuntimeError, ValueError, OSError) as exc:
                raise SystemExit(str(exc)) from None
            return
        if args.guide:
            from src.rag.chat import HOWTO

            print(HOWTO, end="")
            return
        raise SystemExit(_chat(args.session, limits, search_only=args.search_only, progress=args.progress))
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
