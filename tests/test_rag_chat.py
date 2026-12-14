"""Terminal chat loop. No index and no model."""

from __future__ import annotations

import os
import subprocess
import sys
import unittest
from unittest.mock import patch

from src.rag.chat import (
    BANNER,
    HELP,
    PROMPT,
    Trace,
    Turn,
    explanation_text,
    finding_cards,
    format_sources,
    is_findings_line,
    plain_prose,
    run_chat,
)
from src.rag.draft import Completion
from src.rag.theme import paint, set_enabled, terminal_color, visible_width


def _trace(label: str) -> Trace:
    return Trace(text=f"full {label}", source=f"{label}.pdf", locator="p. 1")


class SessionNavigationTest(unittest.TestCase):
    def test_pipe_has_no_prompt_echo_or_ansi(self):
        import subprocess
        import sys
        code = """
import sys
from src.rag.chat import Turn, run_chat
run_chat(sys.stdin, sys.stdout.write, ask=lambda q: Turn("answer", []),
         sources=str, reindex=str, interactive=False, diagnostic=sys.stderr.write)
"""
        result = subprocess.run([sys.executable, "-c", code], input="private query\n/quit\n",
                                capture_output=True, check=True, text=True)
        self.assertEqual(result.stdout, "answer\n")
        self.assertEqual(result.stderr, "")

    def test_failed_resume_preserves_active_session(self):
        import tempfile
        from pathlib import Path
        from src.rag.session import Session

        with tempfile.TemporaryDirectory() as tmp:
            session = Session(Path(tmp) / "db", "active")
            with self.assertRaisesRegex(ValueError, "No local session"):
                session.resume("absent")
            self.assertEqual(session.name, "active")

    def test_history_pages_past_zero_prompt_budget(self):
        import tempfile
        from pathlib import Path
        from src.rag.draft import Earlier
        from src.rag.session import Session

        with tempfile.TemporaryDirectory() as tmp:
            session = Session(Path(tmp) / "db", "active", 0)
            for i in range(13):
                session.remember(Earlier(f"question {i}", f"answer {i}", ()))
            self.assertEqual(session.turns, [])
            page = session.history(limit=10)
            self.assertEqual(page[0][1].answer, "answer 12")
            rest = session.history(before=page[-1][0], limit=10)
            self.assertEqual([turn.answer for _, turn in rest], ["answer 2", "answer 1", "answer 0"])

    def test_switch_does_not_leak_previous_traces(self):
        output = []
        initial = [Trace("original private text", "old", "p. 1")]
        run_chat(["/resume other", "/open 1", "/last"], output.append, ask=self.fail,
                 sources=self.fail, reindex=self.fail, initial_traces=initial,
                 resume=lambda name: Turn(f"Resumed {name}", []),
                 last=lambda: Turn("No committed turns.", []))
        text = "".join(output)
        self.assertIn("Resumed other", text)
        self.assertNotIn("original private text", text)
        self.assertIn("No committed turns", text)


class WarmSearchTest(unittest.TestCase):
    def test_search_only_loads_once_for_distinct_questions(self):
        from src.rag.__main__ import _interactive_chat
        from src.rag.engine import Answer, Hit
        from src.rag.options import Options
        from pathlib import Path
        from io import StringIO

        with (patch.object(Path, "exists", return_value=True),
              patch("src.rag.engine.read_manifest", return_value={}),
              patch("src.rag.engine.require_current_index"),
              patch("src.rag.engine.answer_question", return_value=Answer(
                  "Matched evidence", [Hit("a", "source.txt", "text", "lines:1-1",
                                           "Matched evidence", .8)], True, "en")) as search,
              patch("src.rag.__main__.Session") as session,
              patch("src.rag.__main__.completion_model") as writer,
              patch("sys.stdin", StringIO("first\n/ask second\n/quit\n")),
              patch("sys.stdout", new_callable=StringIO) as stdout):
            _interactive_chat(None, Options(), search_only=True)
        self.assertEqual([call.args[0] for call in search.call_args_list], ["first", "second"])
        self.assertIn("Matched evidence", stdout.getvalue())
        writer.assert_not_called()
        session.assert_not_called()


class ChatLoopTest(unittest.TestCase):
    def test_quit_stops_before_the_next_line(self) -> None:
        seen: list[str] = []

        def ask(line: str) -> Turn:
            seen.append(line)
            return Turn("unused", [])

        lines = iter(["/quit", "what is the figure"])
        status = run_chat(lines, lambda _text: None, ask=ask, sources=lambda: "", reindex=lambda: "")
        self.assertEqual(status, 0)
        self.assertEqual(seen, [])
        self.assertEqual(next(lines), "what is the figure")

    def test_blank_line_does_not_ask(self) -> None:
        seen: list[str] = []

        def ask(line: str) -> Turn:
            seen.append(line)
            return Turn("answer", [])

        run_chat(["", "/quit"], lambda _text: None, ask=ask, sources=lambda: "", reindex=lambda: "")
        self.assertEqual(seen, [])

    def test_question_then_open_uses_the_latest_traces(self) -> None:
        written: list[str] = []

        def ask(line: str) -> Turn:
            if line == "first":
                return Turn("panel one", [_trace("a")])
            return Turn("panel two", [_trace("b"), _trace("c")])

        run_chat(
            ["first", "/open 1", "second", "/open 1", "/quit"],
            written.append,
            ask=ask,
            sources=lambda: "sources",
            reindex=lambda: "indexed",
        )
        text = "".join(written)
        self.assertIn("panel one", text)
        self.assertIn("a.pdf · p. 1\nfull a\n", text)
        self.assertIn("b.pdf · p. 1\nfull b\n", text.split("panel two", 1)[1])
        self.assertNotIn("full a", text.split("panel two", 1)[1])

    def test_open_without_a_question_and_unknown_command(self) -> None:
        written: list[str] = []
        run_chat(
            ["/open 1", "/sources", "/nope", "/quit"],
            written.append,
            ask=lambda _line: Turn("no", []),
            sources=lambda: "12 chunks",
            reindex=lambda: "",
        )
        text = "".join(written)
        self.assertIn("Ask a question first.", text)
        self.assertIn("12 chunks", text)
        self.assertIn("Unknown command.", text)

    def test_index_and_help_do_not_ask(self) -> None:
        seen: list[str] = []
        written: list[str] = []
        run_chat(
            ["/index", "/help", "/quit"],
            written.append,
            ask=lambda line: seen.append(line),
            sources=lambda: "",
            reindex=lambda: "chunk_count=3",
        )
        self.assertEqual(seen, [])
        text = "".join(written)
        self.assertIn("chunk_count=3", text)
        self.assertIn("/open N", text)

    def test_ask_error_returns_to_the_prompt(self) -> None:
        written: list[str] = []

        def ask(line: str) -> Turn:
            if line == "bad":
                raise RuntimeError("down")
            return Turn("later", [])

        status = run_chat(
            ["bad", "ok", "/quit"],
            written.append,
            ask=ask,
            sources=lambda: "",
            reindex=lambda: "",
        )
        self.assertEqual(status, 0)
        text = "".join(written)
        self.assertIn("Error: down", text)
        self.assertIn("later", text)


class ChatTextTest(unittest.TestCase):
    def test_findings_line_and_plain_prose(self) -> None:
        self.assertTrue(is_findings_line("outcome=open group=oak"))
        self.assertFalse(is_findings_line("what is the figure"))
        self.assertEqual(
            plain_prose("# Title\n\n**17%** and `19%`\n- kept apart"),
            "Title\n\n17% and 19%\nkept apart",
        )

    def test_sources_sort_by_modality_then_path(self) -> None:
        text = format_sources(
            {
                "chunk_count": 3,
                "files_indexed": [
                    {"path": "b.pdf", "modality": "pdf", "chunks": 2},
                    {"path": "a.csv", "modality": "table", "chunks": 1},
                ],
            }
        )
        self.assertTrue(text.index("b.pdf") < text.index("a.csv"))


def _row() -> dict:
    return {
        "record_id": "ROW-17",
        "reported_value": "17%",
        "exact_quote": "the figure was 17%",
        "page_or_table": "p. 3",
        "notes": "kept",
    }


class _TTY:
    def __init__(self, tty: bool) -> None:
        self._tty = tty

    def isatty(self) -> bool:
        return self._tty


class ChatColorTest(unittest.TestCase):
    def tearDown(self) -> None:
        set_enabled(False)

    def test_visible_width_ignores_sgr(self) -> None:
        set_enabled(True)
        with patch.dict(os.environ, {"NO_COLOR": ""}):
            text = paint("accent", "catalog", bold=True)
        self.assertNotEqual(text, "catalog")
        self.assertIn("catalog", text)
        self.assertEqual(visible_width(text), len("catalog"))
        self.assertGreater(len(text), visible_width(text))

    def test_no_color_forces_paint_plain(self) -> None:
        set_enabled(True)
        with patch.dict(os.environ, {"NO_COLOR": "1"}):
            self.assertEqual(paint("title", "catalog"), "catalog")
            self.assertEqual(paint("bad", "Error:", bold=True), "Error:")

    def test_banner_keeps_catalog_when_color_is_on(self) -> None:
        written: list[str] = []
        set_enabled(True)
        with patch.dict(os.environ, {"NO_COLOR": ""}):
            mark = paint("title", "catalog")
            run_chat(
                ["/quit"],
                written.append,
                ask=lambda _line: Turn("unused", []),
                sources=lambda: "",
                reindex=lambda: "",
            )
        text = "".join(written)
        banner = text.split("\n", 1)[0]
        self.assertIn("catalog", banner)
        self.assertIn(mark, banner)
        self.assertNotEqual(mark, "catalog")
        self.assertFalse(text.startswith(BANNER))

    def test_color_off_banner_matches_the_plain_constant(self) -> None:
        written: list[str] = []

        def ask(_line: str) -> Turn:
            raise AssertionError("asked")

        run_chat(
            ["/help", "/quit"],
            written.append,
            ask=ask,
            sources=lambda: "",
            reindex=lambda: "",
        )
        text = "".join(written)
        self.assertTrue(text.startswith(BANNER + PROMPT))
        self.assertIn(HELP, text)

    def test_finding_card_keeps_value_and_record(self) -> None:
        plain, _traces = finding_cards([_row()])
        self.assertEqual(
            plain,
            '1  ROW-17  17%\n   "the figure was 17%"\n   p. 3  kept',
        )
        set_enabled(True)
        with patch.dict(os.environ, {"NO_COLOR": ""}):
            colored, _traces = finding_cards([_row()])
            value = paint("value", "17%")
            record = paint("accent", "ROW-17")
        self.assertIn("17%", colored)
        self.assertIn("ROW-17", colored)
        self.assertIn(value, colored)
        self.assertIn(record, colored)
        self.assertNotEqual(colored, plain)

    def test_open_leaves_the_quote_plain(self) -> None:
        written: list[str] = []
        set_enabled(True)
        with patch.dict(os.environ, {"NO_COLOR": ""}):
            run_chat(
                ["q", "/open 1", "/quit"],
                written.append,
                ask=lambda _line: Turn("panel", [Trace("full quote", "a.pdf", "p. 4")]),
                sources=lambda: "",
                reindex=lambda: "",
            )
            text = "".join(written)
            self.assertIn(paint("accent", "a.pdf"), text)
            self.assertIn(paint("dim", " · p. 4"), text)
        self.assertIn("\nfull quote\n", text)

    def test_error_paints_only_the_label(self) -> None:
        written: list[str] = []
        set_enabled(True)

        def ask(_line: str) -> Turn:
            raise RuntimeError("down")

        with patch.dict(os.environ, {"NO_COLOR": ""}):
            run_chat(
                ["bad", "/quit"],
                written.append,
                ask=ask,
                sources=lambda: "",
                reindex=lambda: "",
            )
            text = "".join(written)
            self.assertIn(paint("bad", "Error:") + " down\n", text)

    def test_sources_keep_the_path_plain(self) -> None:
        set_enabled(True)
        with patch.dict(os.environ, {"NO_COLOR": ""}):
            text = format_sources(
                {
                    "chunk_count": 3,
                    "files_indexed": [{"path": "b.pdf", "modality": "pdf", "chunks": 2}],
                }
            )
            self.assertIn(paint("dim", "3 chunks"), text)
            self.assertIn(paint("dim", f"{'pdf':8}"), text)
            self.assertIn(paint("dim", f"{2:4}"), text)
        self.assertTrue(text.endswith("b.pdf"))

    def test_explanation_heading_leaves_the_paragraph_plain(self) -> None:
        set_enabled(True)
        with patch.dict(os.environ, {"NO_COLOR": ""}):
            text = explanation_text("The rate was 17%.")
            failed = explanation_text("The model did not answer (TimeoutError).", failed=True)
            self.assertIn(paint("accent", "Explanation", bold=True), text)
            self.assertIn(paint("warn", "The model did not answer (TimeoutError)."), failed)
        self.assertTrue(text.endswith("\nThe rate was 17%."))

    def test_terminal_color_respects_tty_term_and_no_color(self) -> None:
        tty = _TTY(True)
        base = {key: value for key, value in os.environ.items() if key != "NO_COLOR"}
        base["TERM"] = "xterm-256color"
        with patch.dict(os.environ, base, clear=True):
            self.assertTrue(terminal_color(tty))
            self.assertFalse(terminal_color(_TTY(False)))
        dumb = dict(base)
        dumb["TERM"] = "dumb"
        with patch.dict(os.environ, dumb, clear=True):
            self.assertFalse(terminal_color(tty))
        with patch.dict(os.environ, {"NO_COLOR": "1", "TERM": "xterm-256color"}):
            self.assertFalse(terminal_color(tty))
        with patch.dict(os.environ, {"NO_COLOR": "", "TERM": "xterm-256color"}):
            self.assertTrue(terminal_color(tty))


class OpenFileTest(unittest.TestCase):
    def test_open_calls_the_opener_and_prints_the_passage(self) -> None:
        opened: list[str] = []
        written: list[str] = []
        run_chat(
            ["q", "/open 1", "/quit"],
            written.append,
            ask=lambda _line: Turn(
                "panel",
                [Trace("full a", "a.pdf", "p. 1", target="file:///tmp/a.pdf")],
            ),
            sources=lambda: "",
            reindex=lambda: "",
            opener=opened.append,
        )
        self.assertEqual(opened, ["file:///tmp/a.pdf"])
        text = "".join(written)
        self.assertIn("full a", text)
        self.assertNotIn("No file for this trace.", text)
        self.assertNotIn("Could not open the file.", text)

    def test_empty_target_does_not_call_the_opener(self) -> None:
        opened: list[str] = []
        written: list[str] = []
        run_chat(
            ["q", "/open 1", "/quit"],
            written.append,
            ask=lambda _line: Turn("panel", [Trace("full a", "a.pdf", "p. 1")]),
            sources=lambda: "",
            reindex=lambda: "",
            opener=opened.append,
        )
        self.assertEqual(opened, [])
        text = "".join(written)
        self.assertIn("full a", text)
        self.assertIn("No file for this trace.", text)

    def test_failed_opener_prints_the_passage_and_the_error(self) -> None:
        written: list[str] = []

        def boom(_target: str) -> None:
            raise OSError("nope")

        run_chat(
            ["q", "/open 1", "/quit"],
            written.append,
            ask=lambda _line: Turn(
                "panel",
                [Trace("full a", "a.pdf", "p. 1", target="file:///tmp/a.pdf")],
            ),
            sources=lambda: "",
            reindex=lambda: "",
            opener=boom,
        )
        text = "".join(written)
        self.assertIn("full a", text)
        self.assertIn("Could not open the file.", text)

    def test_thread_prints_the_callable_and_does_not_ask(self) -> None:
        seen: list[str] = []
        written: list[str] = []

        def ask(line: str) -> Turn:
            seen.append(line)
            return Turn("asked", [])

        run_chat(
            ["/thread", "what figure", "/quit"],
            written.append,
            ask=ask,
            sources=lambda: "",
            reindex=lambda: "",
            thread=lambda: (
                "Earlier:\nQuestion: stored question\nAnswer: stored answer\nCited: c1"
            ),
        )
        self.assertEqual(seen, ["what figure"])
        text = "".join(written)
        self.assertIn("Question: stored question", text)
        self.assertIn("Answer: stored answer", text)
        self.assertNotIn("Unknown command.", text)

    def test_thread_with_no_turns_prints_the_empty_line(self) -> None:
        written: list[str] = []
        run_chat(
            ["/thread", "/quit"],
            written.append,
            ask=lambda _line: Turn("", []),
            sources=lambda: "",
            reindex=lambda: "",
            thread=lambda: "This session has no turns yet.",
        )
        self.assertIn("This session has no turns yet.", "".join(written))

    def test_help_and_guide_describe_opening_the_file(self) -> None:
        from src.rag.chat import HOWTO

        self.assertIn("/open N    open trace N and print the cited passage", HELP)
        self.assertIn("/thread    show the current prompt window", HELP)
        self.assertEqual(
            BANNER,
            "catalog · /help /quit\n",
        )
        self.assertIn(
            "/thread prints the turns this session still holds and does not call the model.",
            HOWTO,
        )
        self.assertIn("Cmd-click the path on a trace card to open the file.", HOWTO)
        self.assertIn("The explanation reads the pages around the passage.", HOWTO)
        self.assertIn(
            "A figure is shown only when that text is in\n"
            "the pages around the cited passage.",
            HOWTO,
        )


class TerminalTest(unittest.TestCase):
    def test_local_open_uses_the_platform_handler_without_a_shell(self):
        from unittest.mock import patch
        from src.rag.__main__ import _open_target

        for system, command in (("linux", "xdg-open"), ("darwin", "open")):
            with patch("sys.platform", system), patch("subprocess.run") as run:
                _open_target("file:///tmp/star%20chart.pdf")
                run.assert_called_once_with([command, "/tmp/star chart.pdf"], check=True)
        with patch("sys.platform", "win32"), patch("os.startfile", create=True) as start:
            _open_target("file:///C:/star%20chart.pdf")
            self.assertTrue(start.call_args.args[0].endswith("star chart.pdf"))
        with self.assertRaises(OSError):
            _open_target("file://other-host/folder/report.pdf")

    def test_answer_is_compact_and_open_matches_all_prompt_evidence(self):
        from unittest.mock import patch
        from src.rag.engine import Hit
        from src.rag.__main__ import _chat_turn

        hit = Hit("h", "orbits.pdf", "pdf", "p. 2", "Orbital motion.", 0.9)
        neighbor = Hit("n", "orbits.pdf", "pdf", "p. 3", "More details here.", 0.7)
        with (patch("src.rag.engine.retrieve", return_value=[hit]),
              patch("src.rag.engine.file_chunks", return_value=[hit, neighbor]),
              patch("src.rag.__main__.complete_chat", return_value=Completion("Orbital motion [1]."))):
            turn = _chat_turn("Explain orbital motion.")
        self.assertIn("[1] Read p. 2-3", turn.text)
        self.assertNotIn(neighbor.chunk_text, turn.text)
        self.assertIn(neighbor.chunk_text, turn.traces[0].text)

    def test_http_errors_omit_urls(self):
        import httpx
        from src.rag.__main__ import _writer_failure

        self.assertNotIn("localhost", _writer_failure(httpx.ConnectError("http://localhost/")))
