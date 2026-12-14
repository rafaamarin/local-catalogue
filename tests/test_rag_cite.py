"""Citation targets, figure guard, hypothesis label, and progress state.

These tests call the shipped functions. They do not reimplement them.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.rag.chat import (
    HOWTO,
    PROGRESS,
    QueryProgress,
    Trace,
    Turn,
    finding_cards,
    open_document,
    run_chat,
)
from src.rag.cite import Citation, catalog_target, document_view, file_uri, osc8, resolve_catalog_path
from src.rag.draft import Completion, guard_text
from src.rag.steer import ADVICE_REPLY, HYPOTHESIS_LABEL, steer_reply
from src.rag.theme import set_enabled

ROOT = Path(__file__).resolve().parents[1]


def _fragment_body(user: str, number: int) -> str:
    """Body of fragment [n] in the prompt the model actually received."""
    lines = user.splitlines()
    marker = f"[{number}] "
    for index, line in enumerate(lines):
        if not line.startswith(marker):
            continue
        body: list[str] = []
        for follow in lines[index + 1 :]:
            if not follow.strip() or follow.startswith("[") and "]" in follow[:4]:
                break
            body.append(follow)
        return "\n".join(body)
    return ""


SAMPLE_NAME = "sample-note.pdf"


def _sample_tree(root: Path) -> Path:
    """Two copies of one file. The resolver prefers the literature directory."""
    preferred = root / "data" / "raw" / "literature"
    other = root / "data" / "raw" / "notes"
    preferred.mkdir(parents=True)
    other.mkdir(parents=True)
    chosen = preferred / SAMPLE_NAME
    chosen.write_bytes(b"%PDF")
    (other / SAMPLE_NAME).write_bytes(b"%PDF")
    return chosen


class CitationTest(unittest.TestCase):
    def test_sample_file_resolves_and_the_osc8_payload_contains_its_uri(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _sample_tree(root)
            resolved = resolve_catalog_path(SAMPLE_NAME, root)
            self.assertIsNotNone(resolved)
            assert resolved is not None
            self.assertTrue(resolved.is_file())
            relative = resolved.resolve().relative_to(root.resolve()).as_posix()
            self.assertTrue(relative.startswith("data/raw/literature/"))
            self.assertEqual(catalog_target(SAMPLE_NAME, root), (relative, file_uri(resolved)))
            citation = Citation(
                index=1,
                path=relative,
                locator="p. 1",
                text="Oak held 17%.",
                label="north_2001_f01",
                target=file_uri(resolved),
            )
            payload = osc8(citation.target, citation.label)
            self.assertIn(citation.target, payload)
            self.assertIn("north_2001_f01", payload)
            self.assertIn("\033]8;;", payload)
            self.assertTrue(citation.target.startswith("file:"))
            pane = document_view(citation.path, citation.locator, citation.text)
            self.assertEqual(
                pane,
                f"{relative} · p. 1\nOak held 17%.\n",
            )
            self.assertIn("p. 1", pane)

    def test_resolve_rejects_a_path_outside_the_catalog(self) -> None:
        self.assertIsNone(resolve_catalog_path("../outside.pdf", ROOT))
        self.assertIsNone(resolve_catalog_path("", ROOT))

    def test_finding_card_points_at_the_sample_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _sample_tree(root)
            row = {
                "record_id": "north_2001_f01",
                "reported_value": "17%",
                "exact_quote": "the figure was 17%",
                "page_or_table": "p. 1",
                "notes": "kept",
                "source_file": SAMPLE_NAME,
            }
            text, traces = finding_cards([row], root=root, links=True)
            self.assertEqual(len(traces), 1)
            trace = traces[0]
            self.assertTrue(trace.source.startswith("data/raw/literature/"))
            self.assertEqual(trace.locator, "p. 1")
            self.assertEqual(trace.label, "north_2001_f01")
            self.assertTrue((root / trace.source).is_file())
            self.assertIn(trace.target, text)
            self.assertIn("north_2001_f01", text)
            self.assertIn("17%", text)
            pane = open_document(trace)
            self.assertIn(trace.source, pane)
            self.assertIn("p. 1", pane)
            self.assertIn("the figure was 17%", pane)
            self.assertIn("Document", pane)

    def test_open_emits_the_osc8_target_when_links_are_on(self) -> None:
        target = file_uri(Path("/tmp/sample-note.pdf"))
        written: list[str] = []
        set_enabled(True)
        try:
            with patch.dict(os.environ, {"NO_COLOR": ""}):
                run_chat(
                    ["q", "/open 1", "/quit"],
                    written.append,
                    ask=lambda _line: Turn(
                        "panel",
                        [Trace("full a", "a.pdf", "p. 1", label="north_2001_f01", target=target)],
                    ),
                    sources=lambda: "",
                    reindex=lambda: "",
                )
        finally:
            set_enabled(False)
        text = "".join(written)
        self.assertIn(target, text)
        self.assertIn("\033]8;;", text)
        self.assertIn("a.pdf", text)
        self.assertIn("p. 1", text)
        self.assertIn("full a", text)
        self.assertIn("Document", text)


class GuardAndSteerTest(unittest.TestCase):
    def test_guard_drops_an_absent_number_and_keeps_a_present_one(self) -> None:
        corpus = "Oak held 17% in the sample."
        raw = "The figure was 17%. Another arm showed 18%."
        kept = guard_text(raw, corpus, "en")
        self.assertIn("17%", kept)
        self.assertNotIn("18%", kept)

    def test_hypothesis_is_labeled_after_one_completion(self) -> None:
        calls: list[str] = []

        def complete() -> str:
            calls.append("once")
            return "The figure was 17%."

        text = steer_reply("State a hypothesis about the figure.", complete)
        self.assertEqual(calls, ["once"])
        self.assertTrue(text.startswith(HYPOTHESIS_LABEL))
        self.assertIn("17%", text)
        self.assertIn("Hypothesis", text)

    def test_a_research_question_about_criteria_is_not_advice(self) -> None:
        calls: list[int] = []

        def complete() -> str:
            calls.append(1)
            return "The paper reports criteria."

        text = steer_reply("What diagnostic criteria were reported?", complete)
        self.assertEqual(calls, [1])
        self.assertNotIn("does not diagnose", text)
        self.assertEqual(text, "The paper reports criteria.")

    def test_advice_skips_the_model_and_adds_no_figure(self) -> None:
        def complete() -> str:
            raise AssertionError("the model was called")

        text = steer_reply("Should I treat this patient?", complete)
        diagnosed = steer_reply("Diagnose this patient.", complete)
        self.assertEqual(text, ADVICE_REPLY)
        self.assertEqual(diagnosed, ADVICE_REPLY)
        self.assertNotRegex(text, r"\d")
        self.assertIn("does not diagnose", text)

    def test_advice_turn_does_not_retrieve(self) -> None:
        from src.rag.__main__ import _chat_turn

        turn = _chat_turn("What treatment should I take?")
        self.assertIn("does not diagnose", turn.text)
        self.assertNotRegex(turn.text, r"\d")
        self.assertEqual(turn.traces, [])

    def test_catalog_draft_advice_does_not_call_complete_chat(self) -> None:
        from contextlib import redirect_stdout
        from io import StringIO

        from src.rag.__main__ import main

        buf = StringIO()
        with (
            patch("sys.argv", ["src.rag", "draft", "What treatment should I take?"]),
            patch("src.rag.__main__.complete_chat") as complete,
            patch("src.rag.engine.retrieve") as retrieve,
            redirect_stdout(buf),
        ):
            main()
        self.assertEqual(complete.call_count, 0)
        self.assertEqual(retrieve.call_count, 0)
        self.assertEqual(buf.getvalue().strip(), ADVICE_REPLY)
        self.assertNotIn("Read", buf.getvalue())

    def test_catalog_draft_prints_the_failure_when_the_model_is_unreachable(self) -> None:
        from contextlib import redirect_stdout
        from io import StringIO

        import httpx

        from src.rag.engine import Hit
        from src.rag.__main__ import main

        hit = Hit(
            "c1",
            "examples/sample-note.pdf",
            "pdf",
            "p. 1",
            "The figure was 17% in the cited passage.",
            0.9,
        )
        buf = StringIO()
        with (
            patch("sys.argv", ["src.rag", "draft", "What figure was reported?"]),
            patch("src.rag.engine.retrieve", return_value=[hit]),
            patch("src.rag.engine.file_chunks", return_value=[hit]),
            patch(
                "src.rag.__main__.complete_chat",
                side_effect=httpx.ConnectError("refused"),
            ),
            redirect_stdout(buf),
        ):
            main()
        text = buf.getvalue()
        self.assertIn("examples/sample-note.pdf", text)
        self.assertIn("Read p. 1 · examples/sample-note.pdf", text)
        self.assertIn("The model did not answer (ConnectError:", text)

    def test_findings_draft_prints_the_failure_when_the_model_is_unreachable(self) -> None:
        from contextlib import redirect_stdout
        from io import StringIO

        import httpx

        from src.rag.__main__ import main

        buf = StringIO()
        with (
            patch("sys.argv", ["src.rag", "draft", "--outcome", "open"]),
            patch("src.rag.investigate.load_findings", return_value=[]),
            patch("src.rag.investigate.query_findings", return_value=([], [])),
            patch("src.rag.investigate.render_note", return_value="note text without a figure"),
            patch(
                "src.rag.__main__.complete_chat",
                side_effect=httpx.ConnectError("refused"),
            ),
            redirect_stdout(buf),
        ):
            main()
        self.assertIn("The model did not answer (ConnectError:", buf.getvalue())

    def test_markdown_cannot_smuggle_a_percent_into_the_shown_reply(self) -> None:
        from src.rag.engine import Hit
        from src.rag.__main__ import _chat_turn

        hit = Hit("c1", "a.pdf", "pdf", "p. 1", "17 women were followed.", 0.9)
        for raw in ("The note was **17**%.", "The note was `17`%."):
            with (
                patch("src.rag.engine.retrieve", return_value=[hit]),
                patch("src.rag.engine.file_chunks", return_value=[hit]),
                patch("src.rag.__main__.complete_chat", return_value=Completion(raw)) as complete,
            ):
                turn = _chat_turn("How many women were followed?")
            self.assertEqual(complete.call_count, 1)
            self.assertNotIn("17%", turn.text)
            self.assertNotIn("**", turn.text)
            self.assertNotIn("`", turn.text)

        kept = Hit(
            "c1",
            "a.pdf",
            "pdf",
            "p. 1",
            "The figure was 17% in the cited passage.",
            0.9,
        )
        with (
            patch("src.rag.engine.retrieve", return_value=[kept]),
            patch("src.rag.engine.file_chunks", return_value=[kept]),
            patch("src.rag.__main__.complete_chat", return_value=Completion("The figure was **17**%.")),
        ):
            shown = _chat_turn("What figure was reported?")
        self.assertIn("The figure was 17%.", shown.text)
        self.assertNotIn("**", shown.text)

    def test_open_1_shows_the_fragment_cited_as_1(self) -> None:
        from src.rag.engine import Hit
        from src.rag.__main__ import _chat_turn

        ungrounded = "strongest passage has no type name here"
        hits = [
            Hit("h95", "strong.pdf", "pdf", "p. 9", ungrounded, 0.95),
            Hit("h90", "strong.pdf", "pdf", "p. 4", "Oak was common in the strong passage.", 0.90),
            Hit("h40", "middle.pdf", "pdf", "p. 2", "Oak was noted in the middle passage.", 0.40),
            Hit("h10", "weak.pdf", "pdf", "p. 1", "Oak appears in the weak passage.", 0.10),
        ]
        seen: dict[str, str] = {}

        def complete(_system: str, user: str, **kwargs) -> str:
            seen["user"] = user
            return Completion("Cited fragment [1].")

        written: list[str] = []
        with (
            patch("src.rag.engine.retrieve", return_value=hits),
            patch("src.rag.engine.file_chunks", return_value=hits),
            patch("src.rag.__main__.complete_chat", side_effect=complete),
        ):
            run_chat(
                ["What does the oak note show?", "/open 1", "/quit"],
                written.append,
                ask=lambda line: _chat_turn(line),
                sources=lambda: "",
                reindex=lambda: "",
            )
        prompt = seen["user"]
        cited = _fragment_body(prompt, 1)
        self.assertTrue(cited)
        self.assertNotIn(ungrounded, prompt)
        text = "".join(written)
        self.assertNotIn(ungrounded, text)
        self.assertIn("Document", text)
        pane = text.split("Document", 1)[1]
        self.assertIn(cited, pane)
        self.assertIn("\n" + cited + "\n", pane)

    def test_grounded_question_completes_once_and_drops_an_uncited_figure(self) -> None:
        from src.rag.draft import READING
        from src.rag.engine import Hit
        from src.rag.__main__ import _chat_turn

        hit = Hit(
            "c1",
            "examples/sample-note.pdf",
            "pdf",
            "p. 1",
            "The figure was 17% in the cited passage.",
            0.9,
        )
        with (
            patch("src.rag.engine.retrieve", return_value=[hit]) as retrieve,
            patch("src.rag.engine.file_chunks", return_value=[hit]) as stored,
            patch(
                "src.rag.__main__.complete_chat",
                return_value="The figure was 17%. The pooled rate was 13%.",
            ) as complete,
        ):
            turn = _chat_turn("What figure was reported?")
        self.assertEqual(retrieve.call_count, 1)
        self.assertEqual(stored.call_count, 1)
        self.assertEqual(complete.call_count, 1)
        self.assertEqual(complete.call_args.args[0], READING)
        user = complete.call_args.args[1]
        self.assertIn("Pages:", user)
        self.assertIn("The figure was 17% in the cited passage.", user)
        self.assertIn("17%", turn.text)
        self.assertNotIn("13%", turn.text)
        self.assertIn("Read p. 1 · examples/sample-note.pdf", turn.text)
        self.assertLess(turn.text.index("Read p. 1"), turn.text.index("Explanation"))

    def test_model_failure_still_prints_the_read_line(self) -> None:
        from src.rag.engine import Hit
        from src.rag.__main__ import _chat_turn

        hit = Hit(
            "c1",
            "examples/sample-note.pdf",
            "pdf",
            "p. 1",
            "The figure was 17% in the cited passage.",
            0.9,
        )
        with (
            patch("src.rag.engine.retrieve", return_value=[hit]),
            patch("src.rag.engine.file_chunks", return_value=[hit]),
            patch("src.rag.__main__.complete_chat", side_effect=RuntimeError("down")),
        ):
            turn = _chat_turn("What figure was reported?")
        self.assertIn("Read p. 1 · examples/sample-note.pdf", turn.text)
        self.assertIn("The model did not answer (RuntimeError: down).", turn.text)
        self.assertLess(turn.text.index("Read p. 1"), turn.text.index("The model did not answer"))

    def test_hypothesis_question_is_labeled_on_the_catalog_turn(self) -> None:
        from src.rag.engine import Hit
        from src.rag.__main__ import _chat_turn

        hit = Hit(
            "c1",
            "examples/sample-note.pdf",
            "pdf",
            "p. 1",
            "The figure was 17% in the cited passage.",
            0.9,
        )
        with (
            patch("src.rag.engine.retrieve", return_value=[hit]),
            patch("src.rag.engine.file_chunks", return_value=[hit]),
            patch("src.rag.__main__.complete_chat", return_value=Completion("The figure was 17%.")),
        ):
            turn = _chat_turn("State a hypothesis about the figure.")
        self.assertIn(HYPOTHESIS_LABEL, turn.text)
        self.assertIn("17%", turn.text)
        self.assertTrue(turn.text.index(HYPOTHESIS_LABEL) < turn.text.index("17%"))

    def test_ungrounded_question_does_not_complete(self) -> None:
        from src.rag.engine import Hit
        from src.rag.__main__ import _chat_turn

        hit = Hit("c1", "a.pdf", "pdf", "p. 1", "unrelated catalog words", 0.1)
        with (
            patch("src.rag.engine.retrieve", return_value=[hit]),
            patch("src.rag.__main__.complete_chat", return_value=Completion("Invented 12%.")) as complete,
        ):
            turn = _chat_turn("zzzzqqq plumbers")
        self.assertEqual(complete.call_count, 0)
        self.assertNotIn("12%", turn.text)
        self.assertIn("catalog", turn.text.lower())


class ProgressAndGuideTest(unittest.TestCase):
    def test_query_reports_in_progress_before_finished(self) -> None:
        progress = QueryProgress()
        self.assertEqual(progress.state, "idle")
        line = progress.start()
        self.assertEqual(progress.state, "in_progress")
        self.assertIn(PROGRESS, line)
        self.assertIn("Working", line)
        progress.finish()
        self.assertEqual(progress.state, "finished")

    def test_session_shows_progress_before_the_reply(self) -> None:
        events: list[object] = []

        def ask(line: str) -> Turn:
            events.append(("ask", line))
            return Turn("the reply", [])

        def write(text: str) -> None:
            events.append(text)

        run_chat(["question", "/quit"], write, ask=ask, sources=lambda: "", reindex=lambda: "")
        ask_at = next(index for index, item in enumerate(events) if item == ("ask", "question"))
        progress_at = next(
            index for index, item in enumerate(events) if isinstance(item, str) and PROGRESS in item
        )
        reply_at = next(
            index for index, item in enumerate(events) if isinstance(item, str) and "the reply" in item
        )
        self.assertLess(progress_at, ask_at)
        self.assertLess(ask_at, reply_at)

    def test_guide_is_reachable_without_asking(self) -> None:
        seen: list[str] = []
        written: list[str] = []
        run_chat(
            ["/guide", "/quit"],
            written.append,
            ask=lambda line: seen.append(line),
            sources=lambda: "",
            reindex=lambda: "",
        )
        self.assertEqual(seen, [])
        text = "".join(written)
        self.assertIn(HOWTO, text)
        self.assertIn(
            "This session does not start the server. The URL is RAG_LLM_URL.",
            text,
        )
        self.assertNotIn("mlx-lm", text)
        self.assertNotIn("mlx_vlm", text)
        self.assertIn("Ask", text)
        self.assertIn("Cmd-click the path on a trace card to open the file.", text)
        self.assertIn("catalog", text)

    def test_guide_flag_prints_the_howto(self) -> None:
        proc = subprocess.run(
            [sys.executable, "-m", "src.rag", "chat", "--guide"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stdout, HOWTO)
        self.assertIn(
            "This session does not start the server. The URL is RAG_LLM_URL.",
            proc.stdout,
        )
        self.assertNotIn("mlx-lm", proc.stdout)
        self.assertNotIn("mlx_vlm", proc.stdout)
        self.assertIn("Ask", proc.stdout)
        self.assertIn("Cmd-click the path on a trace card to open the file.", proc.stdout)
        self.assertIn("inside the catalog", proc.stdout)


class _Recall:
    def __init__(self) -> None:
        self.turns = []

    def remember(self, turn):
        self.turns.append(turn)


class MemoryTest(unittest.TestCase):
    def test_earlier_answer_is_not_part_of_the_guard_corpus(self) -> None:
        from src.rag.draft import Earlier
        from src.rag.engine import Hit
        from src.rag.__main__ import _chat_turn

        recall = _Recall()
        recall.turns = [
            Earlier(
                "What was the other arm?",
                "The other arm was 12%.",
                ("old-id",),
            )
        ]
        hit = Hit(
            "c1",
            "a.pdf",
            "pdf",
            "p. 1",
            "The figure was 17% in the cited passage.",
            0.9,
        )
        seen: dict[str, str] = {}

        def complete(_system: str, user: str, **kwargs) -> str:
            seen["user"] = user
            return Completion("The figure was 17% [1]. The other arm was 12%.")

        with (
            patch("src.rag.engine.retrieve", return_value=[hit]),
            patch("src.rag.engine.file_chunks", return_value=[hit]),
            patch("src.rag.__main__.complete_chat", side_effect=complete),
        ):
            turn = _chat_turn("What figure was reported?", recall=recall)
        self.assertIn("17%", turn.text)
        self.assertNotIn("12%", turn.text)
        self.assertIn("Earlier:", seen["user"])
        self.assertIn("The other arm was 12%.", seen["user"])
        self.assertIn("Pages:", seen["user"])
        self.assertIn("The figure was 17% in the cited passage.", seen["user"])

    def test_short_catalog_turns_fit_in_the_next_prompt(self) -> None:
        from src.rag.engine import Hit
        from src.rag.__main__ import _chat_turn

        low = Hit(
            "low-id",
            "paper.pdf",
            "pdf",
            "p. 1",
            "The figure was 17% in the first passage.",
            0.4,
        )
        high = Hit(
            "high-id",
            "paper.pdf",
            "pdf",
            "p. 2",
            "The figure was 17% in the second passage.",
            0.9,
        )
        questions = [
            "alpha figure reported six months",
            "beta figure reported six months",
            "gamma figure reported six months",
            "delta figure reported six months",
            "epsilon figure reported six months",
            "zeta figure reported six months",
        ]
        users: list[str] = []

        def complete(_system: str, user: str, **kwargs) -> str:
            users.append(user)
            return Completion("The figure was 17% [2].")

        recall = _Recall()
        with (
            patch("src.rag.engine.retrieve", return_value=[low, high]) as retrieve,
            patch("src.rag.engine.file_chunks", return_value=[low, high]),
            patch("src.rag.__main__.complete_chat", side_effect=complete),
        ):
            for question in questions[:5]:
                _chat_turn(question, recall=recall)
            self.assertEqual(
                [turn.question for turn in recall.turns],
                questions[:5],
            )
            _chat_turn(questions[5], recall=recall)
        self.assertEqual(retrieve.call_count, 6)
        self.assertNotIn("Earlier:", users[0])
        for question in questions[:5]:
            self.assertIn(question, users[5])
        self.assertIn(questions[0], users[5])
        self.assertNotIn("Cited: high-id\n", users[5])

    def test_short_follow_up_searches_with_the_previous_question(self) -> None:
        from src.rag.draft import Earlier
        from src.rag.engine import Hit
        from src.rag.__main__ import _chat_turn

        previous = "What figure was reported in the sample note?"
        recall = _Recall()
        recall.turns = [Earlier(previous, "The figure was 17%.", ("c1",))]
        vague = Hit("c1", "a.pdf", "pdf", "p. 1", "unrelated catalog words", 0.1)
        with patch("src.rag.engine.retrieve", return_value=[vague]) as retrieve:
            _chat_turn("and at 24 months?", recall=recall)
        self.assertEqual(retrieve.call_args.args[0], "and at 24 months? figure was reported in the sample note")
        self.assertEqual(retrieve.call_args.kwargs["k"], 8)

    def test_a_longer_question_searches_on_its_own(self) -> None:
        from src.rag.draft import Earlier
        from src.rag.engine import Hit
        from src.rag.__main__ import _chat_turn

        question = "What figure was reported in the sample note?"
        recall = _Recall()
        recall.turns = [Earlier("older stored question from yesterday", "ans", ())]
        vague = Hit("c1", "a.pdf", "pdf", "p. 1", "unrelated catalog words", 0.1)
        with patch("src.rag.engine.retrieve", return_value=[vague]) as retrieve:
            _chat_turn(question, recall=recall)
        self.assertEqual(retrieve.call_args.args[0], question)

    def test_recall_records_advice_ungrounded_and_model_failure(self) -> None:
        from src.rag.engine import INSUFFICIENT, Hit
        from src.rag.__main__ import _chat_turn

        advice = _Recall()
        advice_turn = _chat_turn("What treatment should I take?", recall=advice)
        self.assertEqual(advice.turns[-1].answer, ADVICE_REPLY)
        self.assertEqual(advice.turns[-1].cited, ())
        self.assertEqual(advice.turns[-1].question, "What treatment should I take?")
        self.assertIn("does not diagnose", advice_turn.text)

        vague = Hit("c1", "a.pdf", "pdf", "p. 1", "unrelated catalog words", 0.1)
        missed = _Recall()
        with (
            patch("src.rag.engine.retrieve", return_value=[vague]),
            patch("src.rag.__main__.complete_chat") as complete,
        ):
            _chat_turn("zzzzqqq plumbers", recall=missed)
        self.assertEqual(complete.call_count, 0)
        self.assertEqual(missed.turns[-1].answer, INSUFFICIENT["en"])
        self.assertEqual(missed.turns[-1].cited, ())
        self.assertEqual(missed.turns[-1].question, "zzzzqqq plumbers")

        grounded = Hit(
            "c1",
            "examples/sample-note.pdf",
            "pdf",
            "p. 1",
            "The figure was 17% in the cited passage.",
            0.9,
        )
        failed = _Recall()
        with (
            patch("src.rag.engine.retrieve", return_value=[grounded]),
            patch("src.rag.engine.file_chunks", return_value=[grounded]),
            patch("src.rag.__main__.complete_chat", side_effect=RuntimeError("down")),
        ):
            turn = _chat_turn("What figure was reported?", recall=failed)
        self.assertIn("Read p. 1 · examples/sample-note.pdf", turn.text)
        self.assertIn("The model did not answer (RuntimeError: down).", turn.text)
        self.assertEqual(failed.turns[-1].answer, "The model did not answer (RuntimeError: down).")
        self.assertEqual(failed.turns[-1].cited, ())

    def test_findings_turn_keeps_the_catalog_turn_and_guards_the_note(self) -> None:
        from src.rag.draft import SYSTEM, Earlier
        from src.rag.engine import Hit
        from src.rag.__main__ import _chat_turn

        rows = [
            {
                "record_id": "REC-A",
                "reported_value": "high",
                "exact_quote": "quote a",
                "page_or_table": "p. 1",
                "notes": "",
                "source_file": "",
            },
            {
                "record_id": "REC-B",
                "reported_value": "high",
                "exact_quote": "quote b",
                "page_or_table": "p. 2",
                "notes": "",
                "source_file": "",
            },
        ]
        recall = _Recall()
        recall.turns = [
            Earlier(
                "old catalog sample question",
                "The other arm was 12%.",
                ("c-old",),
            )
        ]
        seen: dict[str, str] = {}

        def complete(system: str, user: str, **kwargs) -> str:
            seen["system"] = system
            seen["user"] = user
            return Completion("See REC-B and also REC-A in the note. The other arm was 12%.")

        with (
            patch("src.rag.investigate.load_findings", return_value=[]),
            patch("src.rag.investigate.query_findings", return_value=(rows, [])),
            patch("src.rag.investigate.render_note", return_value="note text without a figure"),
            patch("src.rag.__main__.complete_chat", side_effect=complete),
        ):
            turn = _chat_turn("outcome=open", recall=recall)
        self.assertEqual(seen["system"], SYSTEM)
        self.assertIn("Earlier:", seen["user"])
        self.assertIn("old catalog sample question", seen["user"])
        self.assertIn("The other arm was 12%.", seen["user"])
        self.assertNotIn("12%", turn.text)
        self.assertEqual(recall.turns[-1].question, "outcome=open")
        self.assertEqual(recall.turns[-1].answer, "See REC-B and also REC-A in the note.")
        self.assertEqual(recall.turns[-1].cited, ("REC-A", "REC-B"))
        self.assertEqual(recall.turns[0].question, "old catalog sample question")

        def boom(_system: str, _user: str, **kwargs) -> str:
            raise RuntimeError("down")

        with (
            patch("src.rag.investigate.load_findings", return_value=[]),
            patch("src.rag.investigate.query_findings", return_value=(rows, [])),
            patch("src.rag.investigate.render_note", return_value="note text without a figure"),
            patch("src.rag.__main__.complete_chat", side_effect=boom),
        ):
            failed = _chat_turn("outcome=open", recall=recall)
        self.assertIn("The model did not answer (RuntimeError: down).", failed.text)
        self.assertEqual(recall.turns[-1].answer, "The model did not answer (RuntimeError: down).")
        self.assertEqual(recall.turns[-1].cited, ())
        self.assertEqual(recall.turns[-1].question, "outcome=open")

        hit = Hit(
            "c1",
            "a.pdf",
            "pdf",
            "p. 1",
            "The figure was 17% in the cited passage.",
            0.9,
        )
        catalog_users: list[str] = []

        def catalog(_system: str, user: str, **kwargs) -> str:
            catalog_users.append(user)
            return Completion("The figure was 17% [1].")

        with (
            patch("src.rag.engine.retrieve", return_value=[hit]),
            patch("src.rag.engine.file_chunks", return_value=[hit]),
            patch("src.rag.__main__.complete_chat", side_effect=catalog),
        ):
            _chat_turn("gamma sample question", recall=recall)
        self.assertIn("outcome=open", catalog_users[0])
        self.assertIn("old catalog sample question", catalog_users[0])

    def test_recall_stores_the_hypothesis_label_and_the_cited_id(self) -> None:
        from src.rag.engine import Hit
        from src.rag.__main__ import _chat_turn

        hit = Hit(
            "c1",
            "a.pdf",
            "pdf",
            "p. 1",
            "The figure was 17% in the cited passage.",
            0.9,
        )
        recall = _Recall()
        with (
            patch("src.rag.engine.retrieve", return_value=[hit]),
            patch("src.rag.engine.file_chunks", return_value=[hit]),
            patch("src.rag.__main__.complete_chat", return_value=Completion("The figure was 17% [1].")),
        ):
            _chat_turn("State a hypothesis about the figure.", recall=recall)
        self.assertTrue(recall.turns[-1].answer.startswith(HYPOTHESIS_LABEL))
        self.assertIn("The figure was 17% [1].", recall.turns[-1].answer)
        self.assertEqual(recall.turns[-1].cited, ("c1",))
