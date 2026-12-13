"""Draft packing and the number guard. No index and no model."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import duckdb
import httpx

from src.rag.__main__ import complete_chat, completion_payload
from src.rag.draft import (
    READING,
    SYSTEM,
    Reading,
    catalog_readings,
    draft_reading,
    guard,
    guard_text,
    pack_hits,
    read_lines,
    reading_message,
    readings_for,
    render_draft,
    user_message,
    user_message_from_note,
)
from src.rag.engine import INSUFFICIENT, Hit, file_chunks

SYSTEM_TEXT = """You read fragments from a local research catalog. Write one short paragraph that answers the question using only those fragments.

Use a number, percent, range, year, DOI, or study name only when that same text is in a fragment, and tag it with that fragment's [n].
When fragments disagree, or the text says not to pool two values, leave those values separate. Do not average them and do not treat them as one result.
When the fragments do not state the asked fact, answer with one sentence that says the catalog does not contain it, and include no figure.
The paragraph is a reading of the fragments. It is not advice and not a statement about a patient.
If the question asks for a hypothesis, say it is a hypothesis and not a catalog finding. Do not diagnose and do not recommend treatment.
Answer in the language of the question. No preamble and no title."""

DOI = "fig-17"


def hit(
    text: str,
    similarity: float = 0.5,
    source: str = "examples/sample-note.pdf",
    locator: str = "p. 1",
    chunk_id: str = "c1",
) -> Hit:
    return Hit(chunk_id, source, "pdf", locator, text, similarity)


class PackTest(unittest.TestCase):
    def test_weakest_first_at_most_four_bodies_capped(self) -> None:
        long_body = ("A" * 1400) + "TAIL"
        packed = pack_hits(
            [
                hit("strong", 0.9, chunk_id="s"),
                hit("weak", 0.2, chunk_id="w"),
                hit("mid", 0.5, chunk_id="m"),
                hit(long_body, 0.4, chunk_id="c"),
                hit("drop-low", 0.1, chunk_id="l"),
                hit("drop-mid", 0.3, chunk_id="d"),
            ]
        )
        self.assertEqual([item.chunk_id for item in packed], ["d", "c", "m", "s"])
        self.assertEqual([item.similarity for item in packed], [0.3, 0.4, 0.5, 0.9])
        self.assertEqual(packed[1].chunk_text, "A" * 1400)
        self.assertNotIn("TAIL", packed[1].chunk_text)

    def test_user_message_orders_fragments_and_repeats_the_question(self) -> None:
        question = "What does fig17 say?"
        message = user_message(
            question,
            [
                hit("strong text", 0.9, source="b.txt", locator="p. 9", chunk_id="s"),
                hit("weak text", 0.2, source="a.txt", locator="p. 1", chunk_id="w"),
            ],
        )
        self.assertEqual(
            message,
            "Question: What does fig17 say?\n"
            "\n"
            "Fragments:\n"
            "[1] a.txt | p. 1\n"
            "weak text\n"
            "\n"
            "[2] b.txt | p. 9\n"
            "strong text\n"
            "\n"
            "Question again: What does fig17 say?",
        )
        self.assertLess(message.index("weak text"), message.index("strong text"))

    def test_user_message_omits_text_past_the_cap(self) -> None:
        message = user_message("What does fig17 say?", [hit(("A" * 1400) + "TAIL", 0.5)])
        self.assertNotIn("TAIL", message)
        self.assertIn("A" * 1400, message)

    def test_system_prompt(self) -> None:
        self.assertEqual(SYSTEM, SYSTEM_TEXT)
        self.assertIn("not to pool", SYSTEM)

    def test_note_keeps_the_do_not_pool_section_past_the_chunk_cap(self) -> None:
        note = ("A" * 1400) + "\n## Do not pool\n\n- 17% vs 18%\n"
        message = user_message_from_note("outcome=open", note)
        self.assertIn("## Do not pool", message)
        self.assertIn("17% vs 18%", message)
        self.assertIn("Question again: outcome=open", message)
        kept = guard_text(
            "North reports 17% [1]. The pooled rate was 13%.",
            note,
            "en",
        )
        self.assertIn("17%", kept)
        self.assertNotIn("13%", kept)


class GuardTest(unittest.TestCase):
    def test_drops_a_sentence_whose_number_is_absent(self) -> None:
        kept = guard(
            "The note was common. The rate was 47.",
            [hit("the note was common")],
            "en",
        )
        self.assertEqual(kept, "The note was common.")
        self.assertNotIn("47", kept)

    def test_keeps_a_sentence_whose_number_is_present(self) -> None:
        self.assertEqual(
            guard("The rate was 47.", [hit("the rate was 47")], "en"),
            "The rate was 47.",
        )
        self.assertEqual(
            guard("The mean was 12.5.", [hit("mean 12.5")], "en"),
            "The mean was 12.5.",
        )
        self.assertEqual(
            guard("La media fue 12,5.", [hit("media 12,5")], "es"),
            "La media fue 12,5.",
        )

    def test_keeps_a_sentence_with_no_number(self) -> None:
        self.assertEqual(
            guard("The note was common.", [hit("no digits here")], "en"),
            "The note was common.",
        )

    def test_fragment_tag_is_not_a_claimed_number(self) -> None:
        self.assertEqual(
            guard("The note was common [1].", [hit("no digits here")], "en"),
            "The note was common [1].",
        )

    def test_absent_doi_or_percent_drops_the_sentence(self) -> None:
        pieces = hit("pieces other tokens but not the path")
        self.assertEqual(guard(f"The DOI is {DOI}.", [pieces], "en"), INSUFFICIENT["en"])
        self.assertEqual(
            guard("The rate was 47%.", [hit("the rate was 47 cases")], "en"),
            INSUFFICIENT["en"],
        )

    def test_present_doi_and_percent_stay(self) -> None:
        self.assertEqual(
            guard(f"The DOI is {DOI}.", [hit(f"see {DOI} in the note")], "en"),
            f"The DOI is {DOI}.",
        )
        self.assertEqual(
            guard("The rate was 47%.", [hit("the rate was 47% of cases")], "en"),
            "The rate was 47%.",
        )

    def test_range_must_occur_whole(self) -> None:
        self.assertEqual(
            guard("The span was 10-20.", [hit("from 10 up to 20")], "en"),
            INSUFFICIENT["en"],
        )
        self.assertEqual(
            guard("The span was 10-20.", [hit("span 10-20")], "en"),
            "The span was 10-20.",
        )
        self.assertEqual(
            guard("The span was 10–20.", [hit("span 10–20")], "en"),
            "The span was 10–20.",
        )

    def test_number_past_the_cap_does_not_count(self) -> None:
        self.assertEqual(
            guard("The rate was 47.", [hit(("A" * 1400) + "47", 0.5)], "en"),
            INSUFFICIENT["en"],
        )

    def test_every_failed_sentence_uses_the_question_language(self) -> None:
        hits = [hit("note fig17 only", 0.8)]

        def complete(system: str, user: str) -> str:
            return "The figure is 99999."

        english = render_draft("What does fig17 say?", hits, complete)
        spanish = render_draft("¿Qué dice fig17?", hits, complete)
        self.assertEqual(english.split("\nDraft\n", 1)[1], INSUFFICIENT["en"])
        self.assertEqual(spanish.split("\nDraft\n", 1)[1], INSUFFICIENT["es"])


class RenderDraftTest(unittest.TestCase):
    def test_no_supporting_hits_does_not_call_the_model(self) -> None:
        calls: list[str] = []

        def complete(system: str, user: str) -> str:
            calls.append(system)
            return "should not run"

        text = render_draft("What is the figure?", [hit("unrelated", 0.1)], complete)
        self.assertEqual(calls, [])
        self.assertNotIn("\nDraft\n", text)
        self.assertIn("┌─ Answer ", text)

    def test_supporting_hits_call_the_model_once(self) -> None:
        calls: list[tuple[str, str]] = []

        def complete(system: str, user: str) -> str:
            calls.append((system, user))
            return "The note was common [1]."

        question = "What does fig17 say?"
        text = render_draft(question, [hit("note fig17 only", 0.8, chunk_id="a")], complete)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][0], SYSTEM)
        self.assertIn("Question: " + question, calls[0][1])
        self.assertIn("Question again: " + question, calls[0][1])
        self.assertIn("note fig17 only", calls[0][1])
        self.assertIn("\nDraft\nThe note was common [1].", text)
        self.assertLess(text.index("┌─ Answer "), text.index("\nDraft\n"))


class RequestTest(unittest.TestCase):
    def test_explicit_model_is_posted_without_listing_models(self) -> None:
        response = Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = {"choices": [{"message": {"content": "grounded"}}]}
        env = {
            "RAG_LLM_MODEL": "your-writer-model",
            "RAG_LLM_URL": "http://127.0.0.1:8080/v1/chat/completions",
        }
        with patch.dict(os.environ, env, clear=False):
            with patch("httpx.get") as get:
                payload = completion_payload("system text", "user text")
            get.assert_not_called()
            self.assertEqual(
                set(payload),
                {"model", "messages", "max_tokens", "chat_template_kwargs"},
            )
            self.assertEqual(payload["max_tokens"], 1500)
            self.assertEqual(
                payload["chat_template_kwargs"],
                {"enable_thinking": False},
            )
            self.assertEqual(payload["model"], "your-writer-model")
            self.assertEqual(
                payload["messages"],
                [
                    {"role": "system", "content": "system text"},
                    {"role": "user", "content": "user text"},
                ],
            )
            with (
                patch("src.notebook.runtime.complete_turn") as turn,
                patch("httpx.get") as get,
                patch("httpx.post", return_value=response) as post,
            ):
                self.assertEqual(complete_chat("system text", "user text"), "grounded")
            turn.assert_not_called()
            get.assert_not_called()
            post.assert_called_once_with(
                "http://127.0.0.1:8080/v1/chat/completions",
                json=payload,
                timeout=180,
            )
            response.json.return_value = {"choices": [{"message": {"content": ""}}]}
            with (
                patch("src.notebook.runtime.complete_turn") as turn,
                patch("httpx.get") as get,
                patch("httpx.post", return_value=response),
                self.assertRaises(RuntimeError),
            ):
                complete_chat("system text", "user text")
            turn.assert_not_called()
            get.assert_not_called()
            response.json.return_value = {"choices": [{"message": {"content": None}}]}
            with (
                patch("httpx.get") as get,
                patch("httpx.post", return_value=response),
                self.assertRaises(RuntimeError),
            ):
                complete_chat("system text", "user text")
            get.assert_not_called()
            with (
                patch("httpx.get") as get,
                patch("httpx.post", side_effect=httpx.ConnectError("refused")),
                self.assertRaises(httpx.ConnectError),
            ):
                complete_chat("system text", "user text")
            get.assert_not_called()

    def test_unset_model_uses_the_loaded_id(self) -> None:
        models = Mock()
        models.raise_for_status.return_value = None
        models.json.return_value = {
            "data": [
                {"id": "idle-tag", "loaded": False},
                {"id": "/cache/example-writer", "loaded": True},
            ]
        }
        response = Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = {"choices": [{"message": {"content": "grounded"}}]}
        with patch.dict(
            os.environ,
            {"RAG_LLM_URL": "http://127.0.0.1:8080/v1/chat/completions"},
            clear=False,
        ):
            os.environ.pop("RAG_LLM_MODEL", None)
            with (
                patch("src.notebook.runtime.complete_turn") as turn,
                patch("httpx.get", return_value=models) as get,
                patch("httpx.post", return_value=response) as post,
            ):
                self.assertEqual(complete_chat("system text", "user text"), "grounded")
        turn.assert_not_called()
        get.assert_called_once_with("http://127.0.0.1:8080/v1/models", timeout=5)
        post.assert_called_once()
        body = post.call_args.kwargs["json"]
        self.assertEqual(body["model"], "/cache/example-writer")
        self.assertEqual(body["max_tokens"], 1500)
        self.assertEqual(
            body["messages"],
            [
                {"role": "system", "content": "system text"},
                {"role": "user", "content": "user text"},
            ],
        )
        self.assertEqual(
            post.call_args.args[0],
            "http://127.0.0.1:8080/v1/chat/completions",
        )

    def test_unset_model_uses_the_only_listed_id(self) -> None:
        models = Mock()
        models.raise_for_status.return_value = None
        models.json.return_value = {"data": [{"id": "your-writer-model"}]}
        response = Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = {"choices": [{"message": {"content": "grounded"}}]}
        chat = "http://127.0.0.1:11434/v1/chat/completions"
        with patch.dict(os.environ, {"RAG_LLM_URL": chat}, clear=False):
            os.environ.pop("RAG_LLM_MODEL", None)
            with (
                patch("httpx.get", return_value=models) as get,
                patch("httpx.post", return_value=response) as post,
            ):
                self.assertEqual(complete_chat("system text", "user text"), "grounded")
        get.assert_called_once_with("http://127.0.0.1:11434/v1/models", timeout=5)
        post.assert_called_once()
        self.assertEqual(post.call_args.args[0], chat)
        self.assertEqual(post.call_args.kwargs["json"]["model"], "your-writer-model")
        self.assertEqual(post.call_args.kwargs["json"]["max_tokens"], 1500)

    def test_unset_model_and_down_server_does_not_post(self) -> None:
        with patch.dict(
            os.environ,
            {"RAG_LLM_URL": "http://127.0.0.1:8080/v1/chat/completions"},
            clear=False,
        ):
            os.environ.pop("RAG_LLM_MODEL", None)
            with (
                patch("httpx.get", side_effect=httpx.ConnectError("refused")),
                patch("httpx.post") as post,
                self.assertRaises(RuntimeError) as caught,
            ):
                complete_chat("system text", "user text")
        self.assertIn("RAG_LLM_MODEL", str(caught.exception))
        self.assertIn("already be running", str(caught.exception))
        post.assert_not_called()

    def test_unset_model_without_one_id_does_not_post(self) -> None:
        models = Mock()
        models.raise_for_status.return_value = None
        bodies = (
            {"data": [{"id": "a"}, {"id": "b"}]},
            {"data": [{"id": "one", "loaded": True}, {"id": "two", "loaded": True}]},
            {"data": []},
        )
        with patch.dict(
            os.environ,
            {"RAG_LLM_URL": "http://127.0.0.1:8000/v1/chat/completions"},
            clear=False,
        ):
            os.environ.pop("RAG_LLM_MODEL", None)
            for body in bodies:
                models.json.return_value = body
                with (
                    patch("httpx.get", return_value=models),
                    patch("httpx.post") as post,
                    self.assertRaises(RuntimeError) as caught,
                ):
                    complete_chat("system text", "user text")
                message = str(caught.exception)
                self.assertIn("RAG_LLM_MODEL", message)
                if body.get("data") == []:
                    self.assertIn("listed no models", message)
                else:
                    self.assertIn("already be running", message)
                post.assert_not_called()

    def test_serve_does_not_start_a_server(self) -> None:
        import subprocess
        import sys

        root = Path(__file__).resolve().parents[1]
        proc = subprocess.run(
            [sys.executable, "-m", "src.rag", "serve"],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        self.assertNotEqual(proc.returncode, 0)
        blob = proc.stderr + proc.stdout
        self.assertIn("RAG_LLM_URL", blob)
        self.assertIn("does not start a server", blob)


class NeighborhoodTest(unittest.TestCase):
    def test_pages_around_the_hit_skip_the_page_after_next(self) -> None:
        source = "examples/sample-note.pdf"
        anchor = hit("HIT", locator="p. 5", chunk_id="hit", source=source)
        siblings = [
            hit("P3", locator="p. 3", chunk_id="p3", source=source),
            hit("P4", locator="p. 4 § intro", chunk_id="p4", source=source),
            hit("HIT", locator="p. 5", chunk_id="hit", source=source),
            hit("P5B", locator="p. 5 § later", chunk_id="p5b", source=source),
            hit("P6", locator="p. 6", chunk_id="p6", source=source),
            hit("P7", locator="p. 7", chunk_id="p7", source=source),
        ]
        reading = readings_for([anchor], {source: siblings})[0]
        self.assertEqual(reading.span, "p. 4-6")
        self.assertNotIn("P3", reading.text)
        self.assertNotIn("P7", reading.text)
        self.assertLess(reading.text.index("HIT"), reading.text.index("P5B"))
        self.assertLess(reading.text.index("P5B"), reading.text.index("P4"))
        self.assertLess(reading.text.index("P4"), reading.text.index("P6"))

    def test_page_colon_locator_counts_as_that_page(self) -> None:
        source = "a.pdf"
        anchor = hit("HIT", locator="page:5:contact:1", chunk_id="hit", source=source)
        siblings = [
            hit("PREV", locator="p. 4", chunk_id="prev", source=source),
            anchor,
            hit("FAR", locator="p. 8", chunk_id="far", source=source),
        ]
        reading = readings_for([anchor], {source: siblings})[0]
        self.assertEqual(reading.span, "p. 4-5")
        self.assertIn("PREV", reading.text)
        self.assertNotIn("FAR", reading.text)

    def test_fill_stops_at_6000_and_keeps_a_prefix(self) -> None:
        source = "a.pdf"
        anchor = hit("A" * 5990, locator="p. 2", chunk_id="hit", source=source)
        neighbor = hit("0123456789NEIGHBOR", locator="p. 3", chunk_id="next", source=source)
        reading = readings_for([anchor], {source: [anchor, neighbor]})[0]
        self.assertEqual(reading.span, "p. 2-3")
        self.assertEqual(reading.text, ("A" * 5990) + "\n\n" + "0123456789")
        self.assertNotIn("NEIGHBOR", reading.text)

    def test_anchor_longer_than_the_cap_is_its_first_6000(self) -> None:
        anchor = hit(("B" * 6000) + "TAIL", locator="p. 2", chunk_id="hit")
        reading = readings_for([anchor], {anchor.source_path: [anchor]})[0]
        self.assertEqual(reading.text, "B" * 6000)
        self.assertEqual(reading.span, "p. 2")
        self.assertNotIn("TAIL", reading.text)

    def test_row_anchor_takes_the_neighbors_that_exist(self) -> None:
        source = "rows.csv"
        chunks = [
            hit("R1", locator="rows:1-10", chunk_id="a", source=source),
            hit("R2", locator="rows:11-20", chunk_id="b", source=source),
            hit("R3", locator="rows:21-30", chunk_id="c", source=source),
            hit("R4", locator="rows:31-40", chunk_id="d", source=source),
        ]
        middle = readings_for([chunks[1]], {source: chunks})[0]
        self.assertEqual(middle.span, "rows 1-30")
        self.assertNotIn("R4", middle.text)
        first = readings_for([chunks[0]], {source: chunks})[0]
        self.assertIn("R1", first.text)
        self.assertIn("R2", first.text)
        self.assertNotIn("R3", first.text)
        self.assertEqual(first.span, "rows 1-20")

    def test_line_anchor_uses_the_same_neighbor_rule(self) -> None:
        source = "note.txt"
        chunks = [
            hit("L1", locator="lines:1-20", chunk_id="a", source=source),
            hit("L2", locator="lines:21-40", chunk_id="b", source=source),
        ]
        reading = readings_for([chunks[1]], {source: chunks})[0]
        self.assertEqual(reading.span, "lines 1-40")
        self.assertIn("L1", reading.text)
        self.assertIn("L2", reading.text)

    def test_study_label_is_the_anchor_alone(self) -> None:
        source = "tests/fixtures/findings.csv"
        anchor = hit("STUDY", locator="North 2001", chunk_id="a", source=source)
        other = hit("OTHER", locator="Other study", chunk_id="b", source=source)
        reading = readings_for([anchor], {source: [other, anchor]})[0]
        self.assertEqual(reading.text, "STUDY")
        self.assertEqual(reading.span, "North 2001")

    def test_missing_sibling_list_sends_the_anchor(self) -> None:
        anchor = hit("ONLY", locator="p. 3", chunk_id="a")
        reading = readings_for([anchor], {})[0]
        self.assertEqual(reading.text, "ONLY")
        self.assertEqual(reading.span, "p. 3")
        self.assertEqual(reading.source_path, anchor.source_path)

    def test_anchor_missing_from_the_rows_stays_in_the_window(self) -> None:
        source = "a.pdf"
        anchor = hit("ONLY", locator="p. 5", chunk_id="hit", source=source)
        other = hit("SAME", locator="p. 5 § later", chunk_id="other", source=source)
        far = hit("FAR", locator="p. 9", chunk_id="far", source=source)
        reading = readings_for([anchor], {source: [other, far]})[0]
        self.assertIn("ONLY", reading.text)
        self.assertIn("SAME", reading.text)
        self.assertNotIn("FAR", reading.text)
        self.assertLess(reading.text.index("ONLY"), reading.text.index("SAME"))


class ReadingPromptTest(unittest.TestCase):
    def test_reading_message_uses_pages_and_repeats_the_question(self) -> None:
        reading = Reading("a.pdf", "p. 4-6", "adjacent figure 17%")
        message = reading_message("What is the figure?", [reading])
        self.assertEqual(
            message,
            "Question: What is the figure?\n"
            "\n"
            "Pages:\n"
            "[1] a.pdf | p. 4-6\n"
            "adjacent figure 17%\n"
            "\n"
            "Question again: What is the figure?",
        )
        self.assertNotIn("Fragments:", message)

    def test_reading_message_prefixes_one_earlier_block(self) -> None:
        from src.rag.draft import Earlier

        reading = Reading("a.pdf", "p. 4-6", "adjacent figure 17%")
        earlier = Earlier("Prior question", "Prior answer", ("chunk-9", "chunk-2"))
        message = reading_message("What is the figure?", [reading], earlier=[earlier])
        self.assertEqual(
            message,
            "Earlier:\n"
            "Question: Prior question\n"
            "Answer: Prior answer\n"
            "Cited: chunk-9, chunk-2\n"
            "\n"
            "Question: What is the figure?\n"
            "\n"
            "Pages:\n"
            "[1] a.pdf | p. 4-6\n"
            "adjacent figure 17%\n"
            "\n"
            "Question again: What is the figure?",
        )
        self.assertNotIn("Fragments:", message)
        empty = reading_message(
            "What is the figure?",
            [reading],
            earlier=[Earlier("Prior question", "Prior answer", ())],
        )
        self.assertIn("Cited:\n\nQuestion: What is the figure?", empty)
        self.assertNotIn("Cited: \n", empty)

    def test_earlier_block_stays_outside_the_page_cap(self) -> None:
        from src.rag.draft import Earlier

        anchor = hit(("B" * 6000) + "TAIL", locator="p. 2", chunk_id="hit")
        reading = readings_for([anchor], {anchor.source_path: [anchor]})[0]
        self.assertEqual(len(reading.text), 6000)
        self.assertEqual(reading.text, "B" * 6000)
        earlier = Earlier("prev question", "prev answer " + ("Z" * 800), ("hit",))
        message = reading_message("new question", [reading], earlier=[earlier])
        self.assertIn(reading.text, message)
        self.assertNotIn("TAIL", message)
        self.assertIn("Earlier:\nQuestion: prev question\n", message)
        self.assertGreater(len(message), 6000 + len(earlier.answer))

    def test_guard_drops_a_figure_that_only_the_earlier_answer_has(self) -> None:
        corpus = "The figure was 17% in the cited passage."
        self.assertNotIn("12%", corpus)
        kept = guard_text(
            "The figure was 17% [1]. The other arm was 12%.",
            corpus,
            "en",
        )
        self.assertIn("17%", kept)
        self.assertNotIn("12%", kept)

    def test_read_line_and_message_share_the_display_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "examples"
            folder.mkdir(parents=True)
            (folder / "sample-note.pdf").write_bytes(b"%PDF")
            reading = Reading("examples/sample-note.pdf", "p. 4-6", "body")
            message = reading_message("q", [reading], root)
            lines = read_lines([reading], root)
        self.assertIn("[1] examples/sample-note.pdf | p. 4-6\nbody", message)
        self.assertEqual(lines, "Read p. 4-6 · examples/sample-note.pdf")

    def test_unresolved_path_stays_the_stored_source(self) -> None:
        reading = Reading("missing.pdf", "p. 1", "body")
        with tempfile.TemporaryDirectory() as tmp:
            lines = read_lines([reading], Path(tmp))
        self.assertEqual(lines, "Read p. 1 · missing.pdf")

    def test_reading_prompt_names_the_two_cases(self) -> None:
        self.assertNotIn("health, and wellness", READING)
        self.assertIn("Combine evidence", READING)
        self.assertIn("two readings", READING)
        self.assertIn("would change the answer", READING)
        self.assertIn("Do not diagnose and do not recommend treatment.", READING)
        self.assertEqual(SYSTEM, SYSTEM_TEXT)

    def test_guard_keeps_a_question_whose_number_is_present(self) -> None:
        corpus = "the figure was 17% at 6 months"
        kept = guard_text(
            "The figure was 17% [1]. Do you mean the 6-month visit?",
            corpus,
            "en",
        )
        self.assertIn("17%", kept)
        self.assertIn("6-month", kept)

    def test_guard_drops_a_question_whose_number_is_absent(self) -> None:
        corpus = "the figure was 17% at 6 months"
        dropped = guard_text(
            "The figure was 17% [1]. Do you mean the 24-month visit?",
            corpus,
            "en",
        )
        self.assertIn("17%", dropped)
        self.assertNotIn("24", dropped)

    def test_failed_load_uses_the_anchor_and_loads_each_source_once(self) -> None:
        anchor = hit("ONLY", locator="p. 3", chunk_id="a", source="a.pdf")

        def boom(_path: str) -> list[Hit]:
            raise OSError("locked")

        failed = catalog_readings([anchor], boom)
        self.assertEqual(failed[0].text, "ONLY")
        self.assertEqual(failed[0].span, "p. 3")

        calls: list[str] = []

        def load(path: str) -> list[Hit]:
            calls.append(path)
            return [
                hit("PAGE", source=path, locator="p. 2", chunk_id="a"),
                hit("NEXT", source=path, locator="p. 3", chunk_id="b"),
            ]

        anchors = [
            hit("PAGE", source="a.pdf", locator="p. 2", chunk_id="a", similarity=0.2),
            hit("NEXT", source="a.pdf", locator="p. 3", chunk_id="b", similarity=0.9),
        ]
        readings = catalog_readings(anchors, load)
        self.assertEqual(calls, ["a.pdf"])
        self.assertEqual([item.span for item in readings], ["p. 2", "p. 3"])

    def test_draft_reading_places_the_read_line_before_the_paragraph(self) -> None:
        reading = Reading("a.pdf", "p. 4-6", "body")
        text = draft_reading("Clearance was stated.", [reading], None)
        self.assertLess(text.index("Read p. 4-6 · a.pdf"), text.index("Draft"))
        self.assertLess(text.index("Draft"), text.index("Clearance was stated."))


class ThreadWindowTest(unittest.TestCase):
    def test_one_turn_renders_the_earlier_block(self) -> None:
        from src.rag.draft import Earlier, earlier_block

        block = earlier_block(
            [Earlier("Prior question", "Prior answer", ("chunk-9", "chunk-2"))]
        )
        self.assertEqual(
            block,
            "Earlier:\n"
            "Question: Prior question\n"
            "Answer: Prior answer\n"
            "Cited: chunk-9, chunk-2",
        )
        self.assertEqual(
            earlier_block([Earlier("Prior question", "Prior answer", ())]),
            "Earlier:\n"
            "Question: Prior question\n"
            "Answer: Prior answer\n"
            "Cited:",
        )
        self.assertEqual(earlier_block([]), "")
        self.assertEqual(earlier_block(None), "")

    def test_several_turns_share_one_earlier_heading(self) -> None:
        from src.rag.draft import Earlier, earlier_block

        block = earlier_block(
            [
                Earlier("first question", "first answer", ("c1",)),
                Earlier("second question", "second answer", ()),
            ]
        )
        self.assertEqual(
            block,
            "Earlier:\n"
            "Question: first question\n"
            "Answer: first answer\n"
            "Cited: c1\n"
            "\n"
            "Question: second question\n"
            "Answer: second answer\n"
            "Cited:",
        )

    def test_budget_allows_more_than_four_short_turns(self) -> None:
        from src.rag.draft import Earlier, fit_turns

        turns = [Earlier(f"question {index}", "answer", ("c",)) for index in range(5)]
        fitted = fit_turns(turns)
        self.assertEqual(
            [turn.question for turn in fitted],
            ["question 0", "question 1", "question 2", "question 3", "question 4"],
        )

    def test_two_turns_one_character_over_the_cap_drop_the_oldest(self) -> None:
        from src.rag.draft import THREAD_CAP, Earlier, earlier_block, fit_turns

        first = Earlier("question one", "answer one", ("c1",))
        answer = "a"
        second = Earlier("question two", answer, ("c2",))
        while len(earlier_block([first, second])) <= THREAD_CAP:
            answer += "x"
            second = Earlier("question two", answer, ("c2",))
        self.assertEqual(len(earlier_block([first, second])), THREAD_CAP + 1)
        fitted = fit_turns([first, second])
        self.assertEqual(fitted, [second])
        self.assertLessEqual(len(earlier_block(fitted)), THREAD_CAP)

    def test_one_long_answer_keeps_the_longest_prefix(self) -> None:
        from src.rag.draft import THREAD_CAP, Earlier, earlier_block, fit_turns

        answer = "y"
        turn = Earlier("question", answer, ("c",))
        while len(earlier_block([turn])) <= THREAD_CAP:
            answer += "y"
            turn = Earlier("question", answer, ("c",))
        fitted = fit_turns([turn])
        self.assertEqual(len(fitted), 1)
        self.assertEqual(fitted[0].question, "question")
        self.assertEqual(fitted[0].cited, ("c",))
        self.assertTrue(answer.startswith(fitted[0].answer))
        self.assertLess(len(fitted[0].answer), len(answer))
        self.assertLessEqual(len(earlier_block(fitted)), THREAD_CAP)
        longer = Earlier("question", answer[: len(fitted[0].answer) + 1], ("c",))
        self.assertGreater(len(earlier_block([longer])), THREAD_CAP)

    def test_a_question_larger_than_the_prompt_window_stays_out_of_it(self) -> None:
        from src.rag.draft import Earlier, fit_turns

        question = "q" * 5000
        fitted = fit_turns([Earlier(question, "answer text", ("id",))], 1000)
        self.assertEqual(fitted, [])

    def test_thread_text_is_the_block_or_the_empty_line(self) -> None:
        from src.rag.draft import Earlier, earlier_block, thread_text

        self.assertEqual(thread_text([]), "This session has no turns yet.")
        turn = Earlier("stored question", "stored answer", ("c1",))
        self.assertEqual(thread_text([turn]), earlier_block([turn]))

    def test_reading_message_puts_the_window_before_the_pages(self) -> None:
        from src.rag.draft import Earlier

        reading = Reading("a.pdf", "p. 1", "page body")
        message = reading_message(
            "current question",
            [reading],
            earlier=[
                Earlier("first question", "first answer", ("c1",)),
                Earlier("second question", "second answer", ("c2",)),
            ],
        )
        self.assertLess(message.index("first question"), message.index("second question"))
        self.assertLess(message.index("second question"), message.index("current question"))
        self.assertLess(message.index("current question"), message.index("page body"))
        bare = reading_message("current question", [reading])
        self.assertEqual(reading_message("current question", [reading], earlier=[]), bare)


class FileChunksTest(unittest.TestCase):
    def test_file_chunks_reads_one_source_without_embeddings(self) -> None:
        con = duckdb.connect(":memory:")
        con.execute(
            """
            CREATE TABLE chunks (
                chunk_id VARCHAR,
                source_path VARCHAR,
                modality VARCHAR,
                locator VARCHAR,
                chunk_text VARCHAR
            )
            """
        )
        con.execute(
            "INSERT INTO chunks VALUES ('a', 'paper.pdf', 'pdf', 'p. 1', 'alpha'),"
            " ('b', 'other.pdf', 'pdf', 'p. 2', 'beta')"
        )
        with patch("src.rag.engine.connect", return_value=con):
            found = file_chunks("paper.pdf")
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0].chunk_id, "a")
        self.assertEqual(found[0].source_path, "paper.pdf")
        self.assertEqual(found[0].modality, "pdf")
        self.assertEqual(found[0].locator, "p. 1")
        self.assertEqual(found[0].chunk_text, "alpha")
        self.assertEqual(found[0].similarity, 0.0)


if __name__ == "__main__":
    unittest.main()
