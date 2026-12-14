import unittest
from unittest.mock import patch

from src.rag.__main__ import _chat_turn
from src.rag.agent import gather
from src.rag.draft import Reading, guard_cited
from src.rag.engine import Hit, INSUFFICIENT
from src.rag.options import Options


class AgentTest(unittest.TestCase):
    alpha = Hit("a", "notes.pdf", "pdf", "p. 1", "Alpha counts 11 stars.", 0.8)
    beta = Hit("b", "notes.pdf", "pdf", "p. 9", "Beta counts 22 stars.", 0.8)

    def test_missing_comparison_uses_second_lookup_and_one_writer(self):
        events = []

        def writer(system, prompt, **kwargs):
            self.assertEqual(events[-1].stage, "answer")
            self.assertIn("Alpha counts", prompt)
            self.assertIn("Beta counts", prompt)
            return "Alpha counts 11 stars [1]. Beta counts 22 stars [2]."

        with (
            patch("src.rag.engine.retrieve", side_effect=[[self.alpha], [self.beta]]) as search,
            patch("src.rag.engine.file_chunks", return_value=[self.alpha, self.beta]) as load,
            patch("src.rag.__main__.complete_chat", side_effect=writer) as complete,
        ):
            turn = _chat_turn("Compare Alpha and Beta", emit=events.append)
        self.assertEqual([e.stage for e in events],
                         ["plan", "retrieve", "read", "retrieve", "read", "answer"])
        self.assertEqual(search.call_count, 2)
        self.assertEqual(load.call_count, 1)
        self.assertEqual(complete.call_count, 1)
        self.assertEqual([t.locator for t in turn.traces], ["p. 1", "p. 9"])
        self.assertIn("Beta counts 22 stars [2].", turn.text)

    def test_partial_match_warns_in_ask_and_chat_without_blocking_the_writer(self):
        from src.rag.engine import answer_question
        from src.rag.view import render_ask

        question = "What total does Alpha count?"
        with (
            patch("src.rag.engine.retrieve", return_value=[self.alpha]) as retrieve,
            patch("src.rag.engine.file_chunks", return_value=[self.alpha]),
            patch("src.rag.__main__.complete_chat", return_value="Alpha counts 11 stars [1].") as writer,
        ):
            answer = answer_question(question, k=1)
            retrieve.assert_called_once_with(question, k=3)
            self.assertIn("Low confidence", render_ask(question, answer))
            turn = _chat_turn(question)
        writer.assert_called_once()
        self.assertIn("Low confidence", turn.text)
        self.assertIn("11 stars [1]", turn.text)

    def test_unrelated_results_remain_inspectable_without_fabricating_support(self):
        weak = Hit("a", "notes.pdf", "pdf", "p. 1", "An unrelated passage.", 0.1)
        with (
            patch("src.rag.engine.retrieve", return_value=[weak]),
            patch("src.rag.__main__.complete_chat") as writer,
        ):
            turn = _chat_turn("Where is the observatory?")
        self.assertEqual(len(turn.traces), 1)
        self.assertIn("Low confidence", turn.text)
        writer.assert_not_called()

    def test_already_covered_search_is_idempotent(self):
        with (
            patch("src.rag.engine.retrieve", return_value=[self.alpha, self.beta]) as search,
            patch("src.rag.engine.file_chunks", return_value=[self.alpha, self.beta]),
        ):
            results = [gather("Compare Alpha and Beta", Options(), lambda e: None) for _ in range(2)]
        self.assertEqual(results[0], results[1])
        self.assertEqual(search.call_count, 2)

    def test_empty_result_stops_at_bound_and_does_not_write(self):
        events = []
        with patch("src.rag.engine.retrieve", return_value=[]) as search, patch(
                "src.rag.__main__.complete_chat") as complete:
            _chat_turn("Compare Alpha and Beta", emit=events.append)
        self.assertEqual(search.call_count, 3)
        self.assertEqual(events[-1].stage, "stop")
        complete.assert_not_called()

    def test_numeric_boundaries_and_citation_scope(self):
        pages = [Reading("a", "p. 2", "17 years."), Reading("b", "p. 3", "7 years.")]
        for answer in ("7 years [1].", "17 years [3].", "17 years [2].", "7 years [0]."):
            self.assertEqual(guard_cited(answer, pages, "en"), INSUFFICIENT["en"])
        self.assertEqual(guard_cited("7 years [2].", pages, "en"), "7 years [2].")

    def test_verbatim_quote_may_wrap_but_paraphrases_need_citations(self):
        pages = [Reading("a", "p. 1", "Many of these\nvessels are fishing boats.")]
        quote = "Many of these vessels are fishing boats."
        self.assertEqual(guard_cited(quote, pages, "en"), quote + " [1]")
        self.assertEqual(guard_cited("These ships catch fish. [1]", pages, "en"),
                         "These ships catch fish [1].")
        for text in ("These ships catch fish.", "[1]", "They found 7 fish. [1]", "Fishing. [2]"):
            self.assertEqual(guard_cited(text, pages, "en"), INSUFFICIENT["en"])
