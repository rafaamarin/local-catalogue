import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.rag.__main__ import _chat_turn
from src.rag.agent import gather
from src.rag.draft import Completion, Reading, guard_cited
from src.rag.engine import Hit, INSUFFICIENT
from src.rag.options import Options
from src.rag.session import Session


class AgentTest(unittest.TestCase):
    alpha = Hit("a", "notes.pdf", "pdf", "p. 1", "Alpha counts 11 stars.", 0.8)
    beta = Hit("b", "notes.pdf", "pdf", "p. 9", "Beta counts 22 stars.", 0.8)

    def test_missing_comparison_uses_second_lookup_and_one_writer(self):
        events = []

        def writer(system, prompt, **kwargs):
            self.assertEqual(events[-1].stage, "answer")
            self.assertIn("Alpha counts", prompt)
            self.assertIn("Beta counts", prompt)
            return Completion("Alpha counts 11 stars [1]. Beta counts 22 stars [2].")

        with (
            patch("src.rag.engine.retrieve", side_effect=[[self.alpha], [self.beta]]) as search,
            patch("src.rag.engine.file_chunks", return_value=[self.alpha, self.beta]) as load,
            patch("src.rag.__main__.complete_chat", side_effect=writer) as complete,
            patch("src.rag.engine.passage_support", side_effect=lambda _c, sources: [0.5] * len(sources)) as support,
        ):
            turn = _chat_turn("Compare Alpha and Beta", emit=events.append)
        self.assertEqual([e.stage for e in events],
                         ["plan", "retrieve", "read", "retrieve", "read", "answer"])
        self.assertEqual(search.call_count, 2)
        self.assertEqual(load.call_count, 1)
        self.assertEqual(complete.call_count, 1)
        self.assertEqual([t.locator for t in turn.traces], ["p. 1", "p. 9"])
        self.assertIn("Beta counts 22 stars [2].", turn.text)
        self.assertEqual(support.call_count, 2)

    def test_large_first_neighborhood_cannot_starve_comparison(self):
        alpha = Hit("a", "notes.pdf", "pdf", "p. 1",
                    "Alpha counts 11 stars. " + "Background text. " * 100, .9)
        users = []
        def complete(_system, user, **kwargs):
            users.append(user)
            return Completion("Alpha counts 11 stars [1]. Beta counts 22 stars [2].")
        with (patch("src.rag.engine.retrieve", side_effect=[[alpha], [self.beta]]),
              patch("src.rag.engine.file_chunks", return_value=[alpha, self.beta]),
              patch("src.rag.__main__.complete_chat", side_effect=complete)):
            turn = _chat_turn("Compare Alpha and Beta", limits=Options(evidence_chars=300))
        self.assertIn("Alpha counts 11", users[0])
        self.assertIn("Beta counts 22", users[0])
        self.assertEqual([trace.locator for trace in turn.traces], ["p. 1", "p. 9"])

    def test_comparison_skips_contents_entries_that_only_name_a_side(self):
        toc = Hit("toc", "notes.pdf", "pdf", "p. 3", "Beta . . . . . . . . 9", .95)
        with (patch("src.rag.engine.retrieve", side_effect=[[self.alpha, toc], [toc, self.beta]]),
              patch("src.rag.engine.file_chunks", return_value=[self.alpha, toc, self.beta])):
            evidence = gather("Compare Alpha and Beta", Options(), lambda event: None)
        self.assertEqual([hit.chunk_id for hit in evidence.anchors], ["a", "b"])

    def test_duplicate_first_secondary_hit_uses_next_distinct_page(self):
        with (patch("src.rag.engine.retrieve", side_effect=[[self.alpha], [self.alpha, self.beta]]),
              patch("src.rag.engine.file_chunks", return_value=[self.alpha, self.beta])):
            evidence = gather("Compare Alpha and Beta", Options(), lambda event: None)
        self.assertEqual([hit.chunk_id for hit in evidence.anchors], ["a", "b"])

    def test_missing_side_disclosed_without_invented_evidence(self):
        with (patch("src.rag.engine.retrieve", side_effect=[[self.alpha], []]),
              patch("src.rag.engine.file_chunks", return_value=[self.alpha]),
              patch("src.rag.__main__.complete_chat", return_value=Completion("Alpha counts 11 stars [1]."))):
            turn = _chat_turn("Compare Alpha and Beta")
        self.assertIn("Missing evidence for: Beta", turn.text)
        self.assertEqual(len(turn.traces), 1)

    def test_partial_match_warns_in_ask_and_chat_without_blocking_the_writer(self):
        from src.rag.engine import answer_question
        from src.rag.view import render_ask

        question = "What total does Alpha count?"
        with (
            patch("src.rag.engine.retrieve", return_value=[self.alpha]) as retrieve,
            patch("src.rag.engine.file_chunks", return_value=[self.alpha]),
            patch("src.rag.__main__.complete_chat", return_value=Completion("Alpha counts 11 stars [1].")) as writer,
        ):
            answer = answer_question(question, k=1)
            retrieve.assert_called_once_with(question, k=3)
            self.assertIn("Missing attribute evidence", render_ask(question, answer))
            turn = _chat_turn(question)
        writer.assert_called_once()
        self.assertIn("Missing attribute evidence", turn.text)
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
            self.assertEqual(guard_cited(answer, pages, "en").kind, "excerpt")
        self.assertEqual(guard_cited("7 years [2].", pages, "en").cited_slots, (2,))

    def test_verbatim_quote_may_wrap_but_paraphrases_need_citations(self):
        pages = [Reading("a", "p. 1", "Many of these\nvessels are fishing boats.")]
        quote = "Many of these vessels are fishing boats."
        self.assertEqual(guard_cited(quote, pages, "en").text, quote + " [1]")
        self.assertEqual(guard_cited("These ships catch fish. [1]", pages, "en").text,
                         "These ships catch fish [1].")
        self.assertEqual(guard_cited("These ships catch fish.", pages, "en").kind, "uncited")
        for text in ("[1]", "They found 7 fish. [1]", "Fishing. [2]"):
            self.assertEqual(guard_cited(text, pages, "en").kind, "excerpt")

    def test_written_counts_and_multipliers_keep_their_units(self):
        pages = [Reading("a", "p. 2", "Dos baterías grandes. Two million meters across.")]
        for claim in ("Tres baterías.", "Two million people.", "There were two people."):
            self.assertEqual(guard_cited(claim, pages, "en").kind, "excerpt")
        self.assertEqual(guard_cited("Two million meters across [1].", pages, "en").kind, "cited")
        wheels = [Reading("a", "p. 2", "Four 100-pound wheels shift the machine.")]
        self.assertEqual(guard_cited("Each one weighs 100 pounds [1].", wheels, "en").kind, "cited")

    def test_count_and_hyphenated_measurement_are_independent(self):
        source = ("In the middle of the spacecraft, near its center of gravity, are four "
                  "100-pound reaction wheels used to reorient the observatory.")
        answer = "Hubble uses four reaction wheels, each weighing 100 pounds."
        pages = [Reading("hst.pdf", "p. 2", source)]
        reply = guard_cited(answer, pages, "en")
        self.assertEqual(reply.kind, "uncited")
        self.assertEqual(reply.text, "Uncited draft · verify against the passages\n" + answer)
        self.assertEqual(guard_cited(answer.replace("four", "4"), pages, "en").kind, "uncited")
        for claim in (answer.replace("four", "six"), answer.replace("100", "200"),
                      "Hubble uses six 100-pound reaction wheels.", "Hubble uses 100 reaction wheels.",
                      "Each weighs four pounds.", "They weigh 100 tons.", "There are 11,000 people."):
            with self.subTest(claim=claim):
                self.assertEqual(guard_cited(claim, pages, "en").kind, "excerpt")

    def test_count_stays_with_its_noun_on_the_cited_page(self):
        claim = "Hubble uses four reaction wheels [1]."
        correct = Reading("hst.pdf", "p. 2", "Hubble has 4 100-pound reaction wheels.")
        self.assertEqual(guard_cited(claim, [correct], "en").kind, "cited")
        for source in ("Four batteries power the reaction wheels.",
                       "Four 100-pound batteries drive the reaction wheels.",
                       "Four reaction sensors monitor the wheels.",
                       "Four 100-pound reaction sensors monitor the wheels."):
            with self.subTest(source=source):
                pages = [Reading("hst.pdf", "p. 1", source), correct]
                self.assertEqual(guard_cited(claim, pages, "en").kind, "excerpt")

    def test_measured_values_cannot_trade_units(self):
        pages = [Reading("a", "p. 2", "546 km across. 11.5 percent less. 100 tons.")]
        for claim in ("546 km [1].", "11.5% [1].", "100 tons [1]."):
            self.assertEqual(guard_cited(claim, pages, "en").kind, "cited")
        pages = [Reading("a", "p. 2", "546 miles. 11.5 volts. 100 pounds.")]
        for claim in ("546 km.", "11.5 tons.", "100 percent.", "546 pounds."):
            self.assertEqual(guard_cited(claim, pages, "en").kind, "excerpt")

    def test_mixed_reply_never_promotes_invalid_claims(self):
        pages = [Reading("a", "p. 2", "Six large batteries store power. 11.5 volts. 546 miles.")]
        reply = guard_cited("Six large batteries store power [1]. Hubble uses stored energy. "
                            "Two batteries charge. 11,000 people [1]. 11.5 tons. 546 kilometers. "
                            "Invalid citation [-1].", pages, "en")
        self.assertEqual(reply.kind, "mixed")
        self.assertEqual(reply.cited_slots, (1,))
        self.assertIn("Uncited draft", reply.text)
        for unsafe in ("Two batteries", "11,000", "11.5 tons", "546 kilometers", "[-1]"):
            self.assertNotIn(unsafe, reply.text)

    def test_uncited_battery_answer_visible_without_cited_id(self):
        hit = Hit("battery", "notes.pdf", "pdf", "p. 2", "Six large batteries store electrical power.", 0.9)
        with (tempfile.TemporaryDirectory() as tmp,
              patch("src.rag.engine.retrieve", return_value=[hit]),
              patch("src.rag.engine.file_chunks", return_value=[hit]),
              patch("src.rag.__main__.complete_chat", return_value=
                    Completion("Six large batteries store Hubble's power while it is in Earth's shadow."))):
            path = Path(tmp) / "sessions.db"
            session = Session(path, "orbit")
            turn = _chat_turn("What stores power?", recall=session)
            self.assertIn("Uncited draft", turn.text)
            self.assertIn("Six large batteries store Hubble's power", turn.text)
            self.assertEqual(Session(path, "orbit").turns[-1].cited, ())

    def test_fallback_does_not_seed_a_citation_after_restart(self):
        with (tempfile.TemporaryDirectory() as tmp,
              patch("src.rag.engine.retrieve", return_value=[self.alpha]),
              patch("src.rag.engine.file_chunks", return_value=[self.alpha]),
              patch("src.rag.__main__.complete_chat", return_value=Completion("11,000 people [1]."))):
            path = Path(tmp) / "sessions.db"
            _chat_turn("How many stars does Alpha count?", recall=Session(path, "orbit"))
            old = Session(path, "orbit").turns[-1]
            self.assertEqual(old.cited, ())
            self.assertEqual(old.hint, "")
            self.assertNotIn("11,000", old.answer)
