import unittest
from unittest.mock import Mock

from src.rag.draft import Reading, guard_cited


READINGS = [
    Reading("pump.pdf", "p. 1",
            "The auxiliary pump runs on 48 V. The outlet is sealed with a gasket."),
    Reading("valve.pdf", "p. 2",
            "The return valve runs on 24 V. The housing has a removable cover."),
]

# passage_support scores recorded with RAG_EMBED_MODEL=google/embeddinggemma-2 (CPU, float32),
# so the suite checks the decision without loading the model.
RECORDED = {
    "La salida está sellada con una junta .": [0.8561, 0.7353],
    "La bomba auxiliar funciona a 48 V .": [0.9037, 0.7397],
    "The housing cover can be removed .": [0.7301, 0.9385],
    "The return valve runs on 24 V .": [0.7968, 0.9769],
    "The return valve runs on 36 V .": [0.7952, 0.9111],
    "The housing has a removable cover .": [0.7488, 0.9823],
    "Hubble observes X-rays from hot gas .": [0.6617, 0.8815],
    "Hubble was launched aboard Discovery .": [0.8839, 0.6362],
}


def recorded(claim, sources):
    return RECORDED[claim]


# "supported" is the gold judgment, independent of the current guard.
CASES = [
    dict(id="translation", text="La salida está sellada con una junta [1].",
         language="es", supported=True, kind="cited", slots=(1,)),
    dict(id="translated_voltage", text="La bomba auxiliar funciona a 48 V [1].",
         language="es", supported=True, kind="cited", slots=(1,)),
    dict(id="paraphrase", text="The housing cover can be removed [2].",
         language="en", supported=True, kind="cited", slots=(2,)),
    dict(id="voltage", text="The return valve runs on 24 V [2].",
         language="en", supported=True, kind="cited", slots=(2,)),
    dict(id="c1_wrong_source", text="La salida está sellada con una junta [2].",
         language="es", supported=False, kind="uncited", slots=()),
    dict(id="voltage_wrong_source", text="La bomba auxiliar funciona a 48 V [2].",
         language="es", supported=False, kind="excerpt", slots=()),
    dict(id="invented_voltage", text="The return valve runs on 36 V [2].",
         language="en", supported=False, kind="excerpt", slots=()),
    dict(id="missing_slot", text="The housing has a removable cover [3].",
         language="en", supported=False, kind="excerpt", slots=()),
]


class CitationRegressionTest(unittest.TestCase):
    def test_baseline_counts_and_reply_kinds(self):
        good = bad = accepted = rejected = 0
        for case in CASES:
            with self.subTest(case=case["id"]):
                reply = guard_cited(case["text"], READINGS, case["language"], support=recorded)
                self.assertEqual((reply.kind, reply.cited_slots), (case["kind"], case["slots"]))
                if case["supported"]:
                    good += 1
                    accepted += reply.kind == "cited"
                else:
                    bad += 1
                    rejected += reply.kind != "cited"
        self.assertEqual((accepted, good, rejected, bad), (4, 4, 4, 4))
        print(f"guard_cited baseline: buenos aceptados {accepted}/{good}, "
              f"malos rechazados {rejected}/{bad}", flush=True)

    def test_c1_rejects_nonnumeric_claim_citing_the_wrong_source(self):
        case = next(case for case in CASES if case["id"] == "c1_wrong_source")
        reply = guard_cited(case["text"], READINGS, case["language"], support=recorded)
        self.assertEqual(reply.kind, "uncited")
        self.assertNotIn("[2]", reply.text)
        self.assertIn("La salida está sellada con una junta. (la fuente 2 no lo respalda)", reply.text)

    def test_swapped_subject_cites_the_other_telescope(self):
        pages = [Reading("a.pdf", "p. 1", "Hubble was launched in 1990 aboard Discovery."),
                 Reading("b.pdf", "p. 2", "Chandra observes X-rays from hot gas.")]
        reply = guard_cited("Hubble was launched aboard Discovery [1]. Hubble observes X-rays from hot gas [1].",
                            pages, "en", support=recorded)
        self.assertEqual((reply.kind, reply.cited_slots), ("mixed", (1,)))
        self.assertIn("Hubble observes X-rays from hot gas. (source 1 does not support this)", reply.text)

    def test_close_scores_keep_the_citation(self):
        claim = "The outlet is sealed [1]."
        for scores, kind in (([0.80, 0.81], "cited"), ([0.80, 0.83], "uncited")):
            with self.subTest(scores=scores):
                reply = guard_cited(claim, READINGS, "en", support=lambda _claim, _sources: scores)
                self.assertEqual(reply.kind, kind)

    def test_without_an_alternative_passage_support_is_not_asked(self):
        support = Mock()
        reply = guard_cited("The outlet is sealed [1].", READINGS[:1], "en", support=support)
        self.assertEqual(reply.kind, "cited")
        both = guard_cited("The outlet is sealed [1][2].", READINGS, "en", support=support)
        self.assertEqual(both.kind, "cited")
        support.assert_not_called()

    def test_without_support_only_figures_are_checked(self):
        case = next(case for case in CASES if case["id"] == "c1_wrong_source")
        self.assertEqual(guard_cited(case["text"], READINGS, case["language"]).kind, "cited")


class CitationBoundaryTest(unittest.TestCase):
    alpha = None
    beta = None

    @classmethod
    def setUpClass(cls):
        from src.rag.engine import Hit
        cls.alpha = Hit("a", "pump.pdf", "pdf", "p. 1",
                        "The auxiliary pump runs on 48 V. The outlet is sealed with a gasket.", 0.8)
        cls.beta = Hit("b", "valve.pdf", "pdf", "p. 2",
                       "The return valve runs on 24 V. The housing has a removable cover.", 0.8)

    def _run_turn(self, answer: str, *, limits=None, support_patch=None):
        from unittest.mock import patch
        from src.rag.__main__ import _chat_turn
        from src.rag.draft import Completion
        from src.rag.options import Options

        limits = limits if limits is not None else Options()
        support_ctx = (patch("src.rag.engine.passage_support", **support_patch)
                       if support_patch is not None
                       else patch("src.rag.engine.passage_support", side_effect=recorded))
        with (
            patch("src.rag.engine.retrieve", return_value=[self.alpha, self.beta]),
            patch("src.rag.engine.file_chunks", side_effect=lambda path: [self.alpha] if path == "pump.pdf" else [self.beta]),
            patch("src.rag.__main__.complete_chat", return_value=Completion(answer)),
            support_ctx as support,
        ):
            turn = _chat_turn("Compare the pump and the valve", limits=limits)
        return turn, support

    def test_catalog_turn_skips_passage_support_by_default(self):
        turn, support = self._run_turn("La salida está sellada con una junta [2].")
        support.assert_not_called()
        self.assertIn("La salida está sellada con una junta [2].", turn.text)

    def test_catalog_turn_calls_passage_support_when_enabled(self):
        from src.rag.options import Options

        turn, support = self._run_turn(
            "La salida está sellada con una junta [2].",
            limits=Options(verify_citations=True),
        )
        self.assertEqual(support.call_count, 1)
        self.assertNotIn("junta [2]", turn.text)
        self.assertIn("source 2 does not support this", turn.text)

    def test_catalog_turn_keeps_answer_and_warns_when_passage_support_fails(self):
        from src.rag.options import Options

        turn, support = self._run_turn(
            "The auxiliary pump runs on 48 V [1].",
            limits=Options(verify_citations=True),
            support_patch={"side_effect": RuntimeError("Set RAG_EMBED_MODEL")},
        )
        self.assertEqual(support.call_count, 1)
        self.assertNotIn("The model did not answer", turn.text)
        self.assertIn("The auxiliary pump runs on 48 V [1].", turn.text)
        self.assertIn("Citation support check unavailable", turn.text)

    def test_window_vectors_cache_separates_embedding_identities(self):
        from pathlib import Path
        from unittest.mock import patch
        from src.rag import engine

        engine._window_vectors.cache_clear()
        id_a = engine.Embedder("rev-a", Path("/models/a"))
        id_b = engine.Embedder("rev-b", Path("/models/b"))
        seen = []

        def fake_embed(texts, *, prompt_name, identity=None):
            seen.append((prompt_name, identity))
            vec = [1.0, 0.0] if identity == id_a else [0.0, 1.0]
            return [vec for _ in texts]

        with (
            patch.object(engine, "embedding_identity", side_effect=[id_a, id_b]),
            patch.object(engine, "embed_texts", side_effect=fake_embed),
        ):
            first = engine.passage_support("claim", ["Same source text."])
            second = engine.passage_support("claim", ["Same source text."])

        self.assertEqual(first, [1.0])
        self.assertEqual(second, [1.0])
        self.assertEqual([ident for name, ident in seen if name == engine.DOCUMENT_PROMPT], [id_a, id_b])

    def test_contradictory_uncited_passage_does_not_withdraw_cited_claim(self):
        from src.rag.draft import Reading, guard_cited

        readings = [
            Reading("p1.pdf", "p. 1", "The pump runs on 48 V."),
            Reading("p2.pdf", "p. 2", "The return valve runs on 24 V."),
            Reading("p3.pdf", "p. 3", "The pump runs on 48 V and the return valve runs on 12 V."),
        ]
        reply = guard_cited(
            "The pump runs on 48 V and the return valve runs on 24 V [1][2].",
            readings,
            "en",
            support=lambda _s, _srcs: [0.9051, 0.9003, 0.9565],
        )
        self.assertEqual(reply.kind, "cited")
        self.assertEqual(reply.cited_slots, (1, 2))
        self.assertNotIn("does not support", reply.text)

    def test_passage_support_uses_resolved_catalog_identity(self):
        from contextlib import contextmanager
        from pathlib import Path
        from unittest.mock import patch
        from src.rag import engine
        from src.rag.__main__ import _chat_turn
        from src.rag.draft import Completion
        from src.rag.options import Options

        engine._window_vectors.cache_clear()
        pinned = engine.Embedder("hub:pinned-revision", Path("/models/pinned"))
        seen = []

        def fake_embed(texts, *, prompt_name, identity=None):
            seen.append((prompt_name, identity))
            return [[1.0, 0.0] for _ in texts]

        with (
            patch.object(engine, "embedding_identity", side_effect=AssertionError("must not resolve unpinned")),
            patch.object(engine, "embed_texts", side_effect=fake_embed),
        ):
            scores = engine.passage_support("claim", ["Source text."], identity=pinned)
        self.assertEqual(scores, [1.0])
        self.assertTrue(seen and all(ident == pinned for _, ident in seen))

        @contextmanager
        def fake_catalog_read():
            yield engine.CatalogRead(identity=pinned)

        with (
            patch("src.rag.engine.catalog_read", fake_catalog_read),
            patch("src.rag.engine.retrieve", return_value=[self.alpha, self.beta]),
            patch("src.rag.engine.file_chunks", side_effect=lambda path: [self.alpha] if path == "pump.pdf" else [self.beta]),
            patch("src.rag.__main__.complete_chat", return_value=Completion("The outlet is sealed with a gasket [2].")),
            patch("src.rag.engine.passage_support", return_value=[0.95, 0.20]) as support,
        ):
            _chat_turn("Compare the pump and the valve", limits=Options(verify_citations=True))
        support.assert_called_once()
        self.assertEqual(support.call_args.kwargs.get("identity"), pinned)

    def test_withdrawn_citation_remembered_clean_and_repeat_detected(self):
        from pathlib import Path
        from unittest.mock import patch
        from src.rag import __main__ as main_mod
        from src.rag.chat import Trace, Turn, plain_prose
        from src.rag.draft import Completion, earlier_block
        from src.rag.options import Options

        class DummyRecall:
            def __init__(self):
                self.turns = []
            def remember(self, turn, request=None):
                self.turns.append(turn)

        recall = DummyRecall()

        def run(question, answer):
            with (
                patch("src.rag.engine.retrieve", return_value=[self.alpha, self.beta]),
                patch("src.rag.engine.file_chunks", side_effect=lambda path: [self.alpha] if path == "pump.pdf" else [self.beta]),
                patch("src.rag.__main__.complete_chat", return_value=Completion(answer)),
                patch("src.rag.engine.passage_support", return_value=[0.95, 0.20]),
            ):
                return main_mod._catalog_turn(
                    question, Trace, Turn, plain_prose, False, Path("/tmp"),
                    recall=recall, limits=Options(verify_citations=True),
                )

        t1 = run("What is the pump and valve configuration?", "The outlet is sealed with a gasket [2].")
        self.assertIn("Uncited draft", t1.text)
        self.assertIn("source 2 does not support this", t1.text)
        self.assertEqual(recall.turns[0].answer, "The outlet is sealed with a gasket.")
        self.assertNotIn("Uncited draft", earlier_block(recall.turns))
        self.assertNotIn("does not support", earlier_block(recall.turns))

        run("And is it removable?", "The outlet is sealed with a gasket [2].")
        self.assertEqual(recall.turns[1].kind, "excerpt")

        # Mixed reply (sentence 1 withdrawn, sentence 2 kept) preserves order for repeat detection.
        mixed_recall = DummyRecall()
        mixed_answer = "The outlet is sealed with a gasket [2]. The return valve runs on 24 V [2]."
        for q in ("What is the pump and valve configuration?", "And is it removable?"):
            with (
                patch("src.rag.engine.retrieve", return_value=[self.alpha, self.beta]),
                patch("src.rag.engine.file_chunks", side_effect=lambda path: [self.alpha] if path == "pump.pdf" else [self.beta]),
                patch("src.rag.__main__.complete_chat", return_value=Completion(mixed_answer)),
                patch("src.rag.engine.passage_support", side_effect=[[0.95, 0.20], [0.20, 0.95]]),
            ):
                main_mod._catalog_turn(
                    q, Trace, Turn, plain_prose, False, Path("/tmp"),
                    recall=mixed_recall, limits=Options(verify_citations=True),
                )
        self.assertEqual(mixed_recall.turns[0].answer,
                         "The outlet is sealed with a gasket. The return valve runs on 24 V [2].")
        self.assertEqual(mixed_recall.turns[1].kind, "excerpt")

    def test_support_failure_scoped_keeps_prior_withdrawal_and_surfaces_bug(self):
        from src.rag.draft import Reading, guard_cited

        readings = [
            Reading("a.pdf", "p. 1", "The outlet is sealed with a gasket."),
            Reading("b.pdf", "p. 2", "The return valve runs on 24 V."),
        ]
        calls = iter([[0.95, 0.20], RuntimeError("second call failed")])

        def flaky(_s, _srcs):
            item = next(calls)
            if isinstance(item, Exception):
                raise item
            return item

        reply = guard_cited(
            "The outlet is sealed with a gasket [2]. The return valve runs on 24 V [2].",
            readings,
            "en",
            support=flaky,
        )
        self.assertEqual(reply.kind, "mixed")
        self.assertIn("The return valve runs on 24 V [2].", reply.text)
        self.assertIn("The outlet is sealed with a gasket. (source 2 does not support this)", reply.text)
        self.assertIn("Citation support check unavailable; only figures were checked.", reply.notices)

        with self.assertRaises(ValueError):
            guard_cited("The outlet is sealed with a gasket [1].", readings, "en", support=lambda _s, _srcs: [])
        with self.assertRaises(TypeError):
            guard_cited("The outlet is sealed with a gasket [1].", readings, "en", support=lambda _s, _srcs: None)

    def test_non_finite_support_score_warns_as_unavailable(self):
        from src.rag.draft import Reading, guard_cited

        readings = [
            Reading("a.pdf", "p. 1", "The outlet is sealed with a gasket."),
            Reading("b.pdf", "p. 2", "The return valve runs on 24 V."),
        ]
        reply = guard_cited(
            "The outlet is sealed with a gasket [2].",
            readings,
            "en",
            support=lambda _s, _srcs: [1.0, float("nan")],
        )
        self.assertEqual(reply.kind, "cited")
        self.assertIn("Citation support check unavailable; only figures were checked.", reply.notices)

    def test_withdrawal_note_plural_agreement(self):
        from src.rag.draft import Reading, guard_cited

        readings = [
            Reading("a.pdf", "p. 1", "The valve is open."),
            Reading("b.pdf", "p. 2", "The cover is removable."),
            Reading("c.pdf", "p. 3", "The outlet is sealed with a gasket."),
        ]
        en = guard_cited(
            "The outlet is sealed with a gasket [1][2].",
            readings,
            "en",
            support=lambda _s, _srcs: [0.2, 0.3, 0.95],
        )
        es = guard_cited(
            "La salida está sellada con una junta [1][2].",
            readings,
            "es",
            support=lambda _s, _srcs: [0.2, 0.3, 0.95],
        )
        self.assertIn("(sources 1 and 2 do not support this)", en.text)
        self.assertIn("(las fuentes 1 y 2 no lo respaldan)", es.text)
