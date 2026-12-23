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
