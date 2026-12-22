import unittest

from src.rag.draft import Reading, guard_cited


READINGS = [
    Reading("pump.pdf", "p. 1",
            "The auxiliary pump runs on 48 V. The outlet is sealed with a gasket."),
    Reading("valve.pdf", "p. 2",
            "The return valve runs on 24 V. The housing has a removable cover."),
]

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
         language="es", supported=False, kind="cited", slots=(2,)),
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
                reply = guard_cited(case["text"], READINGS, case["language"])
                self.assertEqual((reply.kind, reply.cited_slots), (case["kind"], case["slots"]))
                if case["supported"]:
                    good += 1
                    accepted += reply.kind == "cited"
                else:
                    bad += 1
                    rejected += reply.kind == "excerpt"
        self.assertEqual((accepted, good, rejected, bad), (4, 4, 3, 4))
        print(f"guard_cited baseline: buenos aceptados {accepted}/{good}, "
              f"malos rechazados {rejected}/{bad}", flush=True)

    @unittest.expectedFailure
    def test_c1_rejects_nonnumeric_claim_citing_the_wrong_source(self):
        # P1 should invert the current C1 baseline in CASES.
        case = next(case for case in CASES if case["id"] == "c1_wrong_source")
        reply = guard_cited(case["text"], READINGS, case["language"])
        self.assertNotEqual(reply.kind, "cited")
