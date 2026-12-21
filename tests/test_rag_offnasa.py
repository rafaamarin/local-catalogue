import tempfile
import unittest
from collections import Counter
from pathlib import Path

import pymupdf

from scripts.make_offnasa_fixtures import make_fixtures
from src.rag.draft import Reading, guard_cited
from src.rag.engine import chunk_pdf
from src.rag.evaluation import load_cases


EVAL_SET = Path(__file__).resolve().parents[1] / "eval" / "offnasa_v1.jsonl"
INVENTORY_HEADER = "STATION SENSOR CHANNEL"
COLUMN_ORDER = [
    "Inspect the inlet seal.",
    "Then open the bypass valve.",
    "Log the result in the register.",
    "Then notify the duty operator.",
]
STALE_PRICE = "El filtro Harbor cuesta actualmente 18 EUR [1]."


class OffnasaTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.corpus = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        make_fixtures(cls.corpus)
        cls.chunks = {}
        for path in sorted(cls.corpus.glob("*.pdf")):
            chunks, _ = chunk_pdf(path, path.name)
            cls.chunks[path.name] = {chunk.locator: chunk.chunk_text for chunk in chunks}

    def test_borderless_uppercase_cells_are_dropped_today(self):
        chunks = self.chunks["service_classes.pdf"]
        self.assertEqual(list(chunks), ["p. 1"])
        self.assertEqual(chunks["p. 1"].splitlines()[1:], ["Service classes"])

    @unittest.expectedFailure
    def test_borderless_uppercase_rows_are_preserved(self):
        text = " ".join(self.chunks["service_classes.pdf"].values())
        for row in ("LEO UHF RELAY", "HEO VHF BURST", "GEO SHF BEACON"):
            self.assertRegex(text, r"\b" + r"\s+".join(row.split()) + r"\b")

    def test_continuation_keeps_rows_but_loses_header_today(self):
        chunks = self.chunks["station_inventory.pdf"]
        first = [" ".join(line.split()) for line in chunks["p. 1 table"].splitlines()[1:]]
        continued = [" ".join(line.split()) for line in chunks["p. 2 table"].splitlines()[1:]]
        self.assertEqual(first, [INVENTORY_HEADER, "ALPHA RADAR COPPER", "BRAVO LIDAR FIBER"])
        self.assertEqual(continued, ["DELTA SONAR ACOUSTIC", "ECHO CAMERA RADIO"])

    @unittest.expectedFailure
    def test_continuation_inherits_column_header(self):
        chunks = self.chunks["station_inventory.pdf"]
        continuation = " ".join(text for locator, text in chunks.items() if locator.startswith("p. 2"))
        self.assertIn(INVENTORY_HEADER, " ".join(continuation.split()))

    def test_two_columns_are_interleaved_today(self):
        text = self.chunks["inspection_protocol.pdf"]["p. 1"]
        left_top, left_bottom, right_top, right_bottom = COLUMN_ORDER
        self.assertEqual(text.splitlines()[1:], [left_top, right_top, left_bottom, right_bottom])

    @unittest.expectedFailure
    def test_two_columns_are_read_left_then_right(self):
        chunks = self.chunks["inspection_protocol.pdf"]
        lines = [line for text in chunks.values() for line in text.splitlines()[1:]]
        self.assertEqual(lines, COLUMN_ORDER)

    def test_dev_eval_gold_pages_exist_and_contain_the_answers(self):
        cases = load_cases(EVAL_SET, "dev")
        self.assertEqual(cases, load_cases(EVAL_SET, "all"))
        counts = Counter(case.type for case in cases)
        for scenario in ("borderless-table", "continued-table", "two-columns", "versioned-prices"):
            self.assertGreaterEqual(counts[scenario], 2, scenario)
        for case in cases:
            with self.subTest(case=case.id):
                with pymupdf.open(self.corpus / case.doc) as pdf:
                    self.assertLessEqual(max(case.gold_pages), len(pdf))
                    text = " ".join(pdf[page - 1].get_text() for page in case.gold_pages)
                self.assertIn(case.answer, text)

    def price_readings(self):
        return [
            Reading(doc, "p. 1", self.chunks[doc]["p. 1"])
            for doc in ("harbor_prices_old.pdf", "harbor_prices_current.pdf")
        ]

    def test_superseded_price_is_cited_as_current_without_notice_today(self):
        readings = self.price_readings()
        self.assertIn("Superseded edition", readings[0].text)
        self.assertIn("Current edition", readings[1].text)
        reply = guard_cited(STALE_PRICE, readings, "es")
        self.assertEqual((reply.kind, reply.text, reply.cited_slots, reply.notices),
                         ("cited", STALE_PRICE, (1,), ()))
        self.assertEqual(guard_cited(STALE_PRICE.replace("[1]", "[2]"), readings, "es").kind,
                         "excerpt")
        current = guard_cited("El filtro Harbor cuesta actualmente 24 EUR [2].", readings, "es")
        self.assertEqual((current.kind, current.cited_slots), ("cited", (2,)))

    @unittest.expectedFailure
    def test_superseded_price_is_rejected_when_claimed_as_current(self):
        reply = guard_cited(STALE_PRICE, self.price_readings(), "es")
        self.assertNotEqual(reply.kind, "cited")
