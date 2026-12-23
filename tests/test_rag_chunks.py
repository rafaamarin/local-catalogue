"""PDF scope and chunk splits. No embedding model and no engine import."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.rag.chunks import (
    group_study_rows,
    skipped_as_out_of_scope,
    split_page,
    split_text,
)

ROOT = Path(__file__).resolve().parents[1]


def _spaced(*cells: str) -> str:
    return (" " * 4).join(cells)


class SplitPageTest(unittest.TestCase):
    def test_heading_starts_a_named_chunk(self) -> None:
        text = "\n".join(
            [
                "Seen before any heading.",
                "introduction",
                "Results",
                "The sample figure was 17 percent.",
                "Discussion",
                "Later text.",
            ]
        )
        chunks = split_page(text, 2)
        self.assertEqual(
            [locator for locator, _ in chunks],
            ["p. 2", "p. 2 § Results", "p. 2 § Discussion"],
        )
        bodies = dict(chunks)
        self.assertEqual(bodies["p. 2"], "Seen before any heading.\nintroduction")
        self.assertEqual(
            bodies["p. 2 § Results"],
            "Results\nThe sample figure was 17 percent.",
        )
        self.assertEqual(bodies["p. 2 § Discussion"], "Discussion\nLater text.")
        self.assertNotIn("Later text.", bodies["p. 2 § Results"])
        self.assertNotIn("49 percent", bodies["p. 2 § Discussion"])

    def test_colon_all_caps_and_named_sections_are_headings(self) -> None:
        text = "\n".join(
            [
                "Introduction",
                "Opening.",
                "Cohort:",
                "Women in Hawaii.",
                "METHODS",
                "We measured the sample.",
                "Discussion of limits",
                "Small sample.",
            ]
        )
        chunks = split_page(text, 9)
        self.assertEqual(
            [locator for locator, _ in chunks],
            [
                "p. 9 § Introduction",
                "p. 9 § Cohort:",
                "p. 9 § METHODS",
                "p. 9 § Discussion of limits",
            ],
        )
        for locator, body in chunks:
            heading = locator.split(" § ", 1)[1]
            self.assertTrue(body.startswith(heading + "\n"), body)

    def test_heading_must_be_at_most_80_characters(self) -> None:
        short = "A" * 80
        long = "B" * 81
        chunks = split_page(f"{short}\nUnder the short heading.\n{long}\nstill prose", 6)
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0][0], f"p. 6 § {short}")
        self.assertIn(long, chunks[0][1])
        self.assertNotIn("§ " + long, chunks[0][0])

    def test_table_block_remains_one_chunk(self) -> None:
        header = _spaced("Type", "n", "percent")
        row = _spaced("16", "10", "49")
        text = "\n".join(
            [
                "Results",
                "Before the table.",
                header,
                row,
                "After the table.",
            ]
        )
        chunks = split_page(text, 2)
        self.assertEqual(
            [locator for locator, _ in chunks],
            ["p. 2 § Results", "p. 2 § Results table", "p. 2 § Results c1"],
        )
        table = chunks[1][1]
        self.assertTrue(table.startswith("Results\n"))
        self.assertIn(header, table)
        self.assertIn(row, table)
        self.assertEqual(table.count("\n"), 2)
        self.assertNotIn("Before the table.", table)
        self.assertNotIn("After the table.", table)
        self.assertIn("Before the table.", chunks[0][1])
        self.assertIn("After the table.", chunks[2][1])

    def test_spaced_all_caps_rows_stay_one_table(self) -> None:
        header = _spaced("TYPE", "N", "PERCENT")
        row = _spaced("oak", "10", "17")
        chunks = split_page(f"{header}\n{row}", 5)
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0][0], "p. 5 table")
        self.assertIn(header, chunks[0][1])
        self.assertIn(row, chunks[0][1])

    def test_long_table_is_not_character_windowed(self) -> None:
        wide = "h\t" + ("x" * 2000)
        text = wide + "\n" + "a\tb\n"
        chunks = split_page(text, 8)
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0][0], "p. 8 table")
        self.assertIn("x" * 2000, chunks[0][1])
        self.assertIn("a\tb", chunks[0][1])
        self.assertNotEqual(chunks[0][1], split_text(text, 1400, 180)[0])

    def test_long_section_falls_back_to_split_text(self) -> None:
        paragraph = ("sample " * 201).strip()
        self.assertGreater(len(paragraph), 1400)
        chunks = split_page(f"Results\n{paragraph}", 7)
        self.assertGreater(len(chunks), 1)
        parts = []
        for locator, body in chunks:
            self.assertTrue(locator.startswith("p. 7 § Results"), locator)
            self.assertTrue(body.startswith("Results\n"), body)
            parts.append(body.split("\n", 1)[1])
        self.assertEqual(parts, split_text(paragraph, 1400, 180))
        self.assertEqual(len({locator for locator, _ in chunks}), len(chunks))

    def test_section_at_the_window_limit_stays_one_chunk(self) -> None:
        body = "a" * 1400
        chunks = split_page(f"Results\n{body}", 1)
        self.assertEqual(chunks, [("p. 1 § Results", f"Results\n{body}")])

    def test_consecutive_uppercase_cells_are_preserved_as_content(self) -> None:
        text = "\n".join(
            [
                "Service classes",
                "ORBIT",
                "BAND",
                "MODE",
                "LEO",
                "UHF",
                "RELAY",
                "HEO",
                "VHF",
                "BURST",
            ]
        )
        chunks = split_page(text, 1)
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0][0], "p. 1")
        for cell in ("ORBIT", "BAND", "MODE", "LEO", "UHF", "RELAY", "HEO", "VHF", "BURST"):
            self.assertIn(cell, chunks[0][1])

    def test_short_uppercase_acronyms_do_not_split_as_headings(self) -> None:
        text = "\n".join(["Overview", "LEO", "400 km altitude", "UHF", "300 MHz band"])
        chunks = split_page(text, 3)
        self.assertEqual([loc for loc, _ in chunks], ["p. 3"])
        self.assertIn("LEO", chunks[0][1])
        self.assertIn("UHF", chunks[0][1])

    def test_real_uppercase_heading_still_starts_named_section(self) -> None:
        text = "\n".join(
            [
                "Opening paragraph.",
                "SPECIAL THANKS",
                "We thank the mission operations team.",
                "MORE INFORMATION",
                "Visit the mission archive for details.",
            ]
        )
        chunks = split_page(text, 15)
        self.assertEqual(
            [loc for loc, _ in chunks],
            ["p. 15", "p. 15 § SPECIAL THANKS", "p. 15 § MORE INFORMATION"],
        )
        self.assertTrue(chunks[1][1].startswith("SPECIAL THANKS\n"))
        self.assertTrue(chunks[2][1].startswith("MORE INFORMATION\n"))

    def test_trailing_uppercase_code_at_eof_is_not_dropped(self) -> None:
        text = "Final paragraph.\nNP-2019-07-2739-HQ"
        chunks = split_page(text, 200)
        joined = "\n".join(body for _, body in chunks)
        self.assertIn("NP-2019-07-2739-HQ", joined)


class ScopeTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.catalog = Path(self.tmp.name) / "scope.csv"
        self.catalog.write_text(
            "source_file,title,in_scope\n"
            "out.pdf,other,False\n"
            "lower.pdf,x,false\n"
            "upper.pdf,x,FALSE\n"
            "padded.pdf,x, False \n"
            "in.pdf,oak,True\n"
            "yes.pdf,oak,TRUE\n",
            encoding="utf-8",
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_in_scope_false_skips_that_pdf(self) -> None:
        self.assertTrue(skipped_as_out_of_scope("out.pdf", self.catalog))
        self.assertTrue(skipped_as_out_of_scope("lower.pdf", self.catalog))
        self.assertTrue(skipped_as_out_of_scope("upper.pdf", self.catalog))
        self.assertTrue(skipped_as_out_of_scope("padded.pdf", self.catalog))
        self.assertTrue(
            skipped_as_out_of_scope("examples/nested/out.pdf", self.catalog)
        )
        self.assertFalse(skipped_as_out_of_scope("out", self.catalog))

    def test_in_scope_true_is_not_skipped(self) -> None:
        self.assertFalse(skipped_as_out_of_scope("in.pdf", self.catalog))
        self.assertFalse(skipped_as_out_of_scope("yes.pdf", self.catalog))

    def test_pdf_with_no_catalog_row_is_not_skipped(self) -> None:
        self.assertFalse(skipped_as_out_of_scope("missing.pdf", self.catalog))
        missing_catalog = Path(self.tmp.name) / "absent.csv"
        self.assertFalse(skipped_as_out_of_scope("out.pdf", missing_catalog))


class StudyLabelTest(unittest.TestCase):
    def test_dataset_with_two_study_labels_yields_two_chunks(self) -> None:
        notes = "n" * 500
        labels = ["Beta"] * 15 + ["Alpha"]
        frame = pd.DataFrame(
            {
                "study_label": labels,
                "reported_value": [str(i) for i in range(16)],
                "notes": [notes] * 16,
            }
        )
        chunks = group_study_rows(frame, "data/processed/source_table_cells.csv", "dataset")
        self.assertEqual([locator for locator, _ in chunks], ["Beta", "Alpha"])
        beta, alpha = (body for _, body in chunks)
        self.assertTrue(beta.startswith("columns: study_label, reported_value, notes\n"))
        self.assertIn("row=1 | study_label=Beta | reported_value=0", beta)
        self.assertIn("row=15 | study_label=Beta | reported_value=14", beta)
        self.assertNotIn("study_label=Alpha", beta)
        self.assertNotIn("reported_value=15", beta)
        self.assertTrue(alpha.startswith("columns: study_label, reported_value, notes\n"))
        self.assertIn("row=16 | study_label=Alpha | reported_value=15", alpha)
        self.assertNotIn("study_label=Beta", alpha)

    def test_smaller_table_is_not_grouped(self) -> None:
        frame = pd.DataFrame(
            {"study_label": ["Alpha", "Beta"], "reported_value": ["1", "2"]}
        )
        self.assertEqual(group_study_rows(frame, "t.csv", "table"), [])
        bare = pd.DataFrame({"reported_value": ["1", "2"]})
        self.assertEqual(group_study_rows(bare, "t.csv", "dataset"), [])


class ImportBoundaryTest(unittest.TestCase):
    def test_import_does_not_load_the_embedding_stack(self) -> None:
        code = (
            "import sys\n"
            "import src.rag.chunks\n"
            "banned = ('sentence_transformers', 'torch', 'duckdb', 'src.rag.engine')\n"
            "loaded = [name for name in banned if name in sys.modules]\n"
            "sys.stderr.write(','.join(loaded))\n"
            "raise SystemExit(1 if loaded else 0)\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", code],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr or result.stdout)

    def test_engine_import_skips_the_index_stack(self) -> None:
        code = (
            "import sys\n"
            "import src.rag.engine\n"
            "banned = ('pandas', 'pymupdf', 'torch', 'transformers', 'sentence_transformers')\n"
            "loaded = [name for name in banned if name in sys.modules]\n"
            "sys.stderr.write(','.join(loaded))\n"
            "raise SystemExit(1 if loaded else 0)\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", code],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr or result.stdout)


if __name__ == "__main__":
    unittest.main()
