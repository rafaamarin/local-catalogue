"""Filter a findings table and render a deterministic note. No index and no model.

The rows live in tests/fixtures/findings.csv. Replace that file, or point a
test at another CSV with the same header, to try your own table. See
tests/README.md. These tests do not open data/.
"""

from __future__ import annotations

import hashlib
import subprocess
import sys
import tempfile
import unittest
from datetime import date
from pathlib import Path

from src.rag.investigate import (
    accept_candidate,
    group_match,
    load_findings,
    note_slug,
    propose_candidate,
    propose_from_path,
    query_findings,
    render_candidate,
    render_note,
    write_note,
)

ROOT = Path(__file__).resolve().parents[1]
FINDINGS = ROOT / "tests" / "fixtures" / "findings.csv"
OAK = dict(outcome="open", group="oak", statistic="percent", timepoint="6-month")


def _section(note: str, heading: str) -> str:
    rest = note.split(f"## {heading}\n", 1)[1]
    next_heading = rest.find("\n## ")
    if next_heading == -1:
        return rest
    return rest[:next_heading]


class InvestigateTest(unittest.TestCase):
    def test_group_match_is_a_folded_substring(self) -> None:
        self.assertTrue(group_match("oak", "Oak"))
        self.assertTrue(group_match("oak", "oak north"))
        self.assertTrue(group_match("oak", "oak-north"))
        self.assertTrue(group_match("oak north", "oaknorth"))
        self.assertFalse(group_match("oak", ""))
        self.assertFalse(group_match("oak", "pine"))
        self.assertFalse(group_match("pine", "oak-north"))

    def test_oak_percent_accepts_f01_then_f02(self) -> None:
        rows = load_findings(FINDINGS)
        accepted, rejected = query_findings(rows, **OAK)

        self.assertEqual(
            [row["record_id"] for row in accepted],
            ["north_2001_f01", "north_2001_f02"],
        )
        self.assertEqual([row["reported_value"] for row in accepted], ["17%", "18%"])
        for row in accepted:
            self.assertIn(row["reported_value"], row["exact_quote"])
        self.assertEqual(rejected, [])

        note = render_note(accepted, rejected, **OAK)
        self.assertTrue(note.startswith("# open / oak / percent / 6-month\n"))
        self.assertIn(
            "outcome=open, group=oak, statistic=percent, timepoint=6-month",
            _section(note, "Question"),
        )
        findings = _section(note, "Findings")
        table = findings.split("\n### ", 1)[0]
        self.assertIn(
            "| record_id | study_label | group | timepoint | statistic | reported_value | unit_text | definition_used | page_or_table | notes |",
            table,
        )
        self.assertLess(table.index("north_2001_f01"), table.index("north_2001_f02"))
        self.assertNotIn("held", table)
        self.assertIn(f"### north_2001_f01\n\n> {accepted[0]['exact_quote']}", note)
        self.assertIn(f"### north_2001_f02\n\n> {accepted[1]['exact_quote']}", note)
        self.assertLess(note.index("### north_2001_f01"), note.index("### north_2001_f02"))
        pool = _section(note, "Do not pool")
        self.assertIn("- north_2001_f01 vs north_2001_f02: reported_value", pool)
        self.assertNotIn("Nothing to separate.", pool)
        self.assertIn("None.", _section(note, "Rejected"))
        self.assertNotIn("reported_value is not in the quote", _section(note, "Rejected"))

    def test_median_months_names_group(self) -> None:
        rows = load_findings(FINDINGS)
        accepted, rejected = query_findings(rows, outcome="open", statistic="median_months")
        by_id = {row["record_id"]: row for row in accepted}
        self.assertIn("west_2001_f01", by_id)
        self.assertIn("west_2001_f02", by_id)
        self.assertEqual(by_id["west_2001_f01"]["reported_value"], "4.0 months")
        self.assertEqual(by_id["west_2001_f02"]["reported_value"], "9.0 months")
        self.assertNotIn("west_2001_f01", [row["record_id"] for row in rejected])
        self.assertNotIn("west_2001_f02", [row["record_id"] for row in rejected])
        note = render_note(accepted, rejected, outcome="open", statistic="median_months")
        self.assertIn(
            "- west_2001_f01 vs west_2001_f02: group, reported_value",
            _section(note, "Do not pool"),
        )

    def test_other_outcome_is_not_open(self) -> None:
        rows = load_findings(FINDINGS)
        by_id = {row["record_id"]: row for row in rows}
        self.assertEqual(by_id["west_2001_f03"]["outcome"], "other")
        accepted, rejected = query_findings(rows, outcome="open", statistic="median_months")
        ids = [row["record_id"] for row in accepted + rejected]
        self.assertNotIn("west_2001_f03", ids)

    def test_pine_with_the_same_flags_returns_f03_only(self) -> None:
        rows = load_findings(FINDINGS)
        accepted, rejected = query_findings(
            rows, outcome="open", group="pine", statistic="percent", timepoint="6-month"
        )
        self.assertEqual([row["record_id"] for row in accepted], ["north_2001_f03"])
        self.assertEqual(accepted[0]["reported_value"], "18%")
        self.assertIn("18%", accepted[0]["exact_quote"])
        self.assertEqual(rejected, [])

    def test_oak_skips_other_groups_and_an_empty_cell(self) -> None:
        rows = load_findings(FINDINGS)
        accepted, rejected = query_findings(rows, group="oak")
        ids = [row["record_id"] for row in accepted + rejected]
        self.assertIn("north_2001_f01", ids)
        self.assertIn("north_2001_f02", ids)
        for forbidden in (
            "north_2001_f03",
            "north_2001_f04",
            "north_2001_f05",
            "north_2001_f06",
        ):
            self.assertNotIn(forbidden, ids)
        for row in accepted + rejected:
            group = row["group"]
            self.assertTrue(group_match("oak", group))
            self.assertNotEqual(group.replace(" ", "").casefold(), "")

    def test_exact_timepoint_does_not_match_a_longer_label(self) -> None:
        rows = load_findings(FINDINGS)
        accepted, rejected = query_findings(
            rows, outcome="open", statistic="percent", timepoint="6-month"
        )
        ids = {row["record_id"] for row in accepted + rejected}
        self.assertIn("north_2001_f01", ids)
        self.assertNotIn("north_2001_f05", ids)
        self.assertNotIn("north_2001_f06", ids)

    def test_value_missing_from_quote_is_rejected_and_named(self) -> None:
        good = {
            "record_id": "temp_good",
            "study_label": "temp",
            "outcome": "open",
            "group": "oak",
            "timepoint": "6-month",
            "statistic": "percent",
            "reported_value": "17%",
            "unit_text": "%",
            "definition_used": "",
            "page_or_table": "p. 1",
            "exact_quote": "Oak held 17% in this sentence.",
            "notes": "kept",
        }
        bad = {
            **good,
            "record_id": "temp_bad",
            "reported_value": "99%",
            "exact_quote": "No percentage appears in this sentence.",
            "notes": "dropped",
        }
        accepted, rejected = query_findings([good, bad], **OAK)

        self.assertEqual([row["record_id"] for row in accepted], ["temp_good"])
        self.assertEqual([row["record_id"] for row in rejected], ["temp_bad"])
        note = render_note(accepted, rejected, **OAK)
        findings = _section(note, "Findings")
        self.assertIn("temp_good", findings)
        self.assertNotIn("temp_bad", findings)
        self.assertNotIn("No percentage appears", findings)
        rejected_section = _section(note, "Rejected")
        self.assertIn("- temp_bad: reported_value is not in the quote", rejected_section)
        self.assertNotIn("None.", rejected_section)

    def test_shared_quote_and_group_are_both_named(self) -> None:
        quote = "Oak held 17% and pine held 18% in one sentence."
        rows = [
            {
                "record_id": "row_a",
                "study_label": "same",
                "outcome": "open",
                "group": "oak",
                "timepoint": "6-month",
                "statistic": "percent",
                "reported_value": "17%",
                "unit_text": "%",
                "definition_used": "",
                "exact_quote": quote,
            },
            {
                "record_id": "row_b",
                "study_label": "same",
                "outcome": "open",
                "group": "pine",
                "timepoint": "6-month",
                "statistic": "percent",
                "reported_value": "18%",
                "unit_text": "%",
                "definition_used": "",
                "exact_quote": quote,
            },
        ]
        accepted, rejected = query_findings(rows, outcome="open", statistic="percent")
        note = render_note(accepted, rejected, outcome="open", statistic="percent")
        self.assertIn("- row_a vs row_b: group, reported_value", _section(note, "Do not pool"))

    def test_empty_accept_still_prints_four_sections(self) -> None:
        rows = load_findings(FINDINGS)
        accepted, rejected = query_findings(rows, outcome="not-in-the-table")
        self.assertEqual((accepted, rejected), ([], []))
        note = render_note(accepted, rejected, outcome="not-in-the-table")
        cursor = 0
        for heading in ("# not-in-the-table", "## Question", "## Findings", "## Do not pool", "## Rejected"):
            found = note.index(heading, cursor)
            self.assertGreaterEqual(found, cursor)
            cursor = found + len(heading)
        self.assertIn("outcome=not-in-the-table", _section(note, "Question"))
        self.assertNotIn("group=", note)
        self.assertIn("No rows in the findings table match this query.", _section(note, "Findings"))
        self.assertIn("Nothing to separate.", _section(note, "Do not pool"))
        self.assertIn("None.", _section(note, "Rejected"))

    def test_slug_drops_spaces_and_keeps_set_flags(self) -> None:
        self.assertEqual(
            note_slug(outcome="open", group="A", statistic="percent", timepoint="6-month"),
            "open-a-percent-6-month",
        )
        self.assertEqual(note_slug(group="oak north"), "oaknorth")
        self.assertEqual(note_slug(outcome="Open"), "open")

    def test_write_note_uses_the_date_and_collision_suffix(self) -> None:
        on = date(2026, 12, 3)
        slug = "open-oak-percent-6-month"
        text = "# open / oak / percent / 6-month\n"
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            first = write_note(text, notes_dir=tmp_path, on=on, slug=slug)
            second = write_note(text, notes_dir=tmp_path, on=on, slug=slug)
            third = write_note(text, notes_dir=tmp_path, on=on, slug=slug)
            self.assertEqual(first, tmp_path / "2026-12-03-open-oak-percent-6-month.md")
            self.assertEqual(second, tmp_path / "2026-12-03-open-oak-percent-6-month-2.md")
            self.assertEqual(third, tmp_path / "2026-12-03-open-oak-percent-6-month-3.md")
            self.assertEqual(first.read_text(encoding="utf-8"), text)
            self.assertEqual(second.read_text(encoding="utf-8"), text)
            self.assertFalse((ROOT / "notes" / first.name).exists())

    def test_import_does_not_load_embedding_modules(self) -> None:
        code = (
            "import sys\n"
            "import src.rag.investigate\n"
            "loaded = [name for name in ('sentence_transformers', 'torch') if name in sys.modules]\n"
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

    def test_propose_oak_percent_accepts_first_unit(self) -> None:
        page = "Oak held 17% (range 11-20) at 6 months"
        candidate = propose_candidate(page, "open", "oak", "percent", "6-month")
        self.assertIsNotNone(candidate)
        self.assertEqual(candidate["reported_value"], "17%")
        self.assertIn(page, candidate["exact_quote"])
        self.assertEqual(candidate["outcome"], "open")
        self.assertEqual(candidate["group"], "oak")
        self.assertEqual(candidate["statistic"], "percent")
        self.assertEqual(candidate["timepoint"], "6-month")
        self.assertTrue(accept_candidate(candidate))
        rendered = render_candidate(candidate)
        self.assertIn("- reported_value: 17%", rendered)
        self.assertIn("- accepted: yes", rendered)
        self.assertIn(f"> {page}", rendered)

    def test_middle_dot_months_is_kept_when_it_is_first(self) -> None:
        page = "Oak lasted 4·25 months (17% later)."
        candidate = propose_candidate(page, "open", "oak", "median_months", "")
        self.assertIsNotNone(candidate)
        self.assertEqual(candidate["reported_value"], "4·25 months")
        self.assertIn("4·25 months", candidate["exact_quote"])
        self.assertNotIn("4.25", candidate["reported_value"])
        self.assertTrue(accept_candidate(candidate))

        decimal = propose_candidate(
            "Oak lasted 4.25 months.",
            "open",
            "oak",
            "median_months",
            "",
        )
        self.assertIsNotNone(decimal)
        self.assertEqual(decimal["reported_value"], "4.25 months")
        self.assertIn("4.25 months", decimal["exact_quote"])

    def test_crafted_value_missing_from_quote_is_rejected(self) -> None:
        self.assertFalse(
            accept_candidate(
                {
                    "reported_value": "99%",
                    "exact_quote": "Oak held 17% (range 11-20) at 6 months",
                }
            )
        )
        self.assertFalse(accept_candidate({}))
        self.assertFalse(accept_candidate({"reported_value": "17%"}))
        self.assertFalse(accept_candidate({"exact_quote": "Oak held 17%"}))
        self.assertFalse(accept_candidate(None))

    def test_page_without_group_and_number_returns_none(self) -> None:
        self.assertIsNone(propose_candidate("Plain background text.", "open", "oak", "percent", "6-month"))
        self.assertIsNone(propose_candidate("Oak was common in this note.", "open", "oak", "percent", "6-month"))
        self.assertIsNone(propose_candidate("The share was 17% at follow-up.", "open", "oak", "percent", "6-month"))
        self.assertIsNone(
            propose_candidate(
                "Oak was common. The share was 17% at follow-up.",
                "open",
                "oak",
                "percent",
                "6-month",
            )
        )

    def test_propose_from_does_not_touch_the_fixture(self) -> None:
        before = _file_stamp(FINDINGS)
        page_text = "Oak held 17% (range 11-20) at 6 months\n"
        with tempfile.TemporaryDirectory() as tmp:
            page = Path(tmp) / "page.txt"
            page.write_text(page_text, encoding="utf-8")
            result = subprocess.run(
                [
                    str(ROOT / ".venv" / "bin" / "python"),
                    "-m",
                    "src.rag",
                    "investigate",
                    "--propose-from",
                    str(page),
                    "--group",
                    "oak",
                    "--outcome",
                    "open",
                    "--statistic",
                    "percent",
                    "--timepoint",
                    "6-month",
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=False,
                timeout=30,
            )
        after = _file_stamp(FINDINGS)
        self.assertEqual(result.returncode, 0, result.stderr or result.stdout)
        self.assertEqual(before, after)
        self.assertEqual(
            result.stdout,
            "\n".join(
                [
                    "## Candidate",
                    "",
                    "- outcome: open",
                    "- group: oak",
                    "- statistic: percent",
                    "- timepoint: 6-month",
                    "- reported_value: 17%",
                    "- accepted: yes",
                    "",
                    "> Oak held 17% (range 11-20) at 6 months",
                    "",
                ]
            ),
        )

    def test_propose_from_path_miss_prints_no_candidate(self) -> None:
        before = _file_stamp(FINDINGS)
        with tempfile.TemporaryDirectory() as tmp:
            page = Path(tmp) / "page.txt"
            page.write_text("No figure in this note.\n", encoding="utf-8")
            text = propose_from_path(page, group="oak", outcome="open")
        self.assertEqual(text, "No candidate.\n")
        self.assertEqual(_file_stamp(FINDINGS), before)


def _file_stamp(path: Path) -> tuple[str, int, int]:
    data = path.read_bytes()
    stat = path.stat()
    return hashlib.sha256(data).hexdigest(), stat.st_mtime_ns, stat.st_size


if __name__ == "__main__":
    unittest.main()
