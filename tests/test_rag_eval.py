"""Pure scoring and CLI behavior. No real index, embedding model or writer."""

import json
import random
import tempfile
import unittest
from collections import Counter, defaultdict
from contextlib import chdir, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from src.rag import engine
from src.rag.ranking import Decision
from src.rag.__main__ import main
from src.rag.evaluation import Case, Observation, load_cases, metrics, page_ranks

CASE = Case("a", "What happened?", "a.pdf", (7, 9), "reference", "multi-hop", "dev")


def hit(locator, doc="a.pdf"):
    return engine.Hit("chunk", f"data/raw/{doc}", "pdf", locator, "p. 7", 0.9)


class ScoringTest(unittest.TestCase):
    def test_rank_counts_chunks_and_requires_both_file_and_page(self):
        hits = [
            hit("p. 7", "b.pdf"), hit("p. 70 § 7"), hit("rows:7-9"),
            hit("p. 7 § Results c1"), hit("p. 7 table"), hit("page:9:contact:0"),
        ]
        self.assertEqual(page_ranks(CASE, hits), (4, 6))
        self.assertEqual(page_ranks(CASE, []), (None, None))

    def test_range_includes_ends_and_interior_but_not_heading_numbers(self):
        self.assertEqual(page_ranks(CASE, [hit("p. 6-9")]), (1, 1))
        self.assertEqual(page_ranks(CASE, [hit("pp. 7–8 § 9")]), (1, None))
        self.assertEqual(page_ranks(CASE, [hit("p. 9-7")]), (None, None))

    def test_percentile_and_custom_depth(self):
        rows = [Observation(CASE, (7, None), i, ()) for i in range(1, 21)]
        report = metrics(rows, 7)
        self.assertEqual(report["hit@5"], 0)
        self.assertEqual(report["hit@7"], 1)
        self.assertAlmostEqual(report["mrr"], 1 / 7)
        self.assertEqual(report["p95_ms"], 19)

    def test_hit_needs_one_page_recall_counts_distinct_pages_mrr_uses_first(self):
        rows = [
            Observation(CASE, (1, 3), 2, ()),
            Observation(CASE, (None, 3), 4, ()),
            Observation(CASE, (5, None), 1, ()),
            Observation(CASE, (None, None), 12, ()),
        ]
        result = metrics(rows, 5)
        self.assertEqual(result["hit@1"], 1/4)
        self.assertEqual(result["hit@3"], 2/4)
        self.assertEqual(result["hit@5"], 3/4)
        self.assertAlmostEqual(result["mrr"], (1 + 1/3 + 1/5) / 4)
        self.assertEqual(result["recall@5"], 0.5)
        self.assertEqual(result["all_pages@5"], 1/4)
        self.assertEqual(result["median_ms"], 3)
        self.assertEqual(result["p95_ms"], 12)
        narrow = metrics(rows, 2)
        self.assertEqual(narrow["hit@2"], 1/4)
        self.assertEqual(narrow["hit@5"], 3/4)
        self.assertEqual(narrow["recall@2"], 1/8)
        self.assertEqual(narrow["all_pages@2"], 0)
        self.assertEqual(narrow["mrr"], 1/4)


class BatteryTest(unittest.TestCase):
    def test_v1_recreates_seeded_assignment_without_shared_evidence(self):
        path = Path(__file__).resolve().parents[1] / "eval/nasa_v1.jsonl"
        cases = load_cases(path, "all")
        self.assertEqual(len(cases), 80)
        self.assertEqual(len({c.question for c in cases}), len(cases))
        groups = defaultdict(dict)
        by_page = {}
        for case in cases:
            # Keep each side of the short fact sheet intact. Else stratify by type too.
            kind = "by-page" if case.doc == "hst_overview_fact_sheet.pdf" else case.type
            groups[case.doc, kind][case.gold_pages] = case.split
            for page in case.gold_pages:
                self.assertEqual(by_page.setdefault((case.doc, page), case.split), case.split)
        rng = random.Random(42)
        for key in sorted(groups):
            pages = list(groups[key])
            rng.shuffle(pages)
            for i, gold in enumerate(pages):
                expected = "dev" if i < len(pages) // 2 else "heldout"
                self.assertEqual(groups[key][gold], expected)
        self.assertEqual(Counter(c.doc for c in cases if c.split == "dev"),
                         Counter(c.doc for c in cases if c.split == "heldout"))

    def test_rejects_invalid_pages_duplicate_ids_and_empty_splits(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cases.jsonl"
            for invalid in ([], [0], [True], ["1"], [1, 1]):
                path.write_text(json.dumps(dict(vars(CASE), gold_pages=invalid)))
                with self.assertRaisesRegex(ValueError, "cases.jsonl:1"):
                    load_cases(path, "dev")
            path.write_text(json.dumps(vars(CASE)) + "\n")
            with self.assertRaisesRegex(ValueError, "No cases"):
                load_cases(path, "heldout")
            path.write_text(path.read_text() * 2)
            with self.assertRaisesRegex(ValueError, "duplicate id"):
                load_cases(path, "all")

    def test_cli_only_searches_selected_questions_and_caps_extra_pins(self):
        manifest = {"model_name": "fixture", "chunk_count": 6,
                    "files_indexed": [{"path": "data/a.pdf"}]}
        heldout = dict(vars(CASE), id="b", split="heldout", question="Other?")
        fake_hits = [hit("p. 1")] * 5 + [hit("p. 7")]
        original = engine.INDEX_DIR
        with tempfile.TemporaryDirectory() as tmp, chdir(tmp):
            Path("set.jsonl").write_text(json.dumps(vars(CASE)) + "\n" + json.dumps(heldout))
            meta = Path("manifest.json")
            meta.write_text(json.dumps(manifest))
            with (
                patch.object(engine, "read_manifest", return_value=manifest),
                patch.object(engine, "DB_PATH", Path("set.jsonl")),
                patch.object(engine, "stored_chunk_count", return_value=6),
                patch.object(engine, "retrieve", return_value=fake_hits) as search,
                patch("src.rag.__main__.complete_chat", side_effect=AssertionError),
                patch("sys.argv", ["rag", "eval", "--set", "set.jsonl", "--label", "test"]),
                redirect_stdout(StringIO()),
            ):
                main()
            self.assertEqual(engine.INDEX_DIR, original)
            self.assertEqual(search.call_count, 2)  # warmup and the dev question
            search.assert_called_with(CASE.question, k=5)
            report = json.loads(Path("eval/results/test.json").read_text())
            self.assertEqual(report["overall"]["hit@5"], 0)
            self.assertEqual(report["by_doc"][CASE.doc]["n"], 1)
            self.assertEqual(report["by_type"][CASE.type]["mrr"], 0)
            self.assertEqual(report["queries"][0]["gold_page_ranks"], [None, None])


class AbstentionTest(unittest.TestCase):
    missing = Case("absent", "Is the answer here?", None, (), None, "unanswerable", "dev",
                   needs_image=True, overlap="low")

    def test_wrong_rejection_counts_as_a_miss_even_with_a_matching_rank(self):
        rows = [
            Observation(CASE, (1, 2), 1, ()),
            Observation(CASE, (1, 2), 1, (), decision=Decision.ABSTAIN),
            Observation(self.missing, (), 1, (), decision=Decision.ABSTAIN),
            Observation(self.missing, (), 1, ("wrong",)),
            Observation(self.missing, (), 1, ("wrong",)),
        ]
        result = metrics(rows, 5)
        for key in ("hit@1", "hit@3", "hit@5", "mrr", "recall@5", "all_pages@5",
                    "abstention_precision", "false_abstain_rate"):
            self.assertEqual(result[key], 0.5, key)
        self.assertTrue(all(v == 1 for v in result["ranking_only"].values()))
        self.assertEqual(result["abstention_recall"], 1/3)
        self.assertEqual(result["abstention_f1"], 0.4)

    def test_rejected_ranking_stays_available_and_low_confidence_gets_credit(self):
        from src.rag.evaluation import measure

        with (
            patch.object(engine, "retrieve", return_value=[hit("p. 7-9")]),
            patch.object(engine, "decide", side_effect=[Decision.ABSTAIN, Decision.LOW]),
        ):
            rows = measure([CASE, CASE], 5)
        self.assertEqual(rows[0].chunk_ids, ("chunk",))
        self.assertEqual(rows[0].ranks, (1, 1))
        result = metrics(rows, 5)
        self.assertEqual(result["ranking_only"]["hit@1"], 1)
        self.assertEqual(result["hit@1"], 0.5)
        self.assertEqual(result["n_low_confidence"], 1)
        self.assertEqual(result["n_abstained"], 1)

    def test_undefined_denominators_are_null(self):
        unknown = metrics([Observation(self.missing, (), 1, (), Decision.ABSTAIN)], 5)
        self.assertIsNone(unknown["mrr"])
        self.assertIsNone(unknown["all_pages@5"])
        self.assertIsNone(unknown["false_abstain_rate"])
        self.assertEqual(unknown["abstention_f1"], 1)
        known = metrics([Observation(CASE, (1, 2), 1, ())], 5)
        self.assertIsNone(known["abstention_precision"])
        self.assertIsNone(known["abstention_recall"])
        self.assertIsNone(known["abstention_f1"])

    def test_schema_rejects_inconsistent_gold(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "unknown.jsonl"
            for fields in ({"doc": "a.pdf"}, {"gold_pages": [1]}, {"type": "factual"}):
                path.write_text(json.dumps(dict(vars(self.missing), **fields)))
                with self.assertRaises(ValueError):
                    load_cases(path, "dev")

    def test_mixed_cli_scores_retrieval_without_passing_reference_metadata(self):
        manifest = {"model_name": "fixture", "chunk_count": 1,
                    "files_indexed": [{"path": "data/a.pdf"}]}
        with tempfile.TemporaryDirectory() as tmp, chdir(tmp):
            path = Path("mixed.jsonl")
            path.write_text("\n".join(json.dumps(vars(c)) for c in (CASE, self.missing)))
            with (
                patch.object(engine, "DB_PATH", path),
                patch.object(engine, "stored_chunk_count", return_value=1),
                patch.object(engine, "read_manifest", return_value=manifest),
                patch.object(engine, "retrieve", side_effect=[[], [hit("p. 7")], []]) as search,
                patch("sys.argv", ["rag", "eval", "--set", str(path), "--label", "mixed"]),
                redirect_stdout(StringIO()) as out,
            ):
                main()
            search.assert_called_with(self.missing.question, k=5)
            report = json.loads(Path("eval/results/mixed.json").read_text())
            self.assertTrue(report["queries"][1]["abstained"])
            self.assertEqual(report["overall"]["hit@1"], 1)
            self.assertEqual(report["overall"]["abstention_f1"], 1)
            self.assertEqual(report["queries"][1]["decision"], "abstain")
            for label in ("ranking only", "end-to-end", "false_abstain_rate"):
                self.assertIn(label, out.getvalue())
