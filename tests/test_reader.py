"""Stdin session over filtered findings. No index and no model."""

from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

from src.rag.reader import run_session

ROOT = Path(__file__).resolve().parents[1]


def _forbid(*_args, **_kwargs):
    raise AssertionError("query or render was called")


class _Limited:
    """Iterator that fails if the session pulls more lines than `limit`."""

    def __init__(self, lines: list[str], limit: int) -> None:
        self.lines = lines
        self.limit = limit
        self.pulls = 0

    def __iter__(self):
        return self

    def __next__(self) -> str:
        if self.pulls >= self.limit:
            raise AssertionError(f"pulled line {self.pulls + 1}")
        line = self.lines[self.pulls]
        self.pulls += 1
        return line


class ReaderTest(unittest.TestCase):
    def test_quit_returns_0_without_reading_the_next_line(self) -> None:
        source = _Limited(["/quit", "outcome=open"], limit=1)
        status = run_session(source, lambda _text: None, rows=[], query=_forbid, render=_forbid)
        self.assertEqual(status, 0)
        self.assertEqual(source.pulls, 1)

    def test_blank_line_does_not_call_query(self) -> None:
        calls = []

        def query(rows, **kwargs):
            calls.append(kwargs)
            return [{"record_id": "kept"}], []

        chunks = []
        status = run_session(
            iter(["", "outcome=open", "/quit"]),
            chunks.append,
            rows=[{"record_id": "kept"}],
            query=query,
            render=lambda accepted, rejected, **kwargs: "note\n",
        )
        self.assertEqual(status, 0)
        self.assertEqual(calls, [{"outcome": "open", "group": None, "statistic": None, "timepoint": None}])
        self.assertEqual(chunks[0], "›\n")
        self.assertEqual(chunks[1], "›\n")

    def test_errors_print_the_brief_line_and_the_next_input_runs(self) -> None:
        calls = []

        def query(rows, **kwargs):
            calls.append(kwargs)
            return [
                {
                    "record_id": "only",
                    "reported_value": "9%",
                    "page_or_table": "p. 9",
                    "notes": "kept",
                    "exact_quote": "saw 9%",
                }
            ], []

        chunks = []
        status = run_session(
            iter(
                [
                    "/nope",
                    "/quit now",
                    "/help please",
                    "not_a_field",
                    "weird=1",
                    "/show 2",
                    "/show",
                    "/show n",
                    "/show 1 extra",
                    "outcome=open",
                    "/show 3",
                    "/show 1",
                    "/quit",
                ]
            ),
            chunks.append,
            rows=[],
            query=query,
            render=lambda accepted, rejected, **kwargs: "note\n",
        )
        self.assertEqual(status, 0)
        self.assertEqual(
            calls,
            [{"outcome": "open", "group": None, "statistic": None, "timepoint": None}],
        )
        self.assertEqual(
            [chunk for chunk in chunks if chunk != "›\n"],
            [
                "Unknown command. /help lists them.\n",
                "Unknown command. /help lists them.\n",
                "Unknown command. /help lists them.\n",
                "Unknown field: not_a_field\n",
                "Unknown field: weird\n",
                "Ask a question first.\n",
                "Usage: /show N\n",
                "Usage: /show N\n",
                "Usage: /show N\n",
                "note\n",
                "There is no finding 3. The last answer has 1.\n",
                "\n".join(
                    [
                        "record_id: only",
                        "reported_value: 9%",
                        "page_or_table: p. 9",
                        "notes: kept",
                        "exact_quote:",
                        "saw 9%",
                    ]
                )
                + "\n",
            ],
        )

    def test_help_prints_the_command_lines(self) -> None:
        chunks = []
        status = run_session(iter(["/help", "/quit"]), chunks.append, rows=[], query=_forbid, render=_forbid)
        self.assertEqual(status, 0)
        self.assertEqual(
            chunks,
            [
                "›\n",
                "/show N    print quote and notes for finding N from the last query\n"
                "/help      show this help\n"
                "/quit      leave\n",
                "›\n",
            ],
        )

    def test_second_query_replaces_the_show_list(self) -> None:
        rows = [
            _row("first", "1%", "one"),
            _row("second", "2%", "two"),
        ]

        def query(findings, *, outcome=None, group=None, statistic=None, timepoint=None):
            return [row for row in findings if row["outcome"] == outcome], []

        chunks = []
        status = run_session(
            iter(["outcome=a", "/show 1", "outcome=b extra", "outcome=b", "/show 1", "/quit"]),
            chunks.append,
            rows=rows,
            query=query,
            render=lambda accepted, rejected, **kwargs: "note\n",
        )
        shows = [chunk for chunk in chunks if chunk.startswith("record_id:")]
        self.assertEqual(status, 0)
        self.assertEqual(shows[0].splitlines()[0], "record_id: first")
        self.assertEqual(shows[1].splitlines()[0], "record_id: second")
        self.assertNotIn("first", shows[1])
        self.assertIn("Unknown field: extra\n", chunks)

    def test_empty_accept_is_a_query(self) -> None:
        chunks = []
        status = run_session(
            iter(["outcome=missing", "/show 1", "/quit"]),
            chunks.append,
            rows=[],
            query=lambda rows, **kwargs: ([], []),
            render=lambda accepted, rejected, **kwargs: "note\n",
        )
        self.assertEqual(status, 0)
        self.assertIn("There is no finding 1. The last answer has 0.\n", chunks)
        self.assertNotIn("Ask a question first.\n", chunks)

    def test_omitted_fields_are_passed_as_none(self) -> None:
        seen = {}

        def query(rows, *, outcome=None, group=None, statistic=None, timepoint=None):
            seen["rows"] = rows
            seen["flags"] = {
                "outcome": outcome,
                "group": group,
                "statistic": statistic,
                "timepoint": timepoint,
            }
            return [{"record_id": "only"}], []

        def render(accepted, rejected, *, outcome=None, group=None, statistic=None, timepoint=None):
            seen["render"] = {
                "outcome": outcome,
                "group": group,
                "statistic": statistic,
                "timepoint": timepoint,
                "accepted": len(accepted),
                "rejected": len(rejected),
            }
            return "note\n"

        rows = [{"record_id": "only"}]
        run_session(iter(["group=oak", "/quit"]), lambda _text: None, rows=rows, query=query, render=render)
        self.assertIs(seen["rows"], rows)
        self.assertEqual(seen["flags"], {"outcome": None, "group": "oak", "statistic": None, "timepoint": None})
        self.assertEqual(seen["render"]["group"], "oak")
        self.assertIsNone(seen["render"]["outcome"])
        self.assertEqual(seen["render"]["accepted"], 1)
        self.assertEqual(seen["render"]["rejected"], 0)

    def test_exhausted_iterator_returns_0(self) -> None:
        chunks = []
        status = run_session(iter(()), chunks.append, rows=[], query=_forbid, render=_forbid)
        self.assertEqual(status, 0)
        self.assertEqual(chunks, ["›\n"])

    def test_keyboard_interrupt_propagates(self) -> None:
        def query(*_args, **_kwargs):
            raise KeyboardInterrupt

        with self.assertRaises(KeyboardInterrupt):
            run_session(iter(["outcome=x"]), lambda _text: None, rows=[], query=query, render=_forbid)

    def test_show_uses_the_last_accepted_rows(self) -> None:
        from src.rag.investigate import load_findings, query_findings, render_note

        chunks = []
        status = run_session(
            iter(
                [
                    "outcome=open group=oak statistic=percent timepoint=6-month",
                    "/show 1",
                    "/show 2",
                    "outcome=open group=pine statistic=percent timepoint=6-month",
                    "/show 1",
                    "/quit",
                ]
            ),
            chunks.append,
            rows=load_findings(ROOT / "tests" / "fixtures" / "findings.csv"),
            query=query_findings,
            render=render_note,
        )
        self.assertEqual(status, 0)
        shows = [chunk for chunk in chunks if chunk.startswith("record_id:")]
        self.assertEqual(len(shows), 3)
        self.assertIn("north_2001_f01", shows[0])
        self.assertIn("reported_value: 17%", shows[0])
        self.assertIn("17%", shows[0].split("exact_quote:\n", 1)[1])
        self.assertIn("page_or_table: p. 1", shows[0])
        self.assertIn("north_2001_f02", shows[1])
        self.assertIn("reported_value: 18%", shows[1])
        self.assertIn("18%", shows[1])
        self.assertIn("north_2001_f03", shows[2])
        self.assertNotIn("north_2001_f01", shows[2])
        self.assertNotIn("f01", shows[2])
        notes = [chunk for chunk in chunks if chunk.startswith("# ")]
        self.assertTrue(notes[0].startswith("# open / oak / percent / 6-month\n"))
        self.assertTrue(notes[1].startswith("# open / pine / percent / 6-month\n"))

    def test_import_does_not_load_embedding_modules(self) -> None:
        code = (
            "import sys\n"
            "import src.rag.reader\n"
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


def _row(record_id: str, reported_value: str, quote: str) -> dict:
    return {
        "record_id": record_id,
        "reported_value": reported_value,
        "page_or_table": "p. 1",
        "notes": "",
        "exact_quote": quote,
        "outcome": "a" if record_id == "first" else "b",
    }


if __name__ == "__main__":
    unittest.main()
