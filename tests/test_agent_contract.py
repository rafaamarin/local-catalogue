"""Executable catalog contract. These checks replace restated working-agreement prose."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from src.rag.investigate import FINDINGS_CSV_COLUMNS
from src.rag.options import Options, add_options, options
from src.rag.session import SESSION_DB

ROOT = Path(__file__).resolve().parents[1]

PUBLISHED_EVAL = {
    "eval/nasa_v1.jsonl": "0c0b49ad7463c5d640016f74f415ee5d3b276744349c3163ab41b487e591339c",
    "eval/nasa_hard_v1.jsonl": "9ced74281a7ef4f5c126bf0bb76f77d2576a735df52e4dd23d785111ffd6f7e6",
    "eval/nasa_followups_v1.jsonl": "ca011840231317117d6fbb4e337b9737b0725502103ab6a2e23df6de3e7e6432",
}

_BUDGET_FIELDS = {
    "`--k` or `-k`": "k",
    "`--history-chars`": "history_chars",
    "`--evidence-chars`": "evidence_chars",
    "`--context-tokens`": "context_tokens",
    "`--max-tokens`": "max_tokens",
    "`--images`": "images",
}

_GITIGNORE = ("rag_index/", "data/", "docs/", "notes/", "notebooks/", "eval/results/")


def _run_help(*args: str) -> str:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    env.pop("RAG_PROFILE", None)
    completed = subprocess.run(
        [sys.executable, "-B", "-m", "src.rag", *args],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    self_name = " ".join(args) or "catalog"
    if completed.returncode != 0:
        raise AssertionError(f"{self_name} help failed\n{completed.stderr}")
    return completed.stdout + completed.stderr


def _budget_table(text: str) -> dict[str, tuple[int, int]]:
    rows: dict[str, tuple[int, int]] = {}
    reading = False
    for line in text.splitlines():
        if line.startswith("| Flag |"):
            reading = True
            continue
        if not reading:
            continue
        if line.startswith("| ---"):
            continue
        if not line.startswith("| `"):
            break
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        rows[cells[0]] = (int(cells[2]), int(cells[3]))
    return rows


class AgentContractTest(unittest.TestCase):
    def test_reader_and_investigate_do_not_load_the_embedding_stack(self) -> None:
        script = (
            "import sys\n"
            "import src.rag.investigate\n"
            "import src.rag.reader\n"
            "banned = {'sentence_transformers', 'torch'} & sys.modules.keys()\n"
            "raise SystemExit(0 if not banned else ','.join(sorted(banned)))\n"
        )
        env = os.environ.copy()
        env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
        completed = subprocess.run(
            [sys.executable, "-B", "-c", script],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)

    def test_gitignore_keeps_local_state_out_of_git(self) -> None:
        lines = {
            line.strip()
            for line in (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
        }
        for entry in _GITIGNORE:
            self.assertIn(entry, lines)

    def test_readme_budgets_match_resolved_options(self) -> None:
        table = _budget_table((ROOT / "README.md").read_text(encoding="utf-8"))
        self.assertEqual(set(table), set(_BUDGET_FIELDS))
        parser = argparse.ArgumentParser()
        add_options(parser)
        with patch.dict(os.environ, {}, clear=True):
            generic = options(parser.parse_args([]))
            cpu = options(parser.parse_args(["--profile", "cpu"]))
        self.assertEqual(generic, Options())
        for flag, field in _BUDGET_FIELDS.items():
            self.assertEqual(table[flag][0], getattr(generic, field), flag)
            self.assertEqual(table[flag][1], getattr(cpu, field), flag)

    def test_sessions_persist_under_one_relative_path(self) -> None:
        self.assertEqual(SESSION_DB.as_posix(), "rag_index/sessions.sqlite3")
        source = (ROOT / "src/rag/__main__.py").read_text(encoding="utf-8")
        self.assertIn("session_db(", source)
        self.assertNotIn("sessions.sqlite3", source)
        smoke = (ROOT / "scripts/smoke.py").read_text(encoding="utf-8")
        self.assertIn("SESSION_DB", smoke)
        self.assertNotIn("sessions.sqlite3", smoke)

    def test_published_eval_sets_stay_byte_for_byte(self) -> None:
        for relative, digest in PUBLISHED_EVAL.items():
            data = (ROOT / relative).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), digest, relative)

    def test_unpublished_eval_files_have_no_heldout_rows(self) -> None:
        for path in sorted((ROOT / "eval").glob("*.jsonl")):
            relative = path.relative_to(ROOT).as_posix()
            if relative in PUBLISHED_EVAL:
                continue
            for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                splits = [row.get("split")]
                turns = row.get("turns")
                if isinstance(turns, list):
                    splits.extend(turn.get("split") for turn in turns if isinstance(turn, dict))
                self.assertNotIn("heldout", splits, f"{relative}:{number}")

    def test_findings_csv_header_is_the_typed_columns(self) -> None:
        header = (ROOT / "tests/fixtures/findings.csv").read_text(encoding="utf-8").splitlines()
        header = [line for line in header if line.strip() and not line.lstrip().startswith("#")][0]
        self.assertEqual(tuple(next(csv.reader([header]))), FINDINGS_CSV_COLUMNS)

    def test_mac_writer_profile_pins_package_and_model(self) -> None:
        text = (ROOT / "scripts/mac_writer.env").read_text(encoding="utf-8")
        self.assertIn("mlx-vlm==0.8.4", text)
        self.assertIn("mlx-community/gemma-4-12B-it-4bit", text)

    def test_catalog_surface_keeps_chat_and_defaults_eval_to_dev(self) -> None:
        catalog = _run_help("-h")
        self.assertIn("chat", catalog)
        self.assertIn("start", catalog)
        script = (
            "import argparse, sys\n"
            "import src.rag.__main__ as cli\n"
            "orig = argparse.ArgumentParser.parse_args\n"
            "def capture(self, args=None, namespace=None):\n"
            "    ns = orig(self, args, namespace)\n"
            "    print(ns.cmd, getattr(ns, 'split', ''))\n"
            "    raise SystemExit(0)\n"
            "argparse.ArgumentParser.parse_args = capture\n"
            "sys.argv = ['src.rag', 'eval']\n"
            "cli.main()\n"
        )
        env = os.environ.copy()
        env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
        completed = subprocess.run(
            [sys.executable, "-B", "-c", script],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(completed.stdout.strip(), "eval dev")

    def test_neighborhood_tests_build_hits_without_opening_the_index(self) -> None:
        source = (ROOT / "tests/test_rag_agent.py").read_text(encoding="utf-8")
        self.assertIn("Hit(", source)
        self.assertNotIn("catalog.duckdb", source)
        self.assertNotIn("index_catalog", source)
        self.assertNotIn("duckdb.connect", source)

    def test_chat_help_keeps_the_catalog_commands(self) -> None:
        from src.rag.chat import HELP, run_chat

        for command in ("/ask ", "/open ", "/quit", "/help"):
            self.assertIn(command, HELP)
        self.assertTrue(callable(run_chat))
