"""Behavior tests for the Phase 1 JSON-lines stdio desktop backend."""

from __future__ import annotations

import base64
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pymupdf

import src.rag.desktop_backend as backend
import src.rag.engine as engine

ROOT = Path(__file__).resolve().parents[1]


def _fake_embed_texts(texts: list[str], *, prompt_name: str, identity=None) -> list[list[float]]:
    out = []
    for text in texts:
        vec = [0.0] * engine.EMBED_DIM
        vec[0] = 1.0 if "17" in text or "figure" in text.lower() else 0.5
        vec[1] = 0.25
        norm = sum(v * v for v in vec) ** 0.5
        out.append([v / norm for v in vec])
    return out


class DesktopBackendProtocolTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self._orig_paths = (
            engine.ROOT,
            engine.DATA_DIR,
            engine.INDEX_DIR,
            engine.DB_PATH,
            engine.MANIFEST_PATH,
        )
        self.addCleanup(self._restore_engine_paths)
        self.model_dir = self.root / "fake-model"
        self.model_dir.mkdir()
        (self.model_dir / "config.json").write_text("{}", encoding="utf-8")

    def _restore_engine_paths(self) -> None:
        engine._close_snapshot()
        (
            engine.ROOT,
            engine.DATA_DIR,
            engine.INDEX_DIR,
            engine.DB_PATH,
            engine.MANIFEST_PATH,
        ) = self._orig_paths

    def _run_frames(self, lines: list[str]) -> list[dict]:
        stdin = io.StringIO("\n".join(lines) + "\n")
        stdout = io.StringIO()
        stderr = io.StringIO()
        env = {
            "LOCAL_CATALOGUE_DATA_DIR": str(self.root / "appdata"),
            "LOCAL_CATALOGUE_EXAMPLE_DIR": str(ROOT / "data-example"),
            "RAG_EMBED_MODEL": str(self.model_dir),
        }
        with (
            patch.dict(os.environ, env),
            patch.object(engine, "embed_texts", side_effect=_fake_embed_texts),
            patch.object(sys, "stderr", stderr),
            patch.object(sys, "stdout", stderr),
        ):
            code = backend.serve(stdin, stdout)
        self.assertEqual(code, 0)
        return [json.loads(line) for line in stdout.getvalue().splitlines() if line.strip()]

    def test_rejects_malformed_and_invalid_protocol_frames(self) -> None:
        frames = self._run_frames(
            [
                "{not-json",
                json.dumps({"v": 2, "id": "r1", "method": "ping", "params": {}}),
                json.dumps({"v": 1, "id": "r2", "method": "does_not_exist", "params": {}}),
                json.dumps({"v": 1, "id": "r3", "method": "ask", "params": {"question": ""}}),
                json.dumps({"v": 1, "id": "r4", "method": "shutdown", "params": {}}),
            ]
        )
        errors = [f for f in frames if f["type"] == "error"]
        self.assertEqual(
            [e["error"]["code"] for e in errors],
            ["invalid_json", "unsupported_version", "unknown_method", "invalid_params"],
        )

    def test_index_example_ask_and_view_text_source(self) -> None:
        frames = self._run_frames(
            [
                json.dumps({"v": 1, "id": "r1", "method": "ping", "params": {}}),
                json.dumps({"v": 1, "id": "r2", "method": "index_example", "params": {}}),
                json.dumps(
                    {
                        "v": 1,
                        "id": "r3",
                        "method": "ask",
                        "params": {"question": "What figure is in the sample note?", "k": 3},
                    }
                ),
                json.dumps(
                    {
                        "v": 1,
                        "id": "r4",
                        "method": "view_source",
                        "params": {"source_id": "src-unknown"},
                    }
                ),
                json.dumps({"v": 1, "id": "r5", "method": "shutdown", "params": {}}),
            ]
        )
        by_id = {f["id"]: f for f in frames if f["type"] in ("result", "error")}
        self.assertEqual(by_id["r1"]["result"]["protocol_version"], 1)
        self.assertGreaterEqual(by_id["r2"]["result"]["chunk_count"], 2)
        ask_res = by_id["r3"]["result"]
        self.assertTrue(ask_res["citations"])
        self.assertIn("17", ask_res["answer"])
        self.assertEqual(by_id["r4"]["type"], "error")
        self.assertEqual(by_id["r4"]["error"]["code"], "unknown_source")

    def test_renders_pdf_page_with_pymupdf_and_highlight(self) -> None:
        pdf_corpus = self.root / "pdf-corpus"
        pdf_corpus.mkdir()
        doc = pymupdf.open()
        page = doc.new_page()
        page.insert_text(
            (72, 72),
            "The orbital telescope mirror is 2.4 meters wide and carries a 17 percent reserve.",
        )
        doc.save(pdf_corpus / "sample.pdf")
        doc.close()

        stdin = io.StringIO(
            "\n".join(
                [
                    json.dumps({"v": 1, "id": "r1", "method": "index_example", "params": {}}),
                    json.dumps(
                        {
                            "v": 1,
                            "id": "r2",
                            "method": "view_source",
                            "params": {
                                "source_id": "src-1",
                                "locator": "p. 1",
                                "page": 1,
                                "zoom": 1.0,
                                "highlight": "17 percent reserve",
                            },
                        }
                    ),
                    json.dumps({"v": 1, "id": "r3", "method": "shutdown", "params": {}}),
                ]
            )
            + "\n"
        )
        stdout = io.StringIO()
        stderr = io.StringIO()
        env = {
            "LOCAL_CATALOGUE_DATA_DIR": str(self.root / "appdata-pdf"),
            "LOCAL_CATALOGUE_EXAMPLE_DIR": str(pdf_corpus),
            "RAG_EMBED_MODEL": str(self.model_dir),
        }
        with (
            patch.dict(os.environ, env),
            patch.object(engine, "embed_texts", side_effect=_fake_embed_texts),
            patch.object(sys, "stderr", stderr),
            patch.object(sys, "stdout", stderr),
        ):
            backend.serve(stdin, stdout)
        results = {
            f["id"]: f["result"]
            for f in (json.loads(line) for line in stdout.getvalue().splitlines() if line.strip())
            if f["type"] == "result"
        }
        pdf_view = results["r2"]
        self.assertEqual(pdf_view["kind"], "pdf")
        self.assertEqual(pdf_view["page"], 1)
        self.assertEqual(pdf_view["page_count"], 1)
        self.assertTrue(pdf_view["highlighted"])
        raw_rgba = base64.b64decode(pdf_view["rgba_b64"])
        self.assertEqual(len(raw_rgba), pdf_view["width"] * pdf_view["height"] * 4)

    def test_subprocess_stdout_contains_only_valid_json_lines(self) -> None:
        env = os.environ.copy()
        env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
        env["LOCAL_CATALOGUE_DATA_DIR"] = str(self.root / "subproc-data")
        proc = subprocess.run(
            [sys.executable, "-u", "-m", "src.rag.desktop_backend"],
            input=json.dumps({"v": 1, "id": "p1", "method": "ping", "params": {}})
            + "\n"
            + json.dumps({"v": 1, "id": "p2", "method": "shutdown", "params": {}})
            + "\n",
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        lines = [line for line in proc.stdout.splitlines() if line.strip()]
        self.assertEqual(len(lines), 2, proc.stdout)
        parsed = [json.loads(line) for line in lines]
        self.assertEqual(parsed[0]["id"], "p1")
        self.assertEqual(parsed[0]["type"], "result")
        self.assertEqual(parsed[1]["id"], "p2")


if __name__ == "__main__":
    unittest.main()
