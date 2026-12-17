"""The notebook must not load a model while the catalog writer is listening."""

from __future__ import annotations

import ast
import os
import socket
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.notebook.guard import WriterAlreadyRunning, refuse_if_writer_up, writer_endpoint
from src.notebook.runtime import _generate_locked
from src.rag.options import DEFAULT_WRITER_URL, writer_url

ROOT = Path(__file__).resolve().parents[1]


def _listen() -> socket.socket:
    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    return server


class WriterGuardTest(unittest.TestCase):
    def test_closed_port_is_not_a_running_writer(self) -> None:
        refuse_if_writer_up("http://127.0.0.1:1/v1/chat/completions", timeout=0.2)

    def test_open_port_refuses_before_a_model_load(self) -> None:
        server = _listen()
        port = server.getsockname()[1]
        url = f"http://127.0.0.1:{port}/v1/chat/completions"
        self.addCleanup(server.close)
        with self.assertRaises(WriterAlreadyRunning) as caught:
            refuse_if_writer_up(url, timeout=0.5)
        self.assertIn(f"127.0.0.1:{port}", str(caught.exception))
        with patch.dict(os.environ, {"RAG_LLM_URL": url}):
            self.assertEqual(writer_endpoint(), ("127.0.0.1", port))
            with self.assertRaises(WriterAlreadyRunning):
                next(_generate_locked([{"role": "user", "content": "hi"}]))

    def test_cli_exits_before_creating_a_database(self) -> None:
        from src.notebook.__main__ import main

        server = _listen()
        port = server.getsockname()[1]
        self.addCleanup(server.close)
        url = f"http://127.0.0.1:{port}/v1/chat/completions"
        with tempfile.TemporaryDirectory() as tmp:
            db = str(Path(tmp) / "notebook.db")
            with patch.dict(os.environ, {"RAG_LLM_URL": url}):
                with patch("sys.argv", ["src.notebook", db]):
                    with self.assertRaises(SystemExit) as caught:
                        main()
            self.assertFalse(Path(db).exists())
        self.assertIn("Stop it before loading the notebook model.", str(caught.exception))

    def test_default_endpoint_matches_the_catalog_writer(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(writer_url(), DEFAULT_WRITER_URL)
            self.assertEqual(writer_endpoint(), ("127.0.0.1", 8080))

    def test_load_sites_call_the_guard(self) -> None:
        runtime = ast.parse((ROOT / "src/notebook/runtime.py").read_text(encoding="utf-8"))
        guarded = {
            node.name
            for node in ast.walk(runtime)
            if isinstance(node, ast.FunctionDef)
            and any(
                isinstance(child, ast.Call)
                and isinstance(child.func, ast.Name)
                and child.func.id == "refuse_if_writer_up"
                for child in ast.walk(node)
            )
        }
        self.assertTrue({"_embed_locked", "_generate_locked"} <= guarded)
        notebook_main = (ROOT / "src/notebook/__main__.py").read_text(encoding="utf-8")
        self.assertIn("refuse_if_writer_up()", notebook_main)
