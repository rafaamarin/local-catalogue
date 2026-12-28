"""Verify the terminal CLI retains identical defaults and behavior alongside desktop support."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import src.rag.engine as engine
from src.rag.paths import CatalogPaths, default_cli_paths, use_catalog_paths

ROOT = Path(__file__).resolve().parents[1]


def _fake_embed(texts: list[str], *, prompt_name: str, identity=None) -> list[list[float]]:
    vec = [1.0] + [0.0] * (engine.EMBED_DIM - 1)
    return [vec for _ in texts]


class CliCompatibilityTest(unittest.TestCase):
    def test_cli_default_paths_remain_at_repo_root(self) -> None:
        paths = default_cli_paths()
        self.assertEqual(paths.root, ROOT)
        self.assertEqual(paths.data_dir, ROOT / "data")
        self.assertEqual(paths.index_dir, ROOT / "rag_index")
        self.assertEqual(paths.db_path, ROOT / "rag_index" / "catalog.duckdb")
        self.assertEqual(paths.manifest_path, ROOT / "rag_index" / "manifest.json")
        self.assertEqual(paths.sessions_path, ROOT / "rag_index" / "sessions.sqlite3")
        self.assertEqual(engine.ROOT, ROOT)
        self.assertEqual(engine.DATA_DIR, ROOT / "data")
        self.assertEqual(engine.INDEX_DIR, ROOT / "rag_index")
        self.assertEqual(engine.DB_PATH, ROOT / "rag_index" / "catalog.duckdb")

    def test_use_catalog_paths_restores_cli_globals_after_exit_and_on_error(self) -> None:
        before = (engine.ROOT, engine.DATA_DIR, engine.INDEX_DIR, engine.DB_PATH, engine.MANIFEST_PATH)
        with tempfile.TemporaryDirectory() as tmp:
            custom = CatalogPaths.for_root(Path(tmp))
            with use_catalog_paths(custom):
                self.assertEqual(engine.ROOT, custom.root)
                self.assertEqual(engine.DB_PATH, custom.db_path)
            self.assertEqual(
                (engine.ROOT, engine.DATA_DIR, engine.INDEX_DIR, engine.DB_PATH, engine.MANIFEST_PATH),
                before,
            )
            with self.assertRaises(RuntimeError):
                with use_catalog_paths(custom):
                    self.assertEqual(engine.ROOT, custom.root)
                    raise RuntimeError("boom")
            self.assertEqual(
                (engine.ROOT, engine.DATA_DIR, engine.INDEX_DIR, engine.DB_PATH, engine.MANIFEST_PATH),
                before,
            )

    def test_cli_index_and_ask_work_unchanged_in_isolated_root(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = root / "data"
            corpus.mkdir()
            (corpus / "sample.txt").write_text(
                "Sample note\nThe example figure is 17 percent.\n", encoding="utf-8"
            )
            model_dir = root / "model"
            model_dir.mkdir()
            (model_dir / "config.json").write_text("{}", encoding="utf-8")

            paths = CatalogPaths.for_root(root)
            with (
                patch.dict(os.environ, {"RAG_EMBED_MODEL": str(model_dir)}),
                patch.object(engine, "embed_texts", side_effect=_fake_embed),
                use_catalog_paths(paths),
            ):
                manifest = engine.index_catalog(rebuild=True, data_dir=corpus)
                self.assertEqual(manifest["chunk_count"], 1)
                self.assertTrue(paths.db_path.is_file())
                ans = engine.answer_question("What figure is in sample.txt?", k=3)
                self.assertTrue(ans.sufficient)
                self.assertIn("17 percent", ans.text)

    def test_cli_serve_refusal_and_chat_guide_unchanged(self) -> None:
        env = os.environ.copy()
        env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
        serve = subprocess.run(
            [sys.executable, "-B", "-m", "src.rag", "serve"],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(serve.returncode, 0)
        self.assertIn("does not start a server", serve.stdout + serve.stderr)

        guide = subprocess.run(
            [sys.executable, "-B", "-m", "src.rag", "chat", "--guide"],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(guide.returncode, 0, guide.stderr)
        self.assertIn("/open N", guide.stdout)


if __name__ == "__main__":
    unittest.main()
