"""A catalog from another embedding model is refused before search."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import duckdb

from src.rag.engine import (
    EMBED_DIM,
    DB_PATH,
    MANIFEST_PATH,
    embedding_model,
    _QUERY_MEMORY,
    cached_query_vector,
    group_embed_indexes,
    index_catalog,
    retrieve,
)
import src.rag.engine as engine

OLD_MODEL = "org/other-embedding-model"
OLD_DIM = 384


class StaleIndexTest(unittest.TestCase):
    def setUp(self) -> None:
        self._model = patch.dict(os.environ, {"RAG_EMBED_MODEL": "org/your-embedding-model"})
        self._model.start()
        self.addCleanup(self._model.stop)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.db_path = root / "catalog.duckdb"
        self.manifest_path = root / "manifest.json"
        engine.DB_PATH = self.db_path
        engine.MANIFEST_PATH = self.manifest_path
        self.addCleanup(self._restore_paths)

    def _restore_paths(self) -> None:
        engine.DB_PATH = DB_PATH
        engine.MANIFEST_PATH = MANIFEST_PATH

    def _write_index(self, model_name: str, dim: int) -> None:
        con = duckdb.connect(str(self.db_path))
        try:
            con.execute(
                f"""
                CREATE TABLE chunks (
                    chunk_id VARCHAR PRIMARY KEY,
                    source_path VARCHAR NOT NULL,
                    modality VARCHAR NOT NULL,
                    locator VARCHAR NOT NULL,
                    chunk_text VARCHAR NOT NULL,
                    embedding FLOAT[{dim}] NOT NULL
                )
                """
            )
            con.execute(
                "INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?)",
                [
                    "c1",
                    "data/raw/note.txt",
                    "text",
                    "p. 1",
                    "the figure was 17 percent",
                    [0.0] * dim,
                ],
            )
        finally:
            con.close()
        self.manifest_path.write_text(
            json.dumps(
                {
                    "model_name": model_name,
                    "embedding_dim": dim,
                    "chunk_count": 1,
                }
            ),
            encoding="utf-8",
        )

    def test_fast_path_keeps_an_index_from_this_model(self) -> None:
        self._write_index(embedding_model(), EMBED_DIM)
        manifest = index_catalog(rebuild=False)
        self.assertEqual(manifest["model_name"], embedding_model())
        self.assertEqual(manifest["embedding_dim"], EMBED_DIM)

    def test_fast_path_refuses_an_index_from_another_model(self) -> None:
        self._write_index(OLD_MODEL, OLD_DIM)
        with self.assertRaises(RuntimeError) as caught:
            index_catalog(rebuild=False)
        self.assertIn("python -m src.rag index", str(caught.exception))
        self.assertIn(str(OLD_DIM), str(caught.exception))

    def test_retrieve_refuses_before_loading_the_embedder(self) -> None:
        self._write_index(OLD_MODEL, OLD_DIM)
        calls: list[object] = []

        def fake_embed(*args: object, **kwargs: object) -> list[list[float]]:
            calls.append(args)
            return [[0.0] * EMBED_DIM]

        original = engine.embed_texts
        engine.embed_texts = fake_embed
        self.addCleanup(setattr, engine, "embed_texts", original)
        try:
            retrieve("what is the figure")
        except RuntimeError as exc:
            caught = exc
        except Exception as exc:
            self.fail(f"retrieve searched the stale index: {exc}")
        else:
            self.fail("retrieve returned hits for an index from another model")
        self.assertEqual(calls, [], "embedder loaded before the index was refused")
        self.assertIn("python -m src.rag index", str(caught))


class EmbedGroupTest(unittest.TestCase):
    def setUp(self) -> None:
        self._model = patch.dict(os.environ, {"RAG_EMBED_MODEL": "org/your-embedding-model"})
        self._model.start()
        self.addCleanup(self._model.stop)

    def test_a_long_row_does_not_share_a_batch_with_short_rows(self) -> None:
        lengths = [100, 200, 50_000, 180, 90_000]
        groups = group_embed_indexes(lengths)
        flat = [index for group in groups for index in group]
        self.assertEqual(sorted(flat), list(range(len(lengths))))
        for group in groups:
            kinds = {lengths[index] > 12000 for index in group}
            self.assertEqual(len(kinds), 1)

    def test_short_rows_split_when_the_length_jumps(self) -> None:
        groups = group_embed_indexes([100, 100, 900])
        self.assertEqual(groups, [[0, 1], [2]])

    def test_repeat_question_reads_the_cached_vector(self) -> None:
        _QUERY_MEMORY.clear()
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "query_cache.json"
        calls: list[str] = []

        def fake(texts: list[str], *, prompt_name: str) -> list[list[float]]:
            calls.append(texts[0])
            return [[0.25] * EMBED_DIM]

        with patch("src.rag.engine.embed_texts", fake):
            first = cached_query_vector("oak figure", path)
            second = cached_query_vector("oak figure", path)
            self.assertEqual(calls, ["oak figure"])
            self.assertEqual(first, second)
            _QUERY_MEMORY.clear()
            third = cached_query_vector("oak figure", path)
        self.assertEqual(third, first)
        self.assertEqual(calls, ["oak figure"])
