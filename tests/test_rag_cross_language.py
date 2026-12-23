"""Lexical votes from a question in another language than the catalog."""

from __future__ import annotations

import json
import math
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import duckdb

import src.rag.engine as engine
from src.rag.engine import EMBED_DIM, retrieve

# Cosine to the query vector sets the dense order: p. 1, p. 2, p. 3, p. 4.
PAGES = [
    (1, 0.9, "Solar arrays charge batteries that power the observatory in the shadow of Earth."),
    (2, 0.8, "Radio dishes map hydrogen gas across the sky."),
    (3, 0.7, "Visitors walk along la Rambla and El Prado at night."),
    (4, 0.6, "Flight log ZX4471: the engine was replaced after the storm."),
]


def unit(cosine: float) -> list[float]:
    return [cosine, math.sqrt(1 - cosine * cosine)] + [0.0] * (EMBED_DIM - 2)


class CrossLanguageFusionTest(unittest.TestCase):
    def setUp(self) -> None:
        self.enterContext(patch.dict(os.environ, {"RAG_EMBED_MODEL": "org/your-embedding-model"}))
        identity = engine.Embedder("local:test", Path("."))
        self.enterContext(patch.object(engine, "embedding_identity", return_value=identity))
        self.enterContext(patch.object(engine, "cached_query_vector", return_value=unit(1.0)))
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(engine, "DB_PATH", root / "catalog.duckdb"))
        self.enterContext(patch.object(engine, "MANIFEST_PATH", root / "manifest.json"))
        manifest = {
            "model_name": "org/your-embedding-model", "embedding_dim": EMBED_DIM, "chunk_count": len(PAGES),
            "data_dir": "data", "inputs": {}, "schema_version": engine.INDEX_SCHEMA,
            "embedding_revision": identity.revision, "embedding_key": identity.key,
            "chunker_version": engine.CHUNKER_VERSION, "render_version": engine.RENDER_VERSION,
        }
        manifest["snapshot_id"] = engine._snapshot_id(manifest)
        with duckdb.connect(str(engine.DB_PATH)) as con:
            con.execute(f"""CREATE TABLE chunks (chunk_id VARCHAR PRIMARY KEY, source_path VARCHAR,
                            modality VARCHAR, locator VARCHAR, chunk_text VARCHAR, embedding FLOAT[{EMBED_DIM}])""")
            for page, cosine, text in PAGES:
                con.execute("INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?)",
                            [f"c{page}", "data/a.pdf", "pdf", f"p. {page}", text, unit(cosine)])
            con.execute("CREATE TABLE catalog_metadata AS SELECT ? AS payload", [json.dumps(manifest)])

    def top(self, question: str) -> str:
        return retrieve(question, k=3)[0].locator

    def test_stray_terms_of_another_language_do_not_outvote_the_semantic_match(self) -> None:
        # Only "el" and "la" exist in the English catalog, both on p. 3.
        self.assertEqual(self.top("¿Cómo sigue funcionando el telescopio cuando la Tierra tapa la luz?"), "p. 1")

    def test_an_exact_identifier_keeps_its_full_lexical_vote(self) -> None:
        self.assertEqual(self.top("¿Qué dice el registro ZX4471 sobre la tormenta?"), "p. 4")

    def test_a_question_in_the_catalog_language_keeps_its_lexical_vote(self) -> None:
        self.assertEqual(self.top("radio dishes map hydrogen gas"), "p. 2")


if __name__ == "__main__":
    unittest.main()
