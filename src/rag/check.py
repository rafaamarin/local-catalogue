"""Retrieval check against the committed data-example note.

Keep private questions out of this file. The index is written in a temporary
directory and does not replace rag_index/.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from src.rag import engine
from src.rag.engine import answer_question, embedding_model, index_catalog

ROOT = Path(__file__).resolve().parents[2]
DATA_EXAMPLE = ROOT / "data-example"
FIGURE = "17 percent"
QUESTION = "What figure is in the sample note?"


def run_check() -> None:
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        tmp_path = Path(tmp)
        previous = (engine.DB_PATH, engine.MANIFEST_PATH, engine.INDEX_DIR,
                    engine._QUERY_MEMORY, engine._snapshot)
        engine.DB_PATH = tmp_path / "catalog.duckdb"
        engine.MANIFEST_PATH = tmp_path / "manifest.json"
        engine.INDEX_DIR = tmp_path
        engine._QUERY_MEMORY = {}
        engine._snapshot = None
        try:
            manifest = index_catalog(rebuild=True, data_dir=DATA_EXAMPLE)
            assert int(manifest["chunk_count"]) > 0
            assert manifest["model_name"] == embedding_model()
            answer = answer_question(QUESTION, k=4)
        finally:
            engine._close_snapshot()
            (engine.DB_PATH, engine.MANIFEST_PATH, engine.INDEX_DIR,
             engine._QUERY_MEMORY, engine._snapshot) = previous
    assert answer.hits, "retrieval returned no hits"
    assert any(FIGURE in hit.chunk_text for hit in answer.hits), [
        hit.chunk_text for hit in answer.hits
    ]
    assert FIGURE in answer.text
    print(f"PASS chunk_count={manifest['chunk_count']} model={embedding_model()}")
    print(f"OK example {FIGURE}")
