"""Notebook schema, split, fusion, prompt, and the in-process Metal path."""

from __future__ import annotations

import ast
import builtins
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import pymupdf

from src.notebook.extract import extract_html, extract_pdf
from src.notebook.ingest import ingest_documents
from src.notebook.models import embedding_width
from src.notebook.prompt import render_prompt
from src.notebook.retrieve import (
    Retrieved,
    block_text,
    estimate_tokens,
    hybrid_search,
    pack_context,
    reciprocal_rank_fusion,
    search_vec,
)
from src.notebook.schema import add_chunk, add_source, connect, create_schema, delete_source
from src.notebook.split import PageText, chunk_pages, overlap_size, recursive_split

ROOT = Path(__file__).resolve().parents[1]
SCAN_ROOTS = (
    ROOT / "src" / "notebook",
    ROOT / "src" / "rag" / "__main__.py",
    ROOT / "src" / "rag" / "draft.py",
)
# The notebook stays in-process. The catalog client is the HTTP writer.
NOTEBOOK_BANNED = (
    "ollama",
    "llama_cpp",
    "llama.cpp",
    "mlx_vlm",
    "chat/completions",
    "httpx",
)
RAG_BANNED = (
    "ollama",
    "llama_cpp",
    "llama.cpp",
    "mlx_vlm",
)


def _unit(first: float) -> list[float]:
    values = [0.0] * embedding_width()
    values[0] = first
    return values


def _shared_prefix(left: str, right: str) -> int:
    limit = min(len(left), len(right))
    for size in range(limit, 0, -1):
        if left[-size:] == right[:size]:
            return size
    return 0


def _paragraph(count: int = 80) -> str:
    """Unique tokens so a repeated sentence cannot inflate the overlap measure."""
    return " ".join(f"w{index:04d}" for index in range(count))


def _write_pdf(path: Path, paragraph: str) -> None:
    document = pymupdf.open()
    page = document.new_page(width=595, height=1600)
    page.insert_text((72, 72), "Methods", fontsize=18)
    page.insert_textbox(pymupdf.Rect(72, 96, 540, 1500), paragraph, fontsize=11)
    document.save(path)
    document.close()


class SchemaTest(unittest.TestCase):
    def test_tables_fts_sync_cascade_and_vec_width(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "notebook.db"
            conn = connect(path)
            create_schema(conn)
            names = {
                row[0]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type IN ('table', 'virtual')"
                )
            }
            self.assertTrue({"sources", "chunks", "chunks_fts", "chunks_vec"} <= names)
            source_cols = {row[1] for row in conn.execute("PRAGMA table_info(sources)")}
            chunk_cols = {row[1] for row in conn.execute("PRAGMA table_info(chunks)")}
            self.assertTrue({"id", "title", "file_path", "is_active"} <= source_cols)
            self.assertTrue({"id", "source_id", "page_num", "content"} <= chunk_cols)
            vec_sql = conn.execute(
                "SELECT sql FROM sqlite_master WHERE name = 'chunks_vec'"
            ).fetchone()[0]
            self.assertIn(f"FLOAT[{embedding_width()}]", vec_sql.replace(" ", ""))
            self.assertIn("vec0", vec_sql)
            fts_sql = conn.execute(
                "SELECT sql FROM sqlite_master WHERE name = 'chunks_fts'"
            ).fetchone()[0]
            self.assertIn("fts5", fts_sql)
            source_id = add_source(conn, "Note", "note.pdf", active=True)
            chunk_id = add_chunk(
                conn,
                source_id,
                2,
                "zephyr figure was recorded",
                _unit(1.0),
            )
            found = conn.execute(
                "SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH 'zephyr'"
            ).fetchall()
            self.assertEqual([int(row[0]) for row in found], [chunk_id])
            delete_source(conn, source_id)
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0], 0)
            self.assertEqual(
                conn.execute(
                    "SELECT COUNT(*) FROM chunks_fts WHERE chunks_fts MATCH 'zephyr'"
                ).fetchone()[0],
                0,
            )
            conn.close()


class FusionTest(unittest.TestCase):
    def test_rrf_k60_orders_two_rankings(self) -> None:
        fused = reciprocal_rank_fusion([[1, 2, 3], [2, 3, 1]], k=60)
        self.assertEqual([item for item, _score in fused], [2, 1, 3])
        scores = dict(fused)
        self.assertAlmostEqual(scores[2], (1 / 62) + (1 / 61))
        self.assertAlmostEqual(scores[1], (1 / 61) + (1 / 63))
        self.assertAlmostEqual(scores[3], (1 / 63) + (1 / 62))

    def test_a_miss_adds_nothing_for_that_list(self) -> None:
        fused = reciprocal_rank_fusion([[1, 2], [3]], k=60)
        scores = dict(fused)
        self.assertAlmostEqual(scores[2], 1 / 62)
        self.assertAlmostEqual(scores[3], 1 / 61)
        self.assertNotIn(4, scores)

    def test_inactive_source_is_absent_even_when_it_matches_better(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            conn = connect(Path(tmp) / "notebook.db")
            create_schema(conn)
            active = add_source(conn, "Active", "a.md", active=True)
            quiet = add_source(conn, "Quiet", "q.md", active=False)
            add_chunk(conn, active, 1, "zebra appears once", _unit(0.2))
            add_chunk(
                conn,
                quiet,
                4,
                "zebra zebra zebra zebra dominates the page",
                _unit(1.0),
            )
            hits = hybrid_search(conn, "zebra", _unit(1.0))
            self.assertTrue(hits)
            self.assertTrue(all(hit.source_id == active for hit in hits))
            self.assertNotIn("dominates", " ".join(hit.content for hit in hits))
            conn.close()

    def test_closer_inactive_vectors_do_not_hide_the_active_chunk(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            conn = connect(Path(tmp) / "notebook.db")
            create_schema(conn)
            active = add_source(conn, "Active", "a.md", active=True)
            quiet = add_source(conn, "Quiet", "q.md", active=False)
            active_id = add_chunk(conn, active, 2, "kept aside from the query text", _unit(0.2))
            for _index in range(30):
                add_chunk(conn, quiet, 1, "near the query", _unit(1.0))
            found = search_vec(conn, _unit(1.0), limit=20)
            self.assertIn(active_id, found)
            self.assertEqual(len(found), 1)
            hits = hybrid_search(conn, "nomatch", _unit(1.0), limit=20)
            self.assertEqual([hit.id for hit in hits], [active_id])
            conn.close()


class PackTest(unittest.TestCase):
    def test_more_than_eight_stays_inside_five_to_eight_and_the_budget(self) -> None:
        chunks = [
            Retrieved(index, 1, "Paper", index, "token " * 30, 1.0 - index / 100)
            for index in range(1, 11)
        ]
        packed = pack_context(chunks)
        self.assertGreaterEqual(len(packed.chunks), 5)
        self.assertLessEqual(len(packed.chunks), 8)
        self.assertLessEqual(packed.token_count, 16384)
        self.assertEqual(
            packed.token_count,
            sum(estimate_tokens(block_text(chunk)) for chunk in packed.chunks),
        )

    def test_huge_chunks_are_trimmed_under_the_budget(self) -> None:
        chunks = [
            Retrieved(index, 1, "Paper", 1, "A" * 100_000, 1.0)
            for index in range(1, 11)
        ]
        packed = pack_context(chunks)
        self.assertGreaterEqual(len(packed.chunks), 5)
        self.assertLessEqual(len(packed.chunks), 8)
        self.assertLessEqual(packed.token_count, 16384)
        self.assertGreater(packed.token_count, 0)

    def test_fewer_than_five_hits_are_kept(self) -> None:
        chunks = [Retrieved(1, 1, "Paper", 1, "short", 1.0)]
        packed = pack_context(chunks)
        self.assertEqual(len(packed.chunks), 1)
        self.assertLessEqual(packed.token_count, 16384)


class PromptTest(unittest.TestCase):
    def test_prompt_labels_every_chunk_and_requires_citations(self) -> None:
        chunks = [
            Retrieved(7, 1, "North", 3, "The figure was 17 percent.", 0.9),
            Retrieved(8, 1, "West", 2, "Median duration was 8 months.", 0.4),
        ]
        prompt = render_prompt("What was the figure?", chunks)
        self.assertIn("[Fuente: North | Pág: 3 | ID: 7]", prompt)
        self.assertIn("[Fuente: West | Pág: 2 | ID: 8]", prompt)
        self.assertIn("The figure was 17 percent.", prompt)
        self.assertIn("[ID: Z]", prompt)
        self.assertIn("refuse", prompt.lower())


class SplitTest(unittest.TestCase):
    def test_heading_page_and_fifteen_percent_overlap(self) -> None:
        paragraph = _paragraph()
        chunk_size = 200
        pages = [PageText(4, f"# Methods\n\n{paragraph}")]
        chunks = chunk_pages(pages, chunk_size=chunk_size)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(chunk.page_num == 4 for chunk in chunks))
        self.assertTrue(all(chunk.heading == "Methods" for chunk in chunks))
        self.assertTrue(chunks[0].content.startswith("# Methods"))
        expected = overlap_size(chunk_size)
        for left, right in zip(chunks, chunks[1:]):
            shared = _shared_prefix(left.content, right.content)
            self.assertGreaterEqual(shared, expected - 1)
            self.assertLessEqual(shared, expected + 2)

    def test_pdf_and_html_keep_page_and_heading(self) -> None:
        paragraph = _paragraph()
        with tempfile.TemporaryDirectory() as tmp:
            pdf_path = Path(tmp) / "note.pdf"
            _write_pdf(pdf_path, paragraph)
            pdf_chunks = chunk_pages(extract_pdf(pdf_path), chunk_size=200)
        self.assertGreater(len(pdf_chunks), 1)
        self.assertTrue(all(chunk.page_num == 1 for chunk in pdf_chunks))
        self.assertTrue(any(chunk.heading == "Methods" for chunk in pdf_chunks))
        self.assertTrue(any(chunk.content.startswith("# Methods") for chunk in pdf_chunks))
        html = (
            "<html><head><title>Study</title></head><body><article>"
            "<h1>Methods</h1><p>"
            + paragraph
            + "</p></article></body></html>"
        )
        html_chunks = chunk_pages(extract_html(html), chunk_size=200)
        self.assertGreater(len(html_chunks), 1)
        self.assertTrue(all(chunk.page_num == 1 for chunk in html_chunks))
        self.assertTrue(any(chunk.heading == "Methods" for chunk in html_chunks))
        expected = overlap_size(200)
        for left, right in zip(html_chunks, html_chunks[1:]):
            shared = _shared_prefix(left.content, right.content)
            self.assertGreaterEqual(shared, expected - 1)
            self.assertLessEqual(shared, expected + 2)

    def test_short_text_is_one_chunk(self) -> None:
        self.assertEqual(recursive_split("Only a heading line.", 80), ["Only a heading line."])


class MetalPathTest(unittest.TestCase):
    def test_sources_name_mlx_and_reject_external_servers(self) -> None:
        files = _python_files()
        notebook = [path for path in files if "notebook" in path.parts]
        rag = [path for path in files if "notebook" not in path.parts]
        notebook_blob = "\n".join(path.read_text(encoding="utf-8") for path in notebook)
        rag_blob = "\n".join(path.read_text(encoding="utf-8") for path in rag)
        for banned in NOTEBOOK_BANNED:
            self.assertNotIn(banned, notebook_blob, banned)
        for banned in RAG_BANNED:
            self.assertNotIn(banned, rag_blob, banned)
        runtime = (ROOT / "src" / "notebook" / "runtime.py").read_text(encoding="utf-8")
        ingest = (ROOT / "src" / "notebook" / "ingest.py").read_text(encoding="utf-8")
        app = (ROOT / "src" / "notebook" / "app.py").read_text(encoding="utf-8")
        self.assertIn("mlx_lm.load", runtime)
        self.assertIn("mlx_lm.stream_generate", runtime)
        self.assertIn("apply_chat_template", runtime)
        self.assertIn("mlx-embeddings", notebook_blob)
        self.assertIn("mlx_embeddings", runtime)
        self.assertIn("mx.clear_cache", runtime)
        self.assertIn("mx.clear_cache", ingest)
        self.assertIn("@work(thread=True, exclusive=True", app)
        self.assertIn("embed_texts", app)
        self.assertIn("generate_stream", app)
        for path in files:
            ast.parse(path.read_text(encoding="utf-8"))

    def test_serializer_blocks_a_second_embed_until_release(self) -> None:
        from src.notebook import runtime

        entered = threading.Event()
        release = threading.Event()

        def fake(texts: list[str]) -> list[list[float]]:
            entered.set()
            self.assertTrue(release.wait(timeout=2))
            return [[0.0] * embedding_width() for _text in texts]

        runtime.metal_lock.acquire()
        held = True
        thread = threading.Thread(target=lambda: runtime.embed_texts(["hello"]))
        try:
            with patch.object(runtime, "_embed_locked", fake):
                thread.start()
                time.sleep(0.2)
                self.assertFalse(entered.is_set())
                self.assertTrue(thread.is_alive())
                runtime.metal_lock.release()
                held = False
                self.assertTrue(entered.wait(timeout=2))
                release.set()
                thread.join(timeout=2)
        finally:
            release.set()
            if held and runtime.metal_lock.locked():
                runtime.metal_lock.release()
            if thread.is_alive():
                thread.join(timeout=2)
        self.assertFalse(thread.is_alive())

    def test_bulk_ingest_calls_the_shipped_clear(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            source = folder / "note.md"
            source.write_text("# Methods\n\nClearance was recorded.\n", encoding="utf-8")
            conn = connect(folder / "notebook.db")
            create_schema(conn)
            calls: list[list[str]] = []

            def embed(texts: list[str]) -> list[list[float]]:
                calls.append(texts)
                return [_unit(1.0) for _text in texts]

            ids = ingest_documents(conn, [source], embed)
            self.assertEqual(len(ids), 1)
            self.assertEqual(len(calls), 1)
            stored = conn.execute("SELECT content, page_num FROM chunks").fetchall()
            self.assertTrue(stored)
            self.assertIn("Clearance", stored[0][0])
            conn.close()

    def test_bulk_ingest_keeps_the_rows_when_mlx_does_not_load(self) -> None:
        real_import = builtins.__import__

        def blocked(name: str, *args: object, **kwargs: object) -> object:
            if name == "mlx.core" or name.startswith("mlx."):
                raise ImportError("libmlx.so")
            return real_import(name, *args, **kwargs)

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            source = folder / "note.md"
            source.write_text("# Methods\n\nClearance was recorded.\n", encoding="utf-8")
            conn = connect(folder / "notebook.db")
            create_schema(conn)

            def embed(texts: list[str]) -> list[list[float]]:
                return [_unit(1.0) for _text in texts]

            with patch("builtins.__import__", side_effect=blocked):
                ids = ingest_documents(conn, [source], embed)
            self.assertEqual(len(ids), 1)
            stored = conn.execute("SELECT content FROM chunks").fetchall()
            self.assertIn("Clearance", stored[0][0])
            conn.close()


def _python_files() -> list[Path]:
    files: list[Path] = []
    for root in SCAN_ROOTS:
        if root.is_file():
            files.append(root)
            continue
        files.extend(path for path in root.rglob("*.py") if path.name != "__pycache__")
    return files


class ModelChoiceTest(unittest.TestCase):
    def test_instruct_model_comes_from_the_environment(self) -> None:
        from src.notebook.models import language_model

        source = (ROOT / "src" / "notebook" / "models.py").read_text(encoding="utf-8")
        self.assertNotIn("Qwen", source)
        self.assertNotIn("/Users/", source)
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("NOTEBOOK_LLM_MODEL", None)
            with self.assertRaises(RuntimeError) as caught:
                language_model()
        self.assertIn("NOTEBOOK_LLM_MODEL", str(caught.exception))
        self.assertIn("Nothing is downloaded", str(caught.exception))
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"NOTEBOOK_LLM_MODEL": tmp}):
                self.assertEqual(language_model(), tmp)
        with patch.dict(os.environ, {"NOTEBOOK_LLM_MODEL": "/missing/writer"}):
            with self.assertRaises(RuntimeError) as caught:
                language_model()
        self.assertIn("Nothing is downloaded", str(caught.exception))


class ImportSurfaceTest(unittest.TestCase):
    def test_package_exports_the_functions_tests_call(self) -> None:
        import src.notebook as notebook

        self.assertEqual(notebook.embedding_width(), embedding_width())
        self.assertIs(notebook.reciprocal_rank_fusion, reciprocal_rank_fusion)
        self.assertTrue(callable(notebook.connect))
        self.assertTrue(callable(notebook.create_schema))
        self.assertTrue(callable(notebook.pack_context))
        self.assertTrue(callable(notebook.render_prompt))


