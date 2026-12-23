"""A catalog from another embedding model is refused before search."""

from __future__ import annotations

import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import duckdb

from src.rag.session import Earlier, Session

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
        self.identity = engine.Embedder("local:test", Path("."))
        self.enterContext(patch.object(engine, "embedding_identity", return_value=self.identity))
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
                    [1.0] + [0.0] * (dim - 1),
                ],
            )
            con.execute(
                """
                CREATE TABLE page_images (
                    source_path VARCHAR, page INTEGER, jpeg BLOB, image_area DOUBLE, chars INTEGER,
                    PRIMARY KEY (source_path, page)
                )
                """
            )
        finally:
            con.close()
        manifest = {
            "model_name": model_name, "embedding_dim": dim, "chunk_count": 1,
            "data_dir": "data", "inputs": {}, "layout": "blocks", "page_images": True,
            "schema_version": 1, "embedding_revision": self.identity.revision,
            "embedding_key": self.identity.key, "chunker_version": engine.CHUNKER_VERSION, "render_version": engine.RENDER_VERSION,
        }
        manifest["snapshot_id"] = engine._snapshot_id(manifest)
        with duckdb.connect(str(self.db_path)) as con:
            con.execute("CREATE TABLE catalog_metadata AS SELECT ? AS payload", [json.dumps(manifest)])

    def test_fast_path_keeps_an_index_from_this_model(self) -> None:
        self._write_index(embedding_model(), EMBED_DIM)
        with patch.object(engine, "input_fingerprints", return_value={}):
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

        self.enterContext(patch.object(engine, "embedding_identity",
                                       return_value=engine.Embedder("local:test", Path("."))))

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

        def fake(texts: list[str], *, prompt_name: str, identity=None) -> list[list[float]]:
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


class ReliabilityTest(unittest.TestCase):
    def test_eviction_keeps_newest_vectors_in_memory_and_on_disk(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(engine, "_QUERY_CACHE_LIMIT", 2),
            patch.object(engine, "_QUERY_MEMORY", {}),
            patch.object(engine, "embed_texts", return_value=[[0.25] * EMBED_DIM]) as embed,
        ):
            path = Path(tmp) / "cache.json"
            for question in ("one", "two", "three", "two"):
                cached_query_vector(question, path)
            self.assertEqual(embed.call_count, 3)
            digests = [hashlib.sha256(text.encode()).hexdigest() for text in ("two", "three")]
            self.assertEqual(list(engine._read_query_cache(path)), digests)
            self.assertEqual([key[-1] for key in engine._QUERY_MEMORY], digests)
            cached_query_vector("one", path)
            self.assertEqual(embed.call_count, 4)

    def test_two_cache_writers_merge_distinct_misses(self):
        barrier = threading.Barrier(2, timeout=5)
        cache = self.root / "cache.json"
        seen = []
        def embed(*args, **kwargs):
            barrier.wait()
            return [[0.25] * EMBED_DIM]
        def query(text):
            seen.append(cached_query_vector(text, cache))
        with patch.object(engine, "embed_texts", side_effect=embed):
            workers = [threading.Thread(target=query, args=(text,)) for text in ("private one", "private two")]
            for worker in workers:
                worker.start()
            for worker in workers:
                worker.join(6)
        self.assertEqual(len(seen), 2)
        raw = cache.read_text()
        self.assertNotIn("private", raw)
        self.assertEqual(set(json.loads(raw)["items"]), {
            hashlib.sha256(text.encode()).hexdigest() for text in ("private one", "private two")
        })

    def test_invalid_json_utf8_nan_and_short_vectors_reembed(self):
        cache = self.root / "cache.json"
        digest = hashlib.sha256(b"question").hexdigest()
        key = engine.embedding_identity().key
        for broken in (b"{", b"\xff", *(json.dumps({"version": 1, "embedding_key": key,
                         "items": {digest: engine._pack_vector(vector)}}).encode()
                         for vector in ([float("nan")] * EMBED_DIM, [1.0], [0.0] * EMBED_DIM))):
            cache.write_bytes(broken)
            engine._QUERY_MEMORY.clear()
            self.assertEqual(cached_query_vector("question", cache), [0.25] * EMBED_DIM)
            persisted = json.loads(cache.read_text())
            self.assertEqual(persisted["version"], 1)
            self.assertNotEqual(cache.read_bytes(), broken)
        self.assertEqual(self.embed.call_count, 5)

    def test_check_and_eval_leave_live_cache_unchanged(self):
        from src.rag import check
        from src.rag.evaluation import measure

        self.file.write_text("The figure is 17 percent in the sample note.")
        self.enterContext(patch.object(engine, "INDEX_DIR", self.root))
        self.enterContext(patch.object(check, "DATA_EXAMPLE", self.data))
        self.addCleanup(engine._close_snapshot)
        index_catalog(data_dir=self.data)
        retrieve("private cached question")
        path = engine._query_cache_path()
        live_bytes = path.read_bytes()
        live_memory, live_reader = engine._QUERY_MEMORY, engine._snapshot
        check.run_check()
        measure([], 5)
        self.assertEqual(path.read_bytes(), live_bytes)
        self.assertIs(engine._QUERY_MEMORY, live_memory)
        self.assertIs(engine._snapshot, live_reader)

    def test_restart_hit_skips_model_after_document_only_rebuild(self):
        cache = self.root / "cache.json"
        first = index_catalog(data_dir=self.data)
        cached_query_vector("one", cache)
        self.file.write_text("new document content")
        second = index_catalog(data_dir=self.data)
        self.assertEqual(first["embedding_key"], second["embedding_key"])
        self.assertNotEqual(first["snapshot_id"], second["snapshot_id"])
        engine._QUERY_MEMORY.clear()
        self.embed.side_effect = AssertionError("cache hit must not load the embedder")
        self.assertEqual(cached_query_vector("one", cache), [0.25] * EMBED_DIM)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=engine.ROOT)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.data = self.root / "corpus"
        self.data.mkdir()
        self.file = self.data / "note.txt"
        self.file.write_text("one")
        self.enterContext(patch.multiple(engine, DB_PATH=self.root / "db.duckdb",
                                         MANIFEST_PATH=self.root / "manifest.json"))
        model = self.root / "model"
        model.mkdir()
        self.weights = model / "model.safetensors"
        self.weights.write_text("fake model")
        self.enterContext(patch.dict(os.environ, RAG_EMBED_MODEL=str(model)))
        self.embed = self.enterContext(patch.object(engine, "embed_texts",
                                                   return_value=[[0.25] * EMBED_DIM]))

    def test_same_id_new_body_never_rebinds(self):
        from src.rag.__main__ import _chat_turn
        from src.rag.cite import live_reference
        from src.rag.draft import Completion

        self.enterContext(patch.object(engine, "INDEX_DIR", self.root))
        self.addCleanup(engine._close_snapshot)
        self.file.write_text("Original catalog evidence says that the wheel aligns the machine.")
        path = self.root / "sessions.sqlite3"
        prior = index_catalog(data_dir=self.data)
        with patch("src.rag.__main__.complete_chat", return_value=Completion(
                "The wheel aligns the machine [1].")):
            _chat_turn("What does the wheel do?", root=engine.ROOT, recall=Session(path, "orbit"))
        old = Session(path, "orbit", budget=0).latest()
        ref, = old.refs
        self.assertEqual(old.snapshot_id, prior["snapshot_id"])
        self.assertIsNotNone(live_reference(ref, old.snapshot_id, engine.ROOT))
        neighbor = self.data / "other.txt"
        neighbor.write_text("Unrelated new source")
        index_catalog(data_dir=self.data)
        self.assertIsNotNone(live_reference(ref, old.snapshot_id, engine.ROOT))
        self.file.write_text("The wheel now turns the entire generator.")
        self.assertIsNone(live_reference(ref, old.snapshot_id, engine.ROOT))
        index_catalog(data_dir=self.data)
        self.assertEqual(engine.file_chunks(ref.path)[0].chunk_id, ref.chunk_id)
        self.assertIsNone(live_reference(ref, old.snapshot_id, engine.ROOT))
        replay = """
from pathlib import Path
import sys
from src.rag.session import Session
turn = Session(Path(sys.argv[1]), "orbit", 0).latest()
print(turn.refs[0].passage)
"""
        process = subprocess.run([sys.executable, "-c", replay, str(path)],
                                 check=True, capture_output=True, text=True, timeout=10)
        self.assertIn("Original catalog evidence", process.stdout)
        from src.rag.__main__ import _revalidate_trace, _saved_traces
        from src.rag.chat import run_chat
        output, opened = [], []
        run_chat(["/open 1"], output.append, ask=self.fail, sources=self.fail, reindex=self.fail,
                 initial_traces=_saved_traces(Session(path, "orbit", 0).latest(), engine.ROOT),
                 revalidate=lambda trace: _revalidate_trace(trace, engine.ROOT), opener=opened.append)
        self.assertIn("Historical passage", "".join(output))
        self.assertIn("Original catalog evidence", "".join(output))
        self.assertEqual(opened, [])

    def test_corrupt_duckdb_rebuild_preserves_sessions(self):
        saved = index_catalog(data_dir=self.data)
        session = self.root / "sessions.sqlite3"
        Session(session, "research").remember(Earlier("question", "original answer", ()))
        engine._close_snapshot()
        primary = engine.DB_PATH
        damaged = primary.read_bytes()[:512]
        primary.write_bytes(damaged)
        with self.assertRaisesRegex(RuntimeError, "preserved"):
            engine.read_manifest()
        with self.assertRaisesRegex(RuntimeError, "--data"):
            index_catalog()
        self.assertEqual(primary.read_bytes(), damaged)
        repaired = index_catalog(data_dir=self.data)
        self.assertEqual(repaired["snapshot_id"], saved["snapshot_id"])
        archive, = self.root.glob("*.recovery-*/db.duckdb")
        self.assertEqual(archive.read_bytes(), damaged)
        self.assertEqual(Session(session, "research").turns[-1].answer, "original answer")

    def test_kill_before_and_after_publish_selects_one_complete_snapshot(self):
        original = index_catalog(data_dir=self.data)
        self.file.write_text("replacement")
        code = """
import os
import sys
from pathlib import Path
from src.rag import engine
root, point = Path(sys.argv[1]), sys.argv[2]
engine.DB_PATH = root / "db.duckdb"
engine.MANIFEST_PATH = root / "manifest.json"
engine.embed_texts = lambda *a, **kw: [[0.25] * engine.EMBED_DIM]
replace = Path.replace
def interrupted(staged, target):
    if target == engine.DB_PATH and point == "before":
        os._exit(23)
    result = replace(staged, target)
    if target == engine.DB_PATH and point == "after":
        os._exit(23)
    return result
Path.replace = interrupted
engine.index_catalog(data_dir=root / "corpus")
"""
        for point, expected in (("before", "one"), ("after", "replacement")):
            engine._close_snapshot()
            process = subprocess.run([sys.executable, "-c", code, str(self.root), point],
                                     capture_output=True, timeout=10)
            self.assertEqual(process.returncode, 23, process.stderr)
            manifest = engine.read_manifest()
            self.assertEqual(manifest["snapshot_id"] == original["snapshot_id"], point == "before")
            self.assertEqual(engine.stored_chunk_count(), manifest["chunk_count"])
            self.assertIn(expected, engine.file_chunks(engine.rel_path(self.file))[0].chunk_text)

    def test_concurrent_publishers_cannot_overwrite_newer_inputs(self):
        first = index_catalog(data_dir=self.data)
        earlier_read = threading.Event()
        resume = threading.Event()
        self.file.write_text("second version")
        outcomes = {}
        def embed(*args, **kwargs):
            if threading.current_thread().name == "older-build":
                earlier_read.set()
                if not resume.wait(5):
                    raise AssertionError("publisher did not reach barrier")
            return [[.25] * EMBED_DIM]
        def publish(key):
            try:
                outcomes[key] = index_catalog(data_dir=self.data)
            except RuntimeError as exc:
                outcomes[key] = str(exc)
        with patch.object(engine, "embed_texts", side_effect=embed):
            older = threading.Thread(target=publish, args=("older",), name="older-build")
            newer = threading.Thread(target=publish, args=("newer",))
            older.start()
            self.assertTrue(earlier_read.wait(5))
            self.file.write_text("newest version")
            newer.start()
            resume.set()
            older.join(6)
            newer.join(6)
        self.assertIn("inputs changed", outcomes["older"])
        self.assertNotEqual(outcomes["newer"]["snapshot_id"], first["snapshot_id"])
        self.assertEqual(engine.read_manifest(), outcomes["newer"])
        self.assertIn("newest version", engine.file_chunks(engine.rel_path(self.file))[0].chunk_text)

    def test_mirror_failure_after_commit_is_nonfatal(self):
        first = index_catalog(data_dir=self.data)
        self.file.write_text("new evidence")
        replace = Path.replace
        def fail_mirror(source, target):
            if target == engine.MANIFEST_PATH:
                raise OSError("simulated mirror write failure")
            return replace(source, target)
        with patch.object(Path, "replace", fail_mirror), self.assertWarnsRegex(UserWarning, "mirror"):
            second = index_catalog(data_dir=self.data)
        self.assertNotEqual(first["snapshot_id"], second["snapshot_id"])
        self.assertEqual(engine.read_manifest(), second)

    def test_first_start_sample_then_restart_reuses_index(self):
        from src.rag.__main__ import _start
        from src.rag.options import Options

        with (patch.object(engine, "ROOT", self.root),
              patch("src.rag.__main__._chat", return_value=0) as chat,
              patch("src.rag.__main__._models", side_effect=RuntimeError("Writer unreachable."))):
            self.data.rename(self.root / "data-example")
            self.assertEqual(_start(None, None, Options()), 0)
            self.assertEqual(_start(None, None, Options()), 0)
        self.assertEqual(self.embed.call_count, 1)
        self.assertTrue(all(call.kwargs["search_only"] for call in chat.call_args_list))

    def test_start_does_not_replace_custom_scope(self):
        from src.rag.__main__ import _start
        from src.rag.options import Options

        first = index_catalog(data_dir=self.data)
        with patch("src.rag.__main__._chat", return_value=0):
            with self.assertRaisesRegex(ValueError, "index --data"):
                _start(self.root / "other", None, Options())
        self.assertEqual(engine.read_manifest(), first)

    def test_persistent_vector_hit_does_not_import_torch(self):
        self.enterContext(patch.object(engine, "INDEX_DIR", self.root))
        self.addCleanup(engine._close_snapshot)
        index_catalog(data_dir=self.data)
        retrieve("one")
        code = """
import sys
from pathlib import Path
from src.rag import engine
root = Path(sys.argv[1])
engine.DB_PATH = root / "db.duckdb"
engine.INDEX_DIR = root
print(engine.retrieve("one")[0].chunk_id)
assert "torch" not in sys.modules
"""
        child = subprocess.run([sys.executable, "-c", code, str(self.root)],
                               check=True, capture_output=True, text=True, timeout=10)
        self.assertEqual(child.stdout.strip(), retrieve("one")[0].chunk_id)

    def test_same_model_name_different_revision_cannot_mix_vectors(self):
        prior = index_catalog(data_dir=self.data)
        self.weights.write_text("changed model bytes")
        with self.assertRaisesRegex(RuntimeError, "embedding identity"):
            retrieve("one")
        self.assertEqual(engine.read_manifest(), prior)

    def test_prefix_or_chunker_change_invalidates_reuse(self):
        first = index_catalog(data_dir=self.data)
        with patch.object(engine, "CHUNKER_VERSION", engine.CHUNKER_VERSION + 1):
            with self.assertRaisesRegex(RuntimeError, "pipeline"):
                index_catalog(rebuild=False)
            rebuilt = index_catalog(data_dir=self.data)
        self.assertNotEqual(first["snapshot_id"], rebuilt["snapshot_id"])
        self.assertEqual(first["embedding_key"], rebuilt["embedding_key"])
        with patch.dict(engine.EMBED_PREFIXES, {engine.QUERY_PROMPT: "different"}):
            with self.assertRaisesRegex(RuntimeError, "embedding identity"):
                engine.require_current_index(first)

    def test_same_bytes_same_snapshot_after_reopen(self):
        first = index_catalog(data_dir=self.data)
        engine._close_snapshot()
        second = index_catalog(data_dir=self.data)
        self.assertEqual(first["snapshot_id"], second["snapshot_id"])

    @unittest.skipIf(os.name == "nt", "Windows keeps the published file locked during reads")
    def test_replace_between_search_and_read_keeps_text_and_image_together(self):
        import pymupdf
        from src.rag.images import page_images

        self.file.unlink()
        pdf = self.data / "source.pdf"
        self.enterContext(patch.object(engine, "INDEX_DIR", self.root))
        self.addCleanup(engine._close_snapshot)
        def write_pdf(word):
            with pymupdf.open() as doc:
                doc.new_page().insert_text((30, 70), f"The indexed report contains {word} evidence on this page.")
                doc.save(pdf)
        write_pdf("original")
        first = index_catalog(data_dir=self.data)
        other = self.root / "other.duckdb"
        write_pdf("replacement")
        with patch.object(engine, "DB_PATH", other):
            second = index_catalog(data_dir=self.data)
        with engine.catalog_read() as read:
            original = retrieve("evidence")
            self.assertEqual(read.manifest["snapshot_id"], first["snapshot_id"])
            old_image = page_images(original, 1)[0].jpeg
            other.replace(engine.DB_PATH)
            self.assertIn("original", engine.file_chunks(original[0].source_path)[0].chunk_text)
            self.assertEqual(page_images(original, 1)[0].jpeg, old_image)
        with engine.catalog_read() as read:
            updated = retrieve("evidence")
            self.assertEqual(read.manifest["snapshot_id"], second["snapshot_id"])
            self.assertIn("replacement", updated[0].chunk_text)
            self.assertNotEqual(page_images(updated, 1)[0].jpeg, old_image)

    @unittest.skipIf(os.name == "nt", "Windows readers release the file after every read")
    def test_reuse_stops_at_external_snapshot_replacement(self):
        self.addCleanup(engine._close_snapshot)
        self.enterContext(patch.object(engine, "INDEX_DIR", self.root))
        self.file.write_text("original record")
        index_catalog(data_dir=self.data)
        # Stage an independent publisher's database before opening the reader.
        other = self.root / "other.duckdb"
        self.file.write_text("replacement record")
        with patch.object(engine, "DB_PATH", other):
            index_catalog(data_dir=self.data)
        with patch.object(duckdb, "connect", wraps=duckdb.connect) as opened:
            self.assertIn("original", retrieve("original")[0].chunk_text)
            self.assertEqual(engine.stored_chunk_count(), 1)
            self.assertEqual(opened.call_count, 1)
            other.replace(engine.DB_PATH)
            # A stale BM25 index would request IDs absent from the new snapshot.
            self.assertIn("replacement", retrieve("original")[0].chunk_text)
            self.assertEqual(opened.call_count, 2)

    def test_reuse_rechecks_bytes_and_ignores_a_stale_mirror(self):
        first = index_catalog(data_dir=self.data)
        engine.MANIFEST_PATH.write_text("{}")
        self.assertEqual(index_catalog(rebuild=False), first)
        self.assertEqual(self.embed.call_count, 1)
        self.file.write_text("two")
        new = index_catalog(rebuild=False)
        self.assertNotEqual(first["inputs"], new["inputs"])
        self.assertEqual(self.embed.call_count, 2)
        self.assertIn("two", engine.file_chunks(engine.rel_path(self.file))[0].chunk_text)

    def test_invalid_batch_and_concurrent_edits_preserve_previous_snapshot(self):
        first = index_catalog(data_dir=self.data)
        self.file.write_text("two")
        self.embed.return_value = []
        with self.assertRaises(ValueError):
            index_catalog(data_dir=self.data)
        self.assertEqual(engine.read_manifest(), first)

        def changed(*args, **kwargs):
            self.file.write_text("three")
            return [[0.25] * EMBED_DIM]

        self.embed.side_effect = changed
        with self.assertRaisesRegex(RuntimeError, "inputs changed"):
            index_catalog(data_dir=self.data)
        self.assertEqual(engine.read_manifest(), first)
        self.assertIn("one", engine.file_chunks(engine.rel_path(self.file))[0].chunk_text)


class IncrementalIndexingTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory(dir=engine.ROOT)
        self.addCleanup(tmp.cleanup)
        self.addCleanup(engine._close_snapshot)
        self.root = Path(tmp.name)
        self.data = self.root / "corpus"
        self.data.mkdir()
        self.a = self.data / "alpha.txt"
        self.b = self.data / "beta.txt"
        self.a.write_text("alpha initial content")
        self.b.write_text("beta initial content")
        self.enterContext(patch.multiple(
            engine,
            DB_PATH=self.root / "db.duckdb",
            MANIFEST_PATH=self.root / "manifest.json",
            INDEX_DIR=self.root,
        ))
        self.model_dir = self.root / "model"
        self.model_dir.mkdir()
        self.weights = self.model_dir / "model.safetensors"
        self.weights.write_text("weights v1")
        self.enterContext(patch.dict(os.environ, RAG_EMBED_MODEL=str(self.model_dir)))
        self.calls: list[list[str]] = []

        def fake_embed(texts: list[str], *, prompt_name: str, identity=None) -> list[list[float]]:
            self.calls.append(list(texts))
            vectors = []
            for text in texts:
                digest = hashlib.sha256(text.encode()).digest()
                raw = [((digest[i % len(digest)] / 255.0) + 0.1) for i in range(EMBED_DIM)]
                norm = sum(v * v for v in raw) ** 0.5
                vectors.append([v / norm for v in raw])
            return vectors

        self.embed = self.enterContext(patch.object(engine, "embed_texts", side_effect=fake_embed))

    def _run_index(self, **kwargs) -> tuple[dict[str, object], str]:
        buf = io.StringIO()
        with redirect_stdout(buf):
            manifest = index_catalog(data_dir=self.data, **kwargs)
        return manifest, buf.getvalue()

    def test_edit_one_file_reuses_unchanged_and_embeds_only_edited(self) -> None:
        _, out1 = self._run_index()
        self.assertIn("reused 0, computed 2", out1)
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(len(self.calls[0]), 2)

        self.a.write_text("alpha updated content")
        _, out2 = self._run_index()
        self.assertIn("reused 1, computed 1", out2)
        self.assertEqual(len(self.calls), 2)
        self.assertEqual(len(self.calls[1]), 1)
        self.assertIn("alpha updated content", self.calls[1][0])
        self.assertIn("alpha updated content", engine.file_chunks(engine.rel_path(self.a))[0].chunk_text)
        self.assertIn("beta initial content", engine.file_chunks(engine.rel_path(self.b))[0].chunk_text)

    def test_add_file_embeds_only_new_chunk(self) -> None:
        self._run_index()
        gamma = self.data / "gamma.txt"
        gamma.write_text("gamma new content")
        manifest, out = self._run_index()
        self.assertEqual(manifest["chunk_count"], 3)
        self.assertIn("reused 2, computed 1", out)
        self.assertEqual(len(self.calls), 2)
        self.assertEqual(len(self.calls[1]), 1)
        self.assertIn("gamma new content", self.calls[1][0])

    def test_delete_file_skips_embedder_and_removes_deleted_chunks(self) -> None:
        self._run_index()
        self.b.unlink()
        manifest, out = self._run_index()
        self.assertEqual(manifest["chunk_count"], 1)
        self.assertIn("reused 1, computed 0", out)
        self.assertEqual(len(self.calls), 1, "delete-only reindex must not call embed_texts")
        self.assertEqual(engine.file_chunks(engine.rel_path(self.b)), [])
        self.assertEqual(len(engine.file_chunks(engine.rel_path(self.a))), 1)

    def test_rename_recomputes_renamed_path_and_reuses_unchanged(self) -> None:
        self._run_index()
        old_rel = engine.rel_path(self.b)
        renamed = self.data / "beta_renamed.txt"
        self.b.rename(renamed)
        manifest, out = self._run_index()
        self.assertEqual(manifest["chunk_count"], 2)
        self.assertIn("reused 1, computed 1", out)
        self.assertEqual(len(self.calls), 2)
        self.assertEqual(len(self.calls[1]), 1)
        self.assertIn("beta_renamed.txt", self.calls[1][0])
        self.assertEqual(engine.file_chunks(old_rel), [])
        self.assertEqual(len(engine.file_chunks(engine.rel_path(renamed))), 1)

    def test_nothing_changed_skips_collect_and_embedder(self) -> None:
        first, _ = self._run_index()
        with patch.object(engine, "collect_chunks", side_effect=AssertionError("should not collect")):
            second, out = self._run_index()
        self.assertEqual(second["snapshot_id"], first["snapshot_id"])
        self.assertIn("reused 2, computed 0", out)
        self.assertEqual(len(self.calls), 1)

    def test_force_and_cli_rebuild_recompute_all_chunks(self) -> None:
        self._run_index()
        _, out = self._run_index(force=True)
        self.assertIn("reused 0, computed 2", out)
        self.assertEqual(len(self.calls), 2)
        self.assertEqual(len(self.calls[1]), 2)

        from src.rag.__main__ import main

        with patch.object(sys, "argv", ["python -m src.rag", "index", "--data", str(self.data), "--rebuild"]):
            buf = io.StringIO()
            with redirect_stdout(buf):
                main()
        self.assertIn("reused 0, computed 2", buf.getvalue())
        self.assertEqual(len(self.calls), 3)
        self.assertEqual(len(self.calls[2]), 2)

    def test_model_revision_prefix_and_old_schema_recompute_all(self) -> None:
        self._run_index()

        # 1. Model revision change (same model path, different weights)
        self.weights.write_text("weights v2")
        _, out_rev = self._run_index()
        self.assertIn("reused 0, computed 2", out_rev)
        self.assertEqual(len(self.calls[-1]), 2)

        # 2. Different model path
        other_model = self.root / "model2"
        other_model.mkdir()
        (other_model / "model.safetensors").write_text("weights v2")
        with patch.dict(os.environ, RAG_EMBED_MODEL=str(other_model)):
            _, out_model = self._run_index()
        self.assertIn("reused 0, computed 2", out_model)
        self.assertEqual(len(self.calls[-1]), 2)

        # 3. Document prefix change
        with patch.dict(engine.EMBED_PREFIXES, {engine.DOCUMENT_PROMPT: "doc: "}):
            _, out_prefix = self._run_index()
        self.assertIn("reused 0, computed 2", out_prefix)
        self.assertEqual(len(self.calls[-1]), 2)

        # 4. Old schema_version = 0
        manifest = engine.read_manifest()
        manifest["schema_version"] = 0
        engine._close_snapshot()
        with duckdb.connect(str(engine.DB_PATH)) as db:
            db.execute("UPDATE catalog_metadata SET payload = ?", [json.dumps(manifest)])
        _, out_schema = self._run_index()
        self.assertIn("reused 0, computed 2", out_schema)
        self.assertEqual(len(self.calls[-1]), 2)

    def test_damaged_catalog_and_corrupt_chunks_table_recompute_all(self) -> None:
        self._run_index()
        engine._close_snapshot()

        # 1. Corrupt DuckDB file
        engine.DB_PATH.write_bytes(b"not a duckdb database")
        _, out_damaged = self._run_index()
        self.assertIn("reused 0, computed 2", out_damaged)
        self.assertEqual(len(self.calls[-1]), 2)

        # 2. Valid manifest but missing chunks table
        engine._close_snapshot()
        with duckdb.connect(str(engine.DB_PATH)) as db:
            db.execute("DROP TABLE chunks")
        _, out_missing_table = self._run_index()
        self.assertIn("reused 0, computed 2", out_missing_table)
        self.assertEqual(len(self.calls[-1]), 2)

    def test_duplicate_chunk_text_deduplicates_and_reuses(self) -> None:
        dup1 = engine.Chunk("id1", "a.txt", "text", "lines:1-1", "identical chunk text")
        dup2 = engine.Chunk("id2", "b.txt", "text", "lines:1-1", "identical chunk text")
        extra = engine.Chunk("id3", "c.txt", "text", "lines:1-1", "distinct chunk text")

        with patch.object(engine, "collect_chunks", return_value=([dup1, dup2], [], [], [])):
            manifest1, out1 = self._run_index()
        self.assertEqual(manifest1["chunk_count"], 2)
        self.assertIn("reused 0, computed 1", out1)
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(self.calls[0], ["identical chunk text"])

        self.a.write_text("trigger input change")
        with patch.object(engine, "collect_chunks", return_value=([dup1, dup2, extra], [], [], [])):
            manifest2, out2 = self._run_index()
        self.assertEqual(manifest2["chunk_count"], 3)
        self.assertIn("reused 2, computed 1", out2)
        self.assertEqual(len(self.calls), 2)
        self.assertEqual(self.calls[1], ["distinct chunk text"])

    def _dump_db(self, db_path: Path) -> dict[str, object]:
        with duckdb.connect(str(db_path), read_only=True) as db:
            manifest = engine.read_manifest(db)
            chunks = db.execute(
                "SELECT chunk_id, source_path, modality, locator, chunk_text, embedding "
                "FROM chunks ORDER BY chunk_id"
            ).fetchall()
            images = db.execute(
                "SELECT source_path, page, jpeg, image_area, chars "
                "FROM page_images ORDER BY source_path, page"
            ).fetchall()
        manifest = dict(manifest)
        manifest.pop("vector_db_path", None)
        return {
            "manifest": manifest,
            "chunks": [(*row[:5], [round(float(v), 6) for v in row[5]]) for row in chunks],
            "page_images": [(r[0], r[1], bytes(r[2]), round(float(r[3]), 6), r[4]) for r in images],
        }

    def _fresh_dump(self) -> dict[str, object]:
        fresh_db = self.root / "fresh.duckdb"
        fresh_manifest = self.root / "fresh_manifest.json"
        with patch.multiple(engine, DB_PATH=fresh_db, MANIFEST_PATH=fresh_manifest):
            self._run_index(force=True)
        return self._dump_db(fresh_db)

    def _write_pdf(self, name: str, text: str | None) -> Path:
        import pymupdf

        path = self.data / name
        doc = pymupdf.open()
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
        doc.save(path)
        doc.close()
        return path

    def test_broken_chunks_view_rebuilds_to_match_fresh(self) -> None:
        self._run_index()
        engine._close_snapshot()
        with duckdb.connect(str(engine.DB_PATH)) as db:
            db.execute("DROP TABLE chunks")
            db.execute("CREATE TABLE _missing_table (x INT)")
            db.execute("CREATE VIEW chunks AS SELECT * FROM _missing_table")
            db.execute("DROP TABLE _missing_table")
        _, out = self._run_index()
        self.assertNotIn("catalog up to date", out)
        self.assertIn("reused 0, computed 2", out)
        self.assertEqual(self._dump_db(engine.DB_PATH), self._fresh_dump())

    def test_manifest_missing_embedding_key_rebuilds_to_match_fresh(self) -> None:
        self._run_index()
        manifest = engine.read_manifest()
        manifest.pop("embedding_key")
        engine._close_snapshot()
        with duckdb.connect(str(engine.DB_PATH)) as db:
            db.execute("UPDATE catalog_metadata SET payload = ?", [json.dumps(manifest)])
        _, out = self._run_index()
        self.assertNotIn("catalog up to date", out)
        self.assertIn("reused 0, computed 2", out)
        self.assertEqual(self._dump_db(engine.DB_PATH), self._fresh_dump())

    def test_manifest_missing_inputs_rebuilds_to_match_fresh(self) -> None:
        self._run_index()
        manifest = engine.read_manifest()
        manifest.pop("inputs")
        engine._close_snapshot()
        with duckdb.connect(str(engine.DB_PATH)) as db:
            db.execute("UPDATE catalog_metadata SET payload = ?", [json.dumps(manifest)])
        _, out = self._run_index()
        self.assertNotIn("catalog up to date", out)
        self.assertEqual(self._dump_db(engine.DB_PATH), self._fresh_dump())

    def test_nan_vector_with_unchanged_files_rebuilds_without_reusing_nan(self) -> None:
        self._run_index()
        engine._close_snapshot()
        nan_vec = [float("nan")] * EMBED_DIM
        with duckdb.connect(str(engine.DB_PATH)) as db:
            bad_id = db.execute("SELECT chunk_id FROM chunks ORDER BY chunk_id LIMIT 1").fetchone()[0]
            db.execute("UPDATE chunks SET embedding = ? WHERE chunk_id = ?", [nan_vec, bad_id])
        _, out = self._run_index()
        self.assertNotIn("catalog up to date", out)
        self.assertIn("reused 1, computed 1", out)
        self.assertEqual(self._dump_db(engine.DB_PATH), self._fresh_dump())

    def test_dropped_embedding_column_with_unchanged_files_rebuilds_to_match_fresh(self) -> None:
        self._run_index()
        engine._close_snapshot()
        with duckdb.connect(str(engine.DB_PATH)) as db:
            db.execute("ALTER TABLE chunks DROP COLUMN embedding")
        _, out = self._run_index()
        self.assertNotIn("catalog up to date", out)
        self.assertIn("reused 0, computed 2", out)
        self.assertEqual(self._dump_db(engine.DB_PATH), self._fresh_dump())

    def test_emptied_page_images_with_pdf_rebuilds_to_match_fresh(self) -> None:
        self._write_pdf("doc.pdf", "Sample indexed PDF text for thumbnail check.")
        self._run_index()
        engine._close_snapshot()
        with duckdb.connect(str(engine.DB_PATH)) as db:
            db.execute("DELETE FROM page_images")
        _, out = self._run_index()
        self.assertNotIn("catalog up to date", out)
        self.assertEqual(self._dump_db(engine.DB_PATH), self._fresh_dump())

    def test_dropped_page_images_with_pdf_rebuilds_to_match_fresh(self) -> None:
        self._write_pdf("doc.pdf", "Sample indexed PDF text for dropped table check.")
        self._run_index()
        engine._close_snapshot()
        with duckdb.connect(str(engine.DB_PATH)) as db:
            db.execute("DROP TABLE page_images")
        _, out = self._run_index()
        self.assertNotIn("catalog up to date", out)
        self.assertEqual(self._dump_db(engine.DB_PATH), self._fresh_dump())

    def test_unextractable_pdf_without_page_images_stays_up_to_date(self) -> None:
        self._write_pdf("blank.pdf", None)
        first, _ = self._run_index()
        with patch.object(engine, "collect_chunks", side_effect=AssertionError("should not collect")):
            second, out = self._run_index()
        self.assertEqual(second["snapshot_id"], first["snapshot_id"])
        self.assertIn("catalog up to date: reused 2, computed 0", out)

    def test_force_with_rebuild_false_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self._run_index(rebuild=False, force=True)

    def test_zero_vector_alongside_healthy_row_rebuilds_to_match_fresh(self) -> None:
        self._run_index()
        engine._close_snapshot()
        zero_vec = [0.0] * EMBED_DIM
        with duckdb.connect(str(engine.DB_PATH)) as db:
            bad_id = db.execute("SELECT chunk_id FROM chunks ORDER BY chunk_id LIMIT 1").fetchone()[0]
            db.execute("UPDATE chunks SET embedding = ? WHERE chunk_id = ?", [zero_vec, bad_id])
        _, out = self._run_index()
        self.assertNotIn("catalog up to date", out)
        self.assertIn("reused 1, computed 1", out)
        self.assertEqual(self._dump_db(engine.DB_PATH), self._fresh_dump())

    def test_double_overflow_vector_is_not_reused_and_rebuilds_cleanly(self) -> None:
        self._run_index()
        engine._close_snapshot()
        with duckdb.connect(str(engine.DB_PATH)) as db:
            row = db.execute("SELECT chunk_id, source_path, modality, locator, chunk_text FROM chunks ORDER BY chunk_id LIMIT 1").fetchone()
            db.execute("DROP TABLE chunks")
            db.execute(
                f"""
                CREATE TABLE chunks (
                    chunk_id VARCHAR PRIMARY KEY,
                    source_path VARCHAR NOT NULL,
                    modality VARCHAR NOT NULL,
                    locator VARCHAR NOT NULL,
                    chunk_text VARCHAR NOT NULL,
                    embedding DOUBLE[{EMBED_DIM}]
                )
                """
            )
            db.execute("INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?)", [*row, [1e100] + [0.0] * (EMBED_DIM - 1)])
        self.b.write_text("beta edited to trigger rebuild")
        _, out = self._run_index()
        self.assertNotIn("catalog up to date", out)
        self.assertIn("reused 0, computed 2", out)
        self.assertEqual(self._dump_db(engine.DB_PATH), self._fresh_dump())

    def test_partial_pdf_page_image_loss_rebuilds_to_match_fresh(self) -> None:
        import pymupdf

        path = self.data / "two_pages.pdf"
        doc = pymupdf.open()
        p1 = doc.new_page()
        p1.insert_text((72, 72), "First page text for partial thumbnail loss test.")
        p2 = doc.new_page()
        p2.insert_text((72, 72), "Second page text for partial thumbnail loss test.")
        doc.save(path)
        doc.close()

        self._run_index()
        engine._close_snapshot()
        with duckdb.connect(str(engine.DB_PATH)) as db:
            db.execute("DELETE FROM page_images WHERE page = 2")
        _, out = self._run_index()
        self.assertNotIn("catalog up to date", out)
        self.assertEqual(self._dump_db(engine.DB_PATH), self._fresh_dump())

    def test_dropped_non_embedding_columns_rebuild_to_match_fresh(self) -> None:
        self._write_pdf("cols.pdf", "PDF text for column check.")
        self._run_index()

        engine._close_snapshot()
        with duckdb.connect(str(engine.DB_PATH)) as db:
            db.execute("ALTER TABLE chunks DROP COLUMN locator")
        _, out1 = self._run_index()
        self.assertNotIn("catalog up to date", out1)
        self.assertEqual(self._dump_db(engine.DB_PATH), self._fresh_dump())

        engine._close_snapshot()
        with duckdb.connect(str(engine.DB_PATH)) as db:
            db.execute("ALTER TABLE page_images DROP COLUMN chars")
        _, out2 = self._run_index()
        self.assertNotIn("catalog up to date", out2)
        self.assertEqual(self._dump_db(engine.DB_PATH), self._fresh_dump())
