"""Comprehensive Phase 2 behavior tests for desktop backend contract & isolation."""

from __future__ import annotations

import http.server
import io
import json
import os
import socket
import threading
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pymupdf

import src.rag.desktop_backend as backend
import src.rag.engine as engine
from src.rag.desktop_store import DesktopStore, validate_llm_url
from src.rag.paths import CatalogPaths, use_catalog_paths


def _topic_embed(texts: list[str], *, prompt_name: str, identity=None, **_kwargs) -> list[list[float]]:
    """Deterministic 768-dim embedder separating topics so retrieval tests are exact."""
    out = []
    for text in texts:
        low = text.lower()
        vec = [0.0] * engine.EMBED_DIM
        vec[0] = 1.0 if ("alpha" in low or "mars" in low or "42" in low) else 0.05
        vec[1] = 1.0 if ("beta" in low or "venus" in low or "99" in low) else 0.05
        vec[2] = 1.0 if ("gamma" in low or "jupiter" in low or "77" in low) else 0.05
        vec[3] = 0.1
        norm = sum(v * v for v in vec) ** 0.5
        out.append([v / norm for v in vec])
    return out


class _MockOpenAIHandler(http.server.BaseHTTPRequestHandler):
    requests_log: list[dict] = []
    reply_text: str = "Mars mission reserve is 42 percent [1]."

    def log_message(self, format: str, *args) -> None:
        return

    def do_GET(self) -> None:
        if self.path.endswith("/models"):
            body = json.dumps({"data": [{"id": "mock-local-model", "loaded": True}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(404)
        self.end_headers()

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        type(self).requests_log.append(payload)
        body = json.dumps(
            {
                "choices": [
                    {
                        "message": {"role": "assistant", "content": type(self).reply_text},
                        "finish_reason": "stop",
                    }
                ]
            }
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def _start_mock_server() -> tuple[http.server.ThreadingHTTPServer, str]:
    _MockOpenAIHandler.requests_log = []
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockOpenAIHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{port}/v1/chat/completions"


class DesktopContractTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.appdata = self.root / "appdata"
        self.model_dir = self.root / "local-embed-model"
        self.model_dir.mkdir()
        (self.model_dir / "config.json").write_text('{"model_type":"bert"}', encoding="utf-8")
        (self.model_dir / "model.safetensors").write_bytes(b"stub-weights")

        self.docs_dir = self.root / "user-docs"
        self.docs_dir.mkdir()
        self.alpha_file = self.docs_dir / "alpha.txt"
        self.alpha_file.write_text(
            "Alpha Mars Report\nThe Mars mission reserve is 42 percent in 2026.\n",
            encoding="utf-8",
        )
        self.beta_file = self.docs_dir / "beta.txt"
        self.beta_file.write_text(
            "Beta Venus Report\nThe Venus probe pressure is 99 bar in 2027.\n",
            encoding="utf-8",
        )
        self.csv_file = self.docs_dir / "metrics.csv"
        self.csv_file.write_text(
            "planet,metric,value\nMars,reserve,42\nVenus,pressure,99\nJupiter,moons,77\n",
            encoding="utf-8",
        )

        self.env_patch = patch.dict(
            os.environ,
            {
                "LOCAL_CATALOGUE_DATA_DIR": str(self.appdata),
                "RAG_EMBED_MODEL": str(self.model_dir),
            },
        )
        self.env_patch.start()
        self.addCleanup(self.env_patch.stop)

        self.embed_patch = patch.object(engine, "embed_texts", side_effect=_topic_embed)
        self.embed_patch.start()
        self.addCleanup(self.embed_patch.stop)

    def _new_backend(self) -> tuple[backend.DesktopBackend, io.StringIO]:
        out = io.StringIO()
        return backend.DesktopBackend(out, store=DesktopStore(self.appdata)), out

    def test_notebook_isolation_and_delete_never_touches_original_files(self) -> None:
        b, _ = self._new_backend()
        nb_a = b.dispatch("r1", "notebooks.create", {"name": "Notebook A"})["notebook_id"]
        nb_b = b.dispatch("r2", "notebooks.create", {"name": "Notebook B"})["notebook_id"]

        b.dispatch("r3", "sources.add", {"notebook_id": nb_a, "paths": [str(self.alpha_file)]})
        b.dispatch("r4", "sources.add", {"notebook_id": nb_b, "paths": [str(self.beta_file)]})
        b.dispatch("r5", "sources.reindex", {"notebook_id": nb_a})
        b.dispatch("r6", "sources.reindex", {"notebook_id": nb_b})

        # Notes in A do not appear in B
        b.dispatch("r7", "notes.save", {"notebook_id": nb_a, "title": "A Note", "content": "Mars 42"})
        self.assertEqual(len(b.dispatch("r8", "notes.list", {"notebook_id": nb_b})["notes"]), 0)

        # Searching B for Mars/Alpha must not return Notebook A's document
        res_b = b.dispatch("r9", "chat.search", {"notebook_id": nb_b, "question": "What is the Mars reserve?"})
        for cit in res_b["citations"]:
            self.assertNotIn("alpha.txt", cit["source_path"])

        # Deleting Notebook A must NEVER delete user's original alpha.txt
        b.dispatch("r10", "notebooks.delete", {"notebook_id": nb_a})
        self.assertTrue(self.alpha_file.is_file())
        remaining = b.dispatch("r11", "notebooks.list", {})["notebooks"]
        self.assertEqual([n["notebook_id"] for n in remaining], [nb_b])

    def test_source_selection_enforced_across_all_search_and_writer_routes(self) -> None:
        server, url = _start_mock_server()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        b, _ = self._new_backend()
        b.dispatch(
            "s1",
            "settings.update",
            {"settings": {"llm_url": url, "llm_model": "mock-local-model", "allow_lan_llm": False}},
        )

        nb = b.dispatch("n1", "notebooks.create", {"name": "Selection Test"})["notebook_id"]
        added = b.dispatch(
            "a1", "sources.add", {"notebook_id": nb, "paths": [str(self.alpha_file), str(self.beta_file)]}
        )["added"]
        alpha_id = next(s["source_id"] for s in added if s["name"] == "alpha.txt")
        beta_id = next(s["source_id"] for s in added if s["name"] == "beta.txt")
        b.dispatch("i1", "sources.reindex", {"notebook_id": nb})

        # Uncheck beta.txt -> comparison query asking about Mars AND Venus must NEVER send beta.txt to writer!
        b.dispatch("e1", "sources.set_enabled", {"notebook_id": nb, "source_id": beta_id, "enabled": False})
        _MockOpenAIHandler.requests_log.clear()
        chat_res = b.dispatch(
            "c1",
            "chat.ask",
            {
                "notebook_id": nb,
                "session": "s1",
                "question": "Compare Mars reserve and Venus pressure",
            },
        )
        self.assertTrue(chat_res["used_writer"])
        self.assertEqual(len(_MockOpenAIHandler.requests_log), 1)
        sent_user_prompt = str(_MockOpenAIHandler.requests_log[0]["messages"][1]["content"])
        pages_section = sent_user_prompt.split("Pages:\n", 1)[1].split("\n\nQuestion again:", 1)[0]
        self.assertIn("42", pages_section)
        self.assertNotIn("beta.txt", pages_section)
        self.assertNotIn("Beta Venus Report", pages_section)
        self.assertNotIn("99 bar", pages_section)

        # Study artifact also respects selection (never sends unchecked beta.txt)
        _MockOpenAIHandler.requests_log.clear()
        _MockOpenAIHandler.reply_text = "Mars reserve is 42 percent [1]."
        study = b.dispatch("st1", "chat.study_artifact", {"notebook_id": nb, "kind": "summary", "language": "en"})
        self.assertIn("42", study["content"])
        study_prompt = str(_MockOpenAIHandler.requests_log[0]["messages"][1]["content"])
        self.assertNotIn("99 bar", study_prompt)

        # Uncheck ALL sources -> refuses without calling writer!
        b.dispatch("e2", "sources.set_enabled", {"notebook_id": nb, "source_id": alpha_id, "enabled": False})
        _MockOpenAIHandler.requests_log.clear()
        no_src = b.dispatch(
            "c2",
            "chat.ask",
            {"notebook_id": nb, "session": "s1", "question": "What is the Mars reserve?"},
        )
        self.assertEqual(no_src["kind"], "no_sources")
        self.assertFalse(no_src["used_writer"])
        self.assertEqual(len(_MockOpenAIHandler.requests_log), 0)

    def test_cancellation_preserves_last_valid_index_and_errors_are_recorded(self) -> None:
        b, _ = self._new_backend()
        nb = b.dispatch("n1", "notebooks.create", {"name": "Cancel Test"})["notebook_id"]
        b.dispatch("a1", "sources.add", {"notebook_id": nb, "paths": [str(self.alpha_file)]})
        first = b.dispatch("i1", "sources.reindex", {"notebook_id": nb})
        self.assertEqual(first["chunk_count"], 1)

        # Add a second source + a corrupt PDF, then cancel during reindex
        b.dispatch("a2", "sources.add", {"notebook_id": nb, "paths": [str(self.beta_file)]})
        cancel_ev = threading.Event()
        cancel_ev.set()
        cancelled = b.dispatch("i2", "sources.reindex", {"notebook_id": nb}, cancel_event=cancel_ev)
        self.assertTrue(cancelled["cancelled"])
        self.assertTrue(cancelled["preserved_previous_index"])

        # Previous index with alpha.txt is still valid and searchable!
        search = b.dispatch("q1", "chat.search", {"notebook_id": nb, "question": "What is Mars reserve?"})
        self.assertIn("42", search["answer"])

        # Corrupt PDF records status="error" on that source while indexing valid sources cleanly.
        corrupt_pdf = self.docs_dir / "broken.pdf"
        corrupt_pdf.write_bytes(b"not-a-valid-pdf")
        b.dispatch("a3", "sources.add", {"notebook_id": nb, "paths": [str(corrupt_pdf)]})
        reindexed = b.dispatch("i3", "sources.reindex", {"notebook_id": nb})
        statuses = {s["name"]: s["status"] for s in reindexed["sources"]}
        self.assertEqual(statuses["alpha.txt"], "ready")
        self.assertEqual(statuses["beta.txt"], "ready")
        self.assertEqual(statuses["broken.pdf"], "error")

    def test_persistence_across_backend_restart_and_modified_source_citation(self) -> None:
        server, url = _start_mock_server()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)

        # Instance 1: create notebook, index, chat, save note
        b1, _ = self._new_backend()
        b1.dispatch("s1", "settings.update", {"settings": {"llm_url": url, "llm_model": "mock-local-model"}})
        nb = b1.dispatch("n1", "notebooks.create", {"name": "Persistent NB"})["notebook_id"]
        added = b1.dispatch("a1", "sources.add", {"notebook_id": nb, "paths": [str(self.alpha_file), str(self.csv_file)]})["added"]
        alpha_id = next(s["source_id"] for s in added if s["name"] == "alpha.txt")
        csv_id = next(s["source_id"] for s in added if s["name"] == "metrics.csv")
        b1.dispatch("i1", "sources.reindex", {"notebook_id": nb})
        chat = b1.dispatch("c1", "chat.ask", {"notebook_id": nb, "session": "research", "question": "What is Mars reserve?"})
        cit = chat["citations"][0]
        b1.dispatch("nt1", "notes.save", {"notebook_id": nb, "title": "Saved reply", "content": chat["answer"], "citations": [cit]})

        # Verify CSV viewer works cleanly
        csv_view = b1.dispatch("v_csv", "viewer.read_text", {"notebook_id": nb, "source_id": csv_id, "locator": "rows:1-2"})
        self.assertIn("Mars", csv_view["content"])
        self.assertIsNone(csv_view["stale_notice"])

        # Restart: brand-new DesktopBackend reading the same appdata folder
        b2, _ = self._new_backend()
        boot = b2.dispatch("b1", "bootstrap", {})
        self.assertEqual(len(boot["notebooks"]), 1)
        self.assertEqual(boot["notebooks"][0]["name"], "Persistent NB")
        hist = b2.dispatch("h1", "chat.history", {"notebook_id": nb, "session": "research"})
        self.assertEqual(len(hist["turns"]), 1)
        notes = b2.dispatch("nt2", "notes.list", {"notebook_id": nb})["notes"]
        self.assertEqual(len(notes), 1)
        exported = b2.dispatch("ex1", "notes.export_markdown", {"notebook_id": nb})
        self.assertIn("# Persistent NB", exported["markdown"])

        # Modify alpha.txt on disk -> opening the saved citation MUST show saved passage + stale_notice!
        self.alpha_file.write_text("Alpha Mars Report\nEdited after indexing.\n", encoding="utf-8")
        stale = b2.dispatch(
            "v_stale",
            "viewer.open_citation",
            {
                "notebook_id": nb,
                "source_id": alpha_id,
                "locator": cit["locator"],
                "source_sha256": cit["source_sha256"],
                "passage": cit["passage"],
            },
        )
        self.assertIsNotNone(stale["stale_notice"])
        self.assertIn("42 percent", stale["passage_text"])
        self.assertNotIn("Edited after indexing", stale["content"])

        # Delete alpha.txt on disk -> still shows saved passage + stale_notice!
        self.alpha_file.unlink()
        missing = b2.dispatch(
            "v_missing",
            "viewer.open_citation",
            {
                "notebook_id": nb,
                "source_id": alpha_id,
                "locator": cit["locator"],
                "source_sha256": cit["source_sha256"],
                "passage": cit["passage"],
            },
        )
        self.assertIsNotNone(missing["stale_notice"])
        self.assertIn("42 percent", missing["passage_text"])

    def test_cli_catalog_copy_import_leaves_original_untouched(self) -> None:
        cli_root = self.root / "cli-repo"
        (cli_root / "data").mkdir(parents=True)
        orig_doc = cli_root / "data" / "alpha.txt"
        orig_doc.write_text("Alpha Mars Report\nMars reserve is 42 percent.\n", encoding="utf-8")
        cli_paths = CatalogPaths.for_root(cli_root)
        with use_catalog_paths(cli_paths):
            engine.index_catalog(rebuild=True, data_dir=cli_paths.data_dir)
        orig_db_bytes = cli_paths.db_path.read_bytes()

        b, _ = self._new_backend()
        imported = b.dispatch("imp1", "notebooks.import_cli", {"path": str(cli_root), "name": "Imported CLI"})
        nb_id = imported["notebook_id"]
        self.assertEqual(imported["chunk_count"], 1)

        # Query imported notebook
        res = b.dispatch("q_imp", "chat.search", {"notebook_id": nb_id, "question": "Mars reserve?"})
        self.assertIn("42", res["answer"])

        # Deleting imported notebook does not touch original CLI repo
        b.dispatch("del_imp", "notebooks.delete", {"notebook_id": nb_id})
        self.assertTrue(orig_doc.is_file())
        self.assertEqual(cli_paths.db_path.read_bytes(), orig_db_bytes)

    def test_network_rules_and_offline_zero_external_connections(self) -> None:
        # Loopback allowed by default
        url, is_lan = validate_llm_url("http://127.0.0.1:11434/v1/chat/completions", allow_lan=False)
        self.assertFalse(is_lan)
        self.assertTrue(url.startswith("http://127.0.0.1"))

        # LAN rejected unless explicitly opted in
        with self.assertRaises(ValueError):
            validate_llm_url("http://192.168.1.50:8080/v1/chat/completions", allow_lan=False)
        _, is_lan = validate_llm_url("http://192.168.1.50:8080/v1/chat/completions", allow_lan=True)
        self.assertTrue(is_lan)

        # Public cloud host ALWAYS rejected even when allow_lan=True
        with self.assertRaises(ValueError):
            validate_llm_url("https://api.openai.com/v1/chat/completions", allow_lan=True)

        # Offline execution: block all non-loopback sockets and prove full search + viewer runs offline
        real_connect = socket.socket.connect

        def guarded_connect(sock, address):
            host = address[0] if isinstance(address, tuple) else str(address)
            if host not in ("127.0.0.1", "localhost", "::1"):
                raise AssertionError(f"Unexpected external connection attempted to {host}")
            return real_connect(sock, address)

        with patch.object(socket.socket, "connect", guarded_connect):
            b, _ = self._new_backend()
            imp = b.dispatch("m1", "models.import_folder", {"path": str(self.model_dir), "copy": True})
            self.assertTrue(Path(imp["model_path"]).is_dir())
            nb = b.dispatch("n1", "notebooks.create", {"name": "Offline NB"})["notebook_id"]
            b.dispatch("a1", "sources.add", {"notebook_id": nb, "paths": [str(self.alpha_file)]})
            b.dispatch("i1", "sources.reindex", {"notebook_id": nb})
            res = b.dispatch("q1", "chat.search", {"notebook_id": nb, "question": "What is Mars reserve?"})
            self.assertIn("42", res["answer"])


if __name__ == "__main__":
    unittest.main()
