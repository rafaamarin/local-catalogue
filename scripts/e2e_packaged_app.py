"""End-to-end verification of the packaged Local Catalogue Desktop binary.

Spins up a local mock OpenAI-compatible HTTP server on 127.0.0.1, generates an
offline tiny 768-dim embedding model, and drives the *packaged* desktop binary
through `--e2e-packaged` against `data-example/`:

1. Verifies the packaged binary resolves its *bundled* Python 3.12 backend.
2. Creates a notebook, imports `data-example/`, and reindexes with progress.
3. Configures the mock local generation server, runs `models.test_writer`, and
   asks a grounded question (`chat.ask`), verifying citations point into
   `data-example/` and the mock server received the request.
4. Opens the cited source passage via `viewer.open_citation`.
5. Disables all sources, verifies `chat.ask` emits `no_sources_selected` and
   makes ZERO additional requests to the mock LLM server.
6. Saves a note and exports Markdown, verifying the output file on disk.
"""

from __future__ import annotations

import argparse
import http.server
import json
import os
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


class _MockOpenAIState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.chat_requests: list[dict] = []
        self.models_requests: int = 0


def _start_mock_server() -> tuple[http.server.ThreadingHTTPServer, _MockOpenAIState, str]:
    state = _MockOpenAIState()

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def do_GET(self) -> None:
            if self.path.rstrip("/") == "/v1/models":
                with state.lock:
                    state.models_requests += 1
                payload = {"object": "list", "data": [{"id": "mock-local-writer"}]}
                body = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:
            if self.path.rstrip("/") != "/v1/chat/completions":
                self.send_response(404)
                self.end_headers()
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            req = json.loads(raw.decode("utf-8"))
            with state.lock:
                state.chat_requests.append(req)
            answer = "La cifra registrada en el documento de ejemplo es 17 por ciento [1]."
            payload = {
                "id": "mock-chatcmpl-1",
                "object": "chat.completion",
                "model": req.get("model", "mock-local-writer"),
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": answer},
                        "finish_reason": "stop",
                    }
                ],
            }
            body = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    host, port = server.server_address
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, state, f"http://{host}:{port}/v1/chat/completions"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--app-bin", required=True, help="Path to packaged desktop binary or AppImage")
    parser.add_argument(
        "--extra-arg",
        action="append",
        default=[],
        help="Extra leading argument(s) passed to --app-bin (e.g. --appimage-extract-and-run)",
    )
    parser.add_argument(
        "--example-dir",
        default=str(ROOT / "data-example"),
        help="Directory with sample documents to index",
    )
    parser.add_argument(
        "--allow-unbundled",
        action="store_true",
        help="Do not require bundled Python runtime (for dev target/debug runs)",
    )
    args = parser.parse_args()

    app_bin = Path(args.app_bin).resolve()
    if not app_bin.exists():
        print(f"ERROR: packaged binary not found: {app_bin}", file=sys.stderr)
        return 1
    example_dir = Path(args.example_dir).resolve()
    if not example_dir.is_dir():
        print(f"ERROR: example dir not found: {example_dir}", file=sys.stderr)
        return 1

    server, state, mock_url = _start_mock_server()
    try:
        with tempfile.TemporaryDirectory(prefix="lc-e2e-packaged-") as td:
            td_path = Path(td)
            tiny_model = td_path / "tiny-embed-model"
            data_dir = td_path / "appdata"
            export_md = td_path / "exported-notes.md"

            # Build offline tiny 768-dim model
            subprocess.run(
                [sys.executable, str(ROOT / "scripts" / "make_tiny_embed_model.py"), str(tiny_model)],
                check=True,
            )

            env = os.environ.copy()
            env["LOCAL_CATALOGUE_DATA_DIR"] = str(data_dir)
            env["RAG_EMBED_MODEL"] = str(tiny_model)
            env["LOCAL_CATALOGUE_MOCK_LLM_URL"] = mock_url
            env["LOCAL_CATALOGUE_MOCK_LLM_MODEL"] = "mock-local-writer"
            env["LOCAL_CATALOGUE_E2E_EXAMPLE_DIR"] = str(example_dir)
            env["LOCAL_CATALOGUE_E2E_EXPORT_MD"] = str(export_md)
            env["HF_HUB_OFFLINE"] = "1"
            env["TRANSFORMERS_OFFLINE"] = "1"
            env["LOCAL_CATALOGUE_E2E_TRACE"] = "1"

            cmd = [str(app_bin), *args.extra_arg, "--e2e-packaged"]
            if not args.allow_unbundled:
                cmd.append("--require-bundled")

            proc = subprocess.run(
                cmd,
                env=env,
                capture_output=True,
                text=True,
                timeout=300,
            )
            if proc.returncode != 0:
                print("STDOUT:\n" + proc.stdout, file=sys.stderr)
                print("STDERR:\n" + proc.stderr, file=sys.stderr)
                return proc.returncode

            # Parse final JSON line from stdout
            lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
            if not lines:
                print("ERROR: empty stdout from --e2e-packaged", file=sys.stderr)
                return 1
            report = json.loads(lines[-1])
            assert report.get("ok") is True, f"E2E report not ok: {report}"
            if not args.allow_unbundled:
                assert report.get("bundled") is True, f"Expected bundled=true, got: {report}"
            assert report.get("chunks", 0) >= 1, f"Expected >= 1 chunk: {report}"
            assert report.get("citation_count", 0) >= 1, f"Expected >= 1 citation: {report}"
            assert report.get("no_sources_blocked") is True, f"Expected zero-sources block: {report}"
            assert export_md.is_file() and "17" in export_md.read_text(encoding="utf-8"), (
                f"Exported Markdown note missing expected content: {export_md}"
            )

            with state.lock:
                chat_calls = len(state.chat_requests)
                models_calls = state.models_requests
            assert models_calls >= 1, "Mock server /v1/models was never contacted by models.test_writer"
            assert chat_calls == 1, (
                f"Expected exactly 1 chat completion call (grounded ask only, zero when sources unchecked), got {chat_calls}"
            )

            print(
                json.dumps(
                    {
                        "e2e_ok": True,
                        "bundled": report["bundled"],
                        "python": report["python"],
                        "chunks": report["chunks"],
                        "citations": report["citation_count"],
                        "viewed": report["viewed"],
                        "mock_models_calls": models_calls,
                        "mock_chat_calls": chat_calls,
                        "no_sources_blocked": report["no_sources_blocked"],
                        "notes_exported": True,
                    },
                    indent=2,
                )
            )
            return 0
    finally:
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    raise SystemExit(main())
