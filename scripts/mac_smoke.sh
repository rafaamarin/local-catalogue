#!/usr/bin/env bash
# Self-contained NASA smoke. Only the model and package caches survive.
set -euo pipefail
cd "$(dirname "$0")/.."
root=$PWD
if [[ $(uname -s) != Darwin || $(uname -m) != arm64 ]]; then
    echo "This smoke needs Apple Silicon macOS." >&2
    exit 1
fi
command -v uv >/dev/null || { echo "Install uv first." >&2; exit 1; }
unset RAG_LLM_MODEL RAG_LLM_URL
source scripts/mac_writer.env
export RAG_EMBED_MODEL=google/embeddinggemma-2 PYTHONHASHSEED=42
export PYTHONUNBUFFERED=1 NO_PROXY=127.0.0.1
work=$(mktemp -d "${TMPDIR:-/tmp}/catalog-smoke.XXXXXXXX")
pid=
cleanup() {
    if [[ -n "$pid" ]]; then
        kill "$pid" 2>/dev/null || true
        wait "$pid" 2>/dev/null || true
    fi
    rm -rf -- "$work"
}
trap cleanup EXIT
trap 'exit 130' INT TERM HUP

# Use an isolated copy so indexing cannot replace the owner's catalog or chats.
mkdir -p "$work/data/raw" "$work/src"
cp src/__init__.py "$work/src/"
cp -R src/rag "$work/src/"
cp data/raw/{earth_at_night_508,hst_overview_fact_sheet,hubblefocusgalaxies}.pdf "$work/data/raw/"
UV_PROJECT_ENVIRONMENT="$work/client" uv sync --frozen --python 3.12
client="$work/client/bin/python"
uv venv --python 3.12 "$work/writer"
writer="$work/writer/bin/python"
uv pip install --python "$writer" "$MLX_PACKAGE"
cd "$work"
"$client" -m src.rag index --data data/raw
"$client" - <<'PY'
import socket
with socket.socket() as sock:
    sock.bind(("127.0.0.1", 8080))  # Refuse a port already in use.
PY
"$writer" -m mlx_vlm.server --model "$RAG_LLM_MODEL" --host 127.0.0.1 --port 8080 &
pid=$!
"$client" - "$pid" <<'PY'
import json, os, sys, time, urllib.request
start = time.monotonic()
while time.monotonic() - start < 1800:
    os.kill(int(sys.argv[1]), 0)
    try:
        with urllib.request.urlopen("http://127.0.0.1:8080/v1/models", timeout=5) as response:
            models = json.load(response)["data"]
        if any(m.get("loaded") and m["id"] == os.environ["RAG_LLM_MODEL"] for m in models):
            print(f"Writer ready in {time.monotonic()-start:.3f}s")
            break
    except OSError:
        pass
    time.sleep(2)
else:
    raise SystemExit("Timed out waiting for the requested model to load.")
PY
"$client" "$root/scripts/smoke.py" --images
