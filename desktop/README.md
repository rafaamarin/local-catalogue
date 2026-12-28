# Local Catalogue Desktop

Native desktop client for **Local Catalogue**, built with [Rune](https://github.com/anomalyco/rune) (`rune` + `rune-kit`) in Rust and backed by the existing Python RAG engine (`src/rag/`) over a single stdio JSON-lines child process (zero local ports).

## Prerequisites for Development

- Rust toolchain (`stable`, `rustfmt`, `clippy`)
- `uv` (manages Python 3.12 and locked dependencies from `pyproject.toml` / `uv.lock`)
- Pinned `rune-cli` matching `desktop/Cargo.toml`:

```sh
cargo install --git https://github.com/anomalyco/rune --rev ab22de1474b682d497d7eb88720dc15e83a16ba3 --locked rune-cli
```

## Run & Verify Locally

```sh
# 1. Python tests (CLI compatibility + desktop backend contract)
uv sync --frozen --extra notebook
uv run python -m unittest tests/test_cli_compatibility.py tests/test_desktop_backend.py tests/test_desktop_contract.py tests/test_agent_contract.py

# 2. Rust formatting, lints, unit + headless Runtime tests, and accessibility check
cd desktop
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
rune check --a11y

# 3. Run the desktop app in development mode (uses local uv Python environment)
cargo run

# 4. Headless UI snapshot & scripted interaction smoke check
cargo build
./target/debug/local-catalogue-desktop --scene notebook --script scripts/headless_ui_smoke.json --at 1.5 --snap /tmp/ui-smoke.png --tree /tmp/ui-smoke.json --settle --size 1320x820
```

## Build Self-Contained Installers (`rune bundle`)

Stage the relocatable Python 3.12 + core `src/rag/` backend first (CPU-only PyTorch on Linux/Windows, zero symlinks):

```sh
uv run --no-extra notebook python scripts/stage_python_backend.py --out desktop/staged/backend
```

Then build the platform bundle from `desktop/`:

```sh
# macOS Apple Silicon (.app + .dmg)
rune bundle --format app,dmg --category public.app-category.productivity --entitlements entitlements.macos.plist --resource staged/backend:backend --out-dir target/bundle --json

# Windows x64 (directory + .zip + .msix)
rune bundle --format win-dir,win-zip,msix --category Office --resource staged/backend:backend --out-dir target/bundle --json

# Linux x64 (directory + .deb + .AppImage)
APPIMAGE_EXTRACT_AND_RUN=1 rune bundle --format linux-dir,deb,appimage --category Office --resource staged/backend:backend --out-dir target/bundle --json
```

Run the packaged end-to-end test (mock local OpenAI-compatible server + `data-example/` + offline tiny model):

```sh
uv run --no-extra notebook python scripts/e2e_packaged_app.py \
  --app-bin "desktop/target/bundle/Local Catalogue.app/Contents/MacOS/local-catalogue-desktop"
```

## Offline Installation (Air-Gapped Machines)

1. Install the packaged app (`.dmg`, `.msix`/`.zip`, `.AppImage`, or `.deb`).
2. Copy the pre-downloaded `google/embeddinggemma-2` directory (e.g., via USB) onto the target machine.
3. On first launch, click **Import local folder** in the setup wizard and select the model folder.
4. Connect to your local Ollama, llama.cpp, or MLX server (or use **Search-only** mode with no generation server). No internet access is required after setup.

## Code Signing Hooks (Prepared — No Releases Published)

`rune bundle` reads signing credentials strictly from environment variables (never from `rune.toml`). In `.github/workflows/desktop-bundle.yml`, signing activates automatically only if repository secrets are configured:

- **macOS:** `APPLE_SIGN_IDENTITY` (plus optional `APPLE_NOTARY_KEY`, `APPLE_NOTARY_KEY_ID`, `APPLE_NOTARY_ISSUER_ID` with `--notarize`). `rune bundle` performs inside-out codesigning of all nested `.dylib`/`.so`/Mach-O files inside `Contents/Resources/backend`.
- **Windows:** `WINDOWS_SIGN_PFX` + `WINDOWS_SIGN_PFX_PASS` (or `WINDOWS_SIGN_SHA1` / `WINDOWS_SIGN_DLIB` + `WINDOWS_SIGN_DMDF`) and optional `WINDOWS_SIGN_TIMESTAMP_URL`, passed with `--sign`.

## Licenses & Platform Notes

See [LICENSES.md](LICENSES.md) for the full dependency license audit (including PyMuPDF AGPL-3.0 / commercial licensing) and macOS Intel (`x86_64`) feasibility analysis.
