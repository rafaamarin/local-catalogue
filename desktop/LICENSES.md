# Third-Party Licenses & Platform Packaging Audit

This document audits the licenses of the Python and Rust dependencies bundled inside **Local Catalogue Desktop** (`local-catalogue-desktop`), highlights licensing obligations (in particular **PyMuPDF**), and records platform build feasibility (macOS Intel, CPU-only PyTorch on Linux/Windows).

> **Note:** This audit is an engineering inventory based on package metadata pinned in `uv.lock` and `desktop/Cargo.lock` as of this revision. It is not formal legal advice.

---

## 1. Critical Finding: PyMuPDF (`pymupdf==1.28.2`)

- **License:** Dual Licensed — **GNU Affero General Public License v3.0 (AGPL-3.0)** or **Artifex Commercial License**.
- **Where it is used:** `src/rag/engine.py` (PDF text extraction and page rendering), `src/rag/images.py` (PDF page image rendering), and `src/rag/desktop_backend.py` (`viewer.render_page` / `viewer.open_citation` PDF bitmap rendering with passage highlighting).
- **Distribution impact when bundled in the desktop app:**
  Because PyMuPDF is imported in-process and bundled inside the distributable `.dmg`, `.msix`, `.zip`, `.AppImage`, and `.deb` packages, distributing those binaries publicly requires choosing one of three compliant paths:
  1. **Release the combined desktop application under AGPL-3.0** (including the corresponding source code, AGPL-3.0 license text, and attribution notices for all bundled components).
  2. **Obtain a commercial license from Artifex Software** covering redistribution of PyMuPDF / MuPDF inside the desktop installers.
  3. **Replace PyMuPDF with permissively licensed PDF libraries** before any non-AGPL redistribution (for example, `pypdfium2` — Apache-2.0/BSD-3-Clause — for PDF page rendering + text search/highlighting, combined with `pypdf` — BSD-3-Clause — for text extraction).

No releases are published by this repository until the maintainer selects one of the paths above.

---

## 2. Bundled Python Dependencies (`uv.lock`, core group only — excludes `notebook` extra)

The packaged backend (`scripts/stage_python_backend.py`) ships a standalone relocatable **CPython 3.12** runtime (PSF-2.0 License) plus only the core dependencies from `pyproject.toml`:

| Package | Locked Version | License | Notes |
| --- | --- | --- | --- |
| CPython (`python-build-standalone`) | 3.12.x | PSF-2.0 (with bundled OpenSSL Apache-2.0, SQLite Public Domain, zlib, libffi MIT, etc.) | Relocatable runtime staged by `uv` |
| `pymupdf` | 1.28.2 | **AGPL-3.0 or Artifex Commercial** | **Copyleft — see Section 1** |
| `torch` | 2.15.0 (macOS arm64) / 2.16.0+cpu (Linux & Windows) | BSD-3-Clause / Apache-2.0 / Apache-2.0 WITH LLVM-exception | CPU-only wheels on Linux & Windows (`pytorch-cpu` index in `pyproject.toml`) |
| `transformers` | 5.25.0 | Apache-2.0 | Local Hugging Face model loading |
| `huggingface-hub` | 2.5.0 | Apache-2.0 | Model download / local cache resolution |
| `tokenizers` | 0.23.3 | Apache-2.0 | Rust-backed fast tokenizers |
| `safetensors` | 0.8.0 | Apache-2.0 | Safe weight serialization |
| `sentencepiece` | 0.2.3 | Apache-2.0 | Tokenizer support |
| `duckdb` | 2.0.0 | MIT | Embedded analytical & vector store |
| `pandas` | 2.3.3 | BSD-3-Clause | Tabular ingestion (CSV/TSV/Parquet/Excel) |
| `pyarrow` | 26.0.1 | Apache-2.0 | Parquet support |
| `openpyxl` | 3.1.5 | MIT | Excel (`.xlsx`) support |
| `numpy` | 2.5.4 | BSD-3-Clause (with 0BSD/MIT/Zlib/CC0 components) | Numerical arrays |
| `scipy` | 1.18.1 | BSD-3-Clause | Scientific utilities |
| `pillow` | 13.0.0 | MIT-CMU | Image handling |
| `httpx` | 0.28.1 | BSD-3-Clause | Local OpenAI-compatible HTTP client |
| `pydantic` | 2.14.2 | MIT | Schema validation |
| `trafilatura` | 2.4.0 | Apache-2.0 | HTML/web-document text extraction |
| `pyyaml` | 6.0.4 | MIT | Config parsing |
| `jinja2` | 3.1.6 | BSD-3-Clause | Prompt templates |
| `filelock` | 4.3.2 | MIT | Cross-process lock files |
| `tqdm` | 4.70.1 | MPL-2.0 AND MIT | Progress reporting |
| `certifi` | 2026.10.23 | MPL-2.0 | CA bundle (weak file-level copyleft) |
| `packaging` | 26.3 | Apache-2.0 OR BSD-2-Clause | Version parsing |

> **MPL-2.0 note (`certifi`, `tqdm`):** MPL-2.0 is a weak file-level copyleft license compatible with distributing unmodified files alongside proprietary or open-source binaries, provided MPL notices are preserved.

### Models (Downloaded or Imported Separately — Not Bundled in the Installer)

- **`google/embeddinggemma-2`**: Distributed separately via Hugging Face or offline folder import; governed by the **Gemma Terms of Use** (gated repository requiring explicit user license acceptance). The installer does **not** bundle model weights.
- **Generation models** (Ollama, llama.cpp, MLX): Provided and managed independently by the user.

---

## 3. Bundled Rust Dependencies (`desktop/Cargo.toml`)

| Crate | Source / Pin | License |
| --- | --- | --- |
| `rune`, `rune-kit` | `github.com/anomalyco/rune` (`dev` rev `ab22de1474b682d497d7eb88720dc15e83a16ba3`) | Check upstream `anomalyco/rune` repository LICENSE before public release (pre-release `dev` snapshot) |
| `serde`, `serde_json` | crates.io | MIT OR Apache-2.0 |
| `base64` | crates.io | MIT OR Apache-2.0 |

---

## 4. Platform Packaging & Feasibility Notes

### macOS Apple Silicon vs. Intel (`x86_64-apple-darwin`)

- **macOS Apple Silicon (`aarch64-apple-darwin`):** Fully supported (`.app` and `.dmg`).
- **macOS Intel (`x86_64-apple-darwin`):** **Not built in CI.** PyTorch discontinued official prebuilt macOS `x86_64` wheels after `torch 2.2.2`, whereas `pyproject.toml` / `uv.lock` pins `torch==2.15.0` (which ships `arm64` wheels only on macOS) and `transformers==5.25.0`. Supporting Intel Macs would require either downgrading `torch` and `transformers` specifically for `x86_64-apple-darwin` or building PyTorch from source for Intel macOS.

### Linux & Windows CPU-Only PyTorch

- `pyproject.toml` explicitly maps `torch` on `sys_platform == 'linux' or sys_platform == 'win32'` to the official PyTorch CPU wheel index (`https://download.pytorch.org/whl/cpu`).
- `scripts/stage_python_backend.py` exports requirements from `uv.lock` excluding the `notebook` extra and installs CPU-only `torch` wheels on Linux and Windows, keeping bundle sizes manageable and avoiding CUDA driver dependencies.
