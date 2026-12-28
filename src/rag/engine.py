"""Index data/ and answer from retrieved chunks.

No generative model. The answer quotes retrieved text and shows cosine
similarity from DuckDB. ponytail: similarity is an exact scan
(ORDER BY array_cosine_similarity), fine for a few tens of thousands of
chunks. Upgrade path: an ANN index (FAISS or sqlite-vec) if the catalog
grows past that.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import uuid
import warnings
import tempfile
from collections.abc import Callable
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from threading import Event, RLock

import duckdb
from filelock import FileLock, Timeout

from src.rag.ranking import BM25, Decision, fuse, page_key, terms

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
INDEX_DIR = ROOT / "rag_index"
DB_PATH = INDEX_DIR / "catalog.duckdb"
MANIFEST_PATH = INDEX_DIR / "manifest.json"

EMBED_DIM = 768
_EMBED_EXAMPLE = "org/your-embedding-model"
# Asymmetric retrieval. Documents get the document prefix; questions get the QA prefix.
QUERY_PROMPT = "QuestionAnswering"
DOCUMENT_PROMPT = "Document"
EMBED_PREFIXES = {
    QUERY_PROMPT: "task: question answering | query: ",
    DOCUMENT_PROMPT: "title: none | text: ",
}
INDEX_SCHEMA = 1
CHUNKER_VERSION = 2
RENDER_VERSION = 1

# Long PDF sections still use the 1,400-character window in chunks.split_page.
# Dataset tables group by study_label instead of that row window.
TABLE_CHARS = 1100
TEXT_CHARS = 1200
# Cell tables are 2347 rows. Every other csv in this catalog is under 250.
DATASET_ROW_CUTOFF = 1000
MIN_PAGE_CHARS = 40
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
TOKEN_RE = re.compile(r"[A-Za-z0-9@][A-Za-z0-9@._:/+\-]{3,}")
NAME_RE = re.compile(r"\b[A-Z][A-Za-záéíóúñ]{2,}(?:\s+[A-Z][A-Za-záéíóúñ]{2,})+\b")
DOI_RE = re.compile(r"10\.\d{4,}/[A-Za-z0-9._()\-]+")

TABLE_SUFFIXES = {".csv", ".tsv", ".parquet", ".xlsx"}
TEXT_SUFFIXES = {".md", ".txt", ".json"}
_STOP = {
    "this",
    "that",
    "with",
    "from",
    "what",
    "which",
    "when",
    "where",
    "have",
    "para",
    "como",
    "donde",
    "sobre",
    "desde",
    "entre",
    "the",
    "and",
    "for",
    "are",
    "was",
    "were",
    "del",
    "los",
    "las",
    "una",
    "uno",
    "unos",
    "unas",
    "con",
    "por",
    "que",
    "cual",
    "segun",
    "tiene",
    "figura",
    "aparece",
    "articulo",
    "pdf",
    "csv",
    "data",
    "processed",
    "raw",
    "literature",
}

_SPANISH_HINTS = {
    "qué",
    "cuál",
    "cómo",
    "dónde",
    "artículo",
    "correo",
    "catálogo",
    "estudio",
    "ensayo",
    "tasa",
    "según",
    "tiene",
    "figura",
    "aparece",
    "registra",
}

_MODEL: tuple[str, tuple[object, object]] | None = None


@dataclass
class Chunk:
    chunk_id: str
    source_path: str
    modality: str
    locator: str
    chunk_text: str


@dataclass
class Hit:
    chunk_id: str
    source_path: str
    modality: str
    locator: str
    chunk_text: str
    similarity: float


@dataclass
class Answer:
    text: str
    hits: list[Hit]
    sufficient: bool
    language: str
    decision: Decision = Decision.ANSWER
    notice: str = ""
    shown_hits: list[Hit] | None = None


def rel_path(path: Path) -> str:
    return path.resolve().relative_to(ROOT).as_posix()


def make_chunk(source: str, modality: str, locator: str, body: str) -> Chunk:
    chunk_id = hashlib.sha1(f"{source}|{locator}".encode()).hexdigest()[:20]
    text = f"[{modality}] {source} | {locator}\n{body.strip()}"
    return Chunk(chunk_id, source, modality, locator, text)


def split_text(text: str, size: int, overlap: int) -> list[str]:
    from src.rag.chunks import split_text as _split_text

    return _split_text(text, size, overlap)


def windows_around(text: str, pattern: re.Pattern[str], radius: int = 280) -> list[str]:
    found: list[str] = []
    for match in pattern.finditer(text):
        start = max(0, match.start() - radius)
        end = min(len(text), match.end() + radius)
        snippet = text[start:end].strip()
        if snippet and snippet not in found:
            found.append(snippet)
    return found


def chunk_table(df: pd.DataFrame, source: str, modality: str) -> list[Chunk]:
    from src.rag.chunks import format_row, group_study_rows

    columns = [str(col) for col in df.columns]
    header = "columns: " + ", ".join(columns)
    dtypes = ", ".join(f"{col}:{df[col].dtype}" for col in df.columns)
    profile = (
        "profile computed with pandas at index time\n"
        f"path={source}\n"
        f"rows={len(df)}\n"
        f"{header}\n"
        f"dtypes={dtypes}"
    )
    chunks = [make_chunk(source, modality, "schema", profile)]
    if modality == "dataset" and "study_label" in df.columns:
        for locator, body in group_study_rows(df, source, modality):
            chunks.append(make_chunk(source, modality, locator, body))
        return chunks
    group: list[str] = []
    group_len = 0
    group_start = 1
    for pos, (_, row) in enumerate(df.iterrows(), start=1):
        line = format_row(columns, row, pos)
        if group and group_len + len(line) > TABLE_CHARS:
            locator = f"rows:{group_start}-{pos - 1}"
            body = header + "\n" + "\n".join(group)
            chunks.append(make_chunk(source, modality, locator, body))
            group = []
            group_len = 0
            group_start = pos
        group.append(line)
        group_len += len(line) + 1
    if group:
        locator = f"rows:{group_start}-{len(df)}"
        body = header + "\n" + "\n".join(group)
        chunks.append(make_chunk(source, modality, locator, body))
    return chunks


def chunk_pdf(path: Path, source: str) -> tuple[list[Chunk], list[dict[str, object]]]:
    import pymupdf
    from src.rag.chunks import layout_chunks

    empty_pages: list[dict[str, object]] = []
    chunks: list[Chunk] = []
    doc = pymupdf.open(path)
    try:
        for page_index, page in enumerate(doc):
            text = (page.get_text() or "").replace("\x00", " ")
            page_number = page_index + 1
            if len(text.strip()) < MIN_PAGE_CHARS:
                empty_pages.append(
                    {
                        "path": source,
                        "page": page_number,
                        "reason": "empty or no extractable text",
                    }
                )
                continue
            for locator, piece in layout_chunks(page.get_text("blocks"), page_number):
                chunks.append(make_chunk(source, "pdf", locator, piece))
            for contact_index, window in enumerate(windows_around(text, EMAIL_RE)):
                locator = f"page:{page_number}:contact:{contact_index}"
                chunks.append(make_chunk(source, "pdf", locator, window))
    finally:
        doc.close()
    return chunks, empty_pages


def chunk_json_records(text: str, source: str) -> list[Chunk] | None:
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, list) or not data or not all(isinstance(item, dict) for item in data):
        return None
    chunks: list[Chunk] = []
    for index, item in enumerate(data):
        body = json.dumps(item, ensure_ascii=False)
        chunks.append(make_chunk(source, "text", f"item:{index}", body))
    return chunks


def chunk_text_file(path: Path, source: str) -> list[Chunk]:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        records = chunk_json_records(text, source)
        if records is not None:
            return records
    lines = text.splitlines()
    chunks: list[Chunk] = []
    group: list[str] = []
    group_len = 0
    group_start = 1
    for line_number, line in enumerate(lines, start=1):
        if group and group_len + len(line) > TEXT_CHARS:
            locator = f"lines:{group_start}-{line_number - 1}"
            chunks.append(make_chunk(source, "text", locator, "\n".join(group)))
            group = []
            group_len = 0
            group_start = line_number
        group.append(line)
        group_len += len(line) + 1
    if group:
        locator = f"lines:{group_start}-{len(lines)}"
        chunks.append(make_chunk(source, "text", locator, "\n".join(group)))
    return [chunk for chunk in chunks if chunk.chunk_text.strip()]


def read_table(path: Path) -> pd.DataFrame:
    import pandas as pd

    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix == ".tsv":
        return pd.read_csv(path, sep="\t")
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix == ".xlsx":
        return pd.read_excel(path)
    raise ValueError(f"unsupported table suffix {suffix}")


def table_modality(frame: pd.DataFrame) -> str:
    if len(frame) >= DATASET_ROW_CUTOFF:
        return "dataset"
    return "table"


def iter_catalog_files(data_dir: Path) -> list[Path]:
    files = [path for path in data_dir.rglob("*") if path.is_file()]
    files.sort(key=lambda path: rel_path(path))
    return files


class IndexCancelled(RuntimeError):
    """Raised when an in-progress catalog build is cancelled before swap."""


def _check_cancel(cancel_event: Event | None) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise IndexCancelled("Catalog indexing cancelled.")


def collect_chunks(
    data_dir: Path,
    catalog_path: Path | None = None,
    *,
    source_files: dict[str, Path] | None = None,
    cancel_event: Event | None = None,
    progress_cb: Callable[[str, str, int, int], None] | None = None,
    skip_errors: bool = False,
) -> tuple[list[Chunk], list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    if catalog_path is None:
        catalog_path = ROOT / "data/processed/literature_catalog.csv"
    else:
        catalog_path = Path(catalog_path)
    from src.rag.chunks import skipped_as_out_of_scope

    chunks: list[Chunk] = []
    indexed: list[dict[str, object]] = []
    skipped: list[dict[str, object]] = []
    empty_pages: list[dict[str, object]] = []
    if source_files is not None:
        items = [(source, Path(path)) for source, path in sorted(source_files.items())]
    else:
        items = [(rel_path(path), path) for path in iter_catalog_files(data_dir)]
    total_files = len(items)
    for file_idx, (source, path) in enumerate(items, start=1):
        _check_cancel(cancel_event)
        if progress_cb is not None:
            progress_cb("extract", path.name, file_idx - 1, total_files)
        if path.name == ".DS_Store" or path.name.startswith("."):
            skipped.append({"path": source, "reason": "system file, not catalog content"})
            continue
        suffix = path.suffix.lower()
        try:
            if suffix == ".pdf":
                if source_files is None and skipped_as_out_of_scope(path.name, catalog_path):
                    skipped.append({"path": source, "reason": "out of scope"})
                    continue
                file_chunks, empty = chunk_pdf(path, source)
                empty_pages.extend(empty)
                if not file_chunks:
                    skipped.append(
                        {
                            "path": source,
                            "reason": "no extractable text (scanned or empty)",
                        }
                    )
                    continue
                modality = "pdf"
            elif suffix in TABLE_SUFFIXES:
                frame = read_table(path)
                modality = table_modality(frame)
                file_chunks = chunk_table(frame, source, modality)
            elif suffix in TEXT_SUFFIXES:
                file_chunks = chunk_text_file(path, source)
                modality = "text"
                if not file_chunks:
                    skipped.append({"path": source, "reason": "empty text file"})
                    continue
            else:
                skipped.append({"path": source, "reason": f"unsupported suffix {suffix or '(none)'}"})
                continue
        except Exception as exc:
            if skip_errors:
                skipped.append({"path": source, "reason": str(exc), "error": True})
                continue
            raise RuntimeError(f"Could not index {source}: {exc}") from exc
        chunks.extend(file_chunks)
        indexed.append(
            {
                "path": source,
                "modality": modality,
                "chunks": len(file_chunks),
                "bytes": path.stat().st_size,
            }
        )
        print(f"indexed {source} modality={modality} chunks={len(file_chunks)}")
        if progress_cb is not None:
            progress_cb("extract", path.name, file_idx, total_files)
    return chunks, indexed, skipped, empty_pages


def embedding_model() -> str:
    chosen = os.environ.get("RAG_EMBED_MODEL", "").strip()
    if not chosen:
        raise RuntimeError(
            "Set RAG_EMBED_MODEL to a text embedding id, "
            f"for example {_EMBED_EXAMPLE}."
        )
    return chosen


def _digest(value: object) -> str:
    canonical = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode()).hexdigest()


def _file_hash(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


@lru_cache(maxsize=8)
def _local_revision(files: tuple[tuple[Path, int, int, int], ...]) -> str:
    return _digest([(path.name, _file_hash(path)) for path, *_ in files])


@dataclass(frozen=True)
class Embedder:
    revision: str
    path: Path

    @property
    def key(self) -> str:
        return _digest([self.revision, EMBED_DIM, EMBED_PREFIXES,
                        "text-fp32-mask-mean-l2-v1", _EMBED_MAX_TOKENS, _EMBED_CLIP_CHARS])


def embedding_identity(*, revision: str | None = None, download: bool = False) -> Embedder:
    model = embedding_model()
    path = Path(model).expanduser()
    if path.is_dir():
        # Only model/config/tokenizer artifacts influence the embedding identity.
        files = sorted(file for file in path.iterdir()
                       if file.is_file() and file.suffix in {".bin", ".json", ".model", ".safetensors",
                                                            ".txt", ".tiktoken", ".vocab"})
        fingerprints = []
        for file in files:
            stat = file.stat()
            fingerprints.append((file, stat.st_ino, stat.st_size, stat.st_mtime_ns))
        if not fingerprints:
            raise RuntimeError("The local embedding directory has no model artifacts.")
        return Embedder("local:" + _local_revision(tuple(fingerprints)), path)

    from huggingface_hub import snapshot_download

    commit = revision.removeprefix("hub:") if revision and revision.startswith("hub:") else None
    try:
        try:
            snapshot = snapshot_download(model, revision=commit, local_files_only=True)
        except (OSError, ValueError):
            if not download:
                raise
            snapshot = snapshot_download(model, revision=commit)
    except (OSError, ValueError):
        raise RuntimeError("Embedding snapshot unavailable. Cache the configured model "
                           "with Hub access, or rebuild with an available model.") from None
    path = Path(snapshot)
    if not re.fullmatch(r"[0-9a-f]{40}", path.name):
        raise RuntimeError("Embedding model must resolve to an immutable Hub revision.")
    return Embedder("hub:" + path.name, path)


def get_model(identity: Embedder | None = None) -> tuple[object, object]:
    identity = identity or embedding_identity()
    global _MODEL
    if _MODEL is None or _MODEL[0] != identity.key:
        import torch
        from transformers import AutoConfig, AutoModel, AutoTokenizer

        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        path = str(identity.path)
        # Text tower only, float32, CPU. float16 returns NaNs. The
        # sentence-transformers loader also pulls the video processor.
        config = AutoConfig.from_pretrained(
            path,
            vision_config=None,
            audio_config=None,
            local_files_only=True,
        )
        model = AutoModel.from_pretrained(
            path,
            config=config,
            torch_dtype=torch.float32,
            local_files_only=True,
        )
        model.eval()
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        _MODEL = (identity.key, (model, tokenizer))
    return _MODEL[1]


_EMBED_MAX_TOKENS = 8192
# A study-sized cell dump is hundreds of thousands of characters. The model
# keeps 8192 tokens, so a prefix that already fills that window is the same vector.
_EMBED_CLIP_CHARS = 32768
_QUERY_CACHE_LIMIT = 128
_QUERY_MEMORY: dict[tuple[str, str, str], list[float]] = {}
_QUERY_MEMORY_LOCK = RLock()
_QUERY_CACHE_VERSION = 1


def group_embed_indexes(
    lengths: list[int],
    *,
    short_limit: int = 32,
    long_limit: int = 4,
    solo_over: int = 12000,
) -> list[list[int]]:
    """Group rows so a long study dump does not pad short rows out to 8192 tokens."""
    longs = [index for index, length in enumerate(lengths) if length > solo_over]
    shorts = [index for index, length in enumerate(lengths) if length <= solo_over]
    shorts.sort(key=lambda index: (lengths[index], index))
    groups = [longs[start : start + long_limit] for start in range(0, len(longs), long_limit)]
    current: list[int] = []
    for index in shorts:
        if not current:
            current.append(index)
            continue
        base = lengths[current[0]]
        if len(current) >= short_limit or lengths[index] > max(base, 1) * 4:
            groups.append(current)
            current = [index]
        else:
            current.append(index)
    if current:
        groups.append(current)
    return groups


def _token_count(tokenizer: object, text: str) -> int:
    ids = tokenizer(text, add_special_tokens=True, truncation=False)["input_ids"]
    if ids and isinstance(ids[0], list):
        return len(ids[0])
    return len(ids)


def _clip_embed_input(tokenizer: object, raw: str) -> str:
    if len(raw) <= _EMBED_CLIP_CHARS:
        return raw
    cap = _EMBED_CLIP_CHARS
    while cap < len(raw):
        if _token_count(tokenizer, raw[:cap]) >= _EMBED_MAX_TOKENS:
            return raw[:cap]
        cap *= 2
    return raw


def _embed_prepared(model: object, tokenizer: object, raws: list[str], torch: object) -> list[list[float]]:
    encoded = tokenizer(
        raws,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=_EMBED_MAX_TOKENS,
    )
    with torch.no_grad():
        hidden = model(**encoded).last_hidden_state
    mask = encoded["attention_mask"].unsqueeze(-1).to(hidden.dtype)
    pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
    pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
    if pooled.shape[1] != EMBED_DIM:
        raise RuntimeError(f"expected {EMBED_DIM} dimensions, got {pooled.shape[1]}")
    return pooled.cpu().tolist()


def embed_texts(
    texts: list[str],
    *,
    prompt_name: str,
    identity: Embedder | None = None,
    cancel_event: Event | None = None,
    progress_cb: Callable[[str, str, int, int], None] | None = None,
) -> list[list[float]]:
    import torch

    if not texts:
        return []
    _check_cancel(cancel_event)
    model, tokenizer = get_model(identity)
    prefix = EMBED_PREFIXES[prompt_name]
    groups = group_embed_indexes([len(text) for text in texts])
    rows: list[list[float] | None] = [None] * len(texts)
    done = 0
    for group in groups:
        _check_cancel(cancel_event)
        raws = [_clip_embed_input(tokenizer, prefix + texts[index]) for index in group]
        vectors = _embed_prepared(model, tokenizer, raws, torch)
        for index, vector in zip(group, vectors):
            rows[index] = vector
        done += len(group)
        if progress_cb is not None:
            progress_cb("embed", f"{done}/{len(texts)} chunks", done, len(texts))
        if len(texts) > 16 and (done == len(texts) or done // 160 != (done - len(group)) // 160):
            print(f"embedded {done}/{len(texts)}", flush=True)
    return rows  # type: ignore[return-value]


def passage_support(sentence: str, sources: list[str], *,
                    identity: Embedder | None = None) -> list[float]:
    """Best cosine between the sentence and any one- or two-sentence window of each source."""
    identity = identity or embedding_identity()
    query, = embed_texts([sentence], prompt_name=QUERY_PROMPT, identity=identity)
    return [max((sum(a * b for a, b in zip(query, window))
                 for window in _window_vectors(identity, source)),
                default=-1.0) for source in sources]


@lru_cache(maxsize=32)
def _window_vectors(identity: Embedder, source: str) -> list[list[float]]:
    from src.rag.draft import _sentences

    parts = _sentences(source)
    windows = parts + [f"{a} {b}" for a, b in zip(parts, parts[1:])]
    # Batches of 16 keep embed_texts from printing progress into the chat.
    return [vector for start in range(0, len(windows), 16)
            for vector in embed_texts(windows[start:start + 16], prompt_name=DOCUMENT_PROMPT,
                                      identity=identity)]


def _query_cache_path() -> Path:
    return INDEX_DIR / "query_cache.json"


def _pack_vector(vector: list[float]) -> str:
    import base64
    import struct

    return base64.b64encode(struct.pack(f"<{len(vector)}f", *vector)).decode("ascii")


def _unpack_vector(payload: str) -> list[float] | None:
    import base64
    import struct

    try:
        raw = base64.b64decode(payload, validate=True)
        count = len(raw) // 4
        if count * 4 != len(raw) or count != EMBED_DIM:
            return None
        vector = list(struct.unpack(f"<{count}f", raw))
        return vector if any(vector) and all(map(math.isfinite, vector)) else None
    except (ValueError, struct.error):
        return None


def _read_cache_payload(path: Path, key: str) -> dict[str, str] | None:
    """None protects a newer format. Other failures are disposable cache misses."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return {}
    if not isinstance(payload, dict):
        return {}
    version = payload.get("version")
    if isinstance(version, int) and version > _QUERY_CACHE_VERSION:
        return None
    items = payload.get("items")
    if version != _QUERY_CACHE_VERSION or payload.get("embedding_key") != key or not isinstance(items, dict):
        return {}
    if len(items) > _QUERY_CACHE_LIMIT:
        return {}
    return {digest: packed for digest, packed in items.items()
            if re.fullmatch(r"[0-9a-f]{64}", digest) and isinstance(packed, str)}


def _read_query_cache(path: Path, key: str | None = None) -> dict[str, list[float]]:
    return {digest: vector for digest, packed in
            (_read_cache_payload(path, key or embedding_identity().key) or {}).items()
            if (vector := _unpack_vector(packed)) is not None}


def _write_query_cache(path: Path, items: dict[str, str], key: str) -> None:
    payload = {"version": _QUERY_CACHE_VERSION, "embedding_key": key, "items": items}
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        temporary = Path(tmp) / path.name
        temporary.write_text(json.dumps(payload), encoding="utf-8")
        temporary.replace(path)


def cached_query_vector(question: str, path: Path | None = None, *, identity: Embedder | None = None) -> list[float]:
    """Cache only the vector for the exact search text and embedding identity."""
    path = path or _query_cache_path()
    identity = identity or embedding_identity()
    key = identity.key
    digest = hashlib.sha256(question.encode()).hexdigest()
    memory_key = (str(path.resolve()), key, digest)
    with _QUERY_MEMORY_LOCK:
        cached = _QUERY_MEMORY.get(memory_key)
    if cached is not None:
        return cached
    payload = _read_cache_payload(path, key)
    vector = _unpack_vector((payload or {}).get(digest, ""))
    if vector is None:
        vector = embed_texts([question], prompt_name=QUERY_PROMPT, identity=identity)[0]
        packed = _pack_vector(vector)
        if _unpack_vector(packed) is None:
            raise RuntimeError("Embedding produced a zero or invalid query vector.")
        if payload is not None:
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                with FileLock(path.with_suffix(".write.lock"), timeout=0.15):
                    latest = _read_cache_payload(path, key)
                    if latest is not None:
                        latest = {d: v for d, v in latest.items() if _unpack_vector(v) is not None}
                        latest.pop(digest, None)
                        latest[digest] = packed
                        while len(latest) > _QUERY_CACHE_LIMIT:
                            del latest[next(iter(latest))]
                        _write_query_cache(path, latest, key)
            except (OSError, Timeout):
                pass
    with _QUERY_MEMORY_LOCK:
        _QUERY_MEMORY[memory_key] = vector
        while len(_QUERY_MEMORY) > _QUERY_CACHE_LIMIT:
            del _QUERY_MEMORY[next(iter(_QUERY_MEMORY))]
    return vector


@dataclass
class _Snapshot:
    key: tuple[Path, int, int]
    db: duckdb.DuckDBPyConnection | None = None
    lexicon: BM25 | None = None
    readers: int = 0


_snapshot: _Snapshot | None = None
_snapshot_lock = RLock()


def _close_snapshot() -> None:
    global _snapshot
    with _snapshot_lock:
        if _snapshot and _snapshot.readers:
            return
        if _snapshot and _snapshot.db is not None:
            _snapshot.db.close()
        _snapshot = None


@dataclass
class CatalogRead:
    db: duckdb.DuckDBPyConnection | None = None
    snapshot: _Snapshot | None = None
    manifest: dict | None = None
    identity: Embedder | None = None

    def open(self) -> duckdb.DuckDBPyConnection:
        if self.db is None:
            with _snapshot_lock:
                self.db = connect(read_only=True)
                self.snapshot = _snapshot
                if self.snapshot:
                    self.snapshot.readers += 1
        return self.db

    def close(self) -> None:
        if self.db is not None:
            with _snapshot_lock:
                self.db.close()
                if self.snapshot:
                    self.snapshot.readers -= 1


_pinned: ContextVar[CatalogRead | None] = ContextVar("catalog_read", default=None)


@contextmanager
def catalog_read():
    """Pin a lazy reader across searches, neighborhood reads and image selection."""
    current = _pinned.get()
    if current is not None:
        yield current
        return
    read = CatalogRead()
    token = _pinned.set(read)
    try:
        yield read
    finally:
        _pinned.reset(token)
        read.close()


@contextmanager
def read_cursor():
    current = _pinned.get()
    if current is not None:
        yield current.open()
    else:
        with connect(read_only=True) as cursor:
            yield cursor


class IndexDamaged(RuntimeError):
    def __init__(self):
        super().__init__(f"Unreadable catalog preserved at {DB_PATH}. "
                         "Rebuild with python -m src.rag index --data <verified-scope>.")


def _open_catalog():
    try:
        return duckdb.connect(str(DB_PATH), read_only=True)
    except duckdb.Error as exc:
        if "lock" in str(exc).lower() or "permission" in str(exc).lower():
            raise RuntimeError("Cannot access the catalog database. Close conflicting readers "
                               "or check permissions, then retry.") from None
        _close_snapshot()
        raise IndexDamaged() from None


def connect(read_only: bool = False) -> duckdb.DuckDBPyConnection:
    """Give each read a disposable cursor on the current published snapshot."""
    global _snapshot
    if not read_only:
        _close_snapshot()
        DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        return duckdb.connect(str(DB_PATH))
    with _snapshot_lock:
        stat = DB_PATH.stat()
        key = (DB_PATH, stat.st_ino, stat.st_mtime_ns)
        if _snapshot is None or _snapshot.key != key:
            if _snapshot and _snapshot.readers:
                raise RuntimeError("Catalog changed during an active read. Retry shortly.")
            _close_snapshot()
            _snapshot = _Snapshot(key)
        if os.name == "nt":  # An open file could prevent replacement by another process.
            return _open_catalog()
        if _snapshot.db is None:
            opened = _open_catalog()
            stat = DB_PATH.stat()
            if key != (DB_PATH, stat.st_ino, stat.st_mtime_ns):
                opened.close()
                _close_snapshot()
                raise RuntimeError("Catalog changed while opening. Retry the question.")
            _snapshot.db = opened
        return _snapshot.db.cursor()


def file_chunks(
    source_path: str,
    *,
    allowed_sources: frozenset[str] | None = None,
) -> list[Hit]:
    """Full stored text for one source. Similarity is 0. No embedding lookup."""
    if allowed_sources is not None and source_path not in allowed_sources:
        return []
    with read_cursor() as con:
        rows = con.execute(
            """
            SELECT chunk_id, source_path, modality, locator, chunk_text
            FROM chunks
            WHERE source_path = ?
            """,
            [source_path],
        ).fetchall()
    return [
        Hit(
            chunk_id=str(row[0]),
            source_path=str(row[1]),
            modality=str(row[2]),
            locator=str(row[3]),
            chunk_text=str(row[4]),
            similarity=0.0,
        )
        for row in rows
    ]


def stored_chunk_count() -> int:
    if not DB_PATH.exists():
        return 0
    con = connect(read_only=True)
    try:
        tables = {row[0] for row in con.execute("SHOW TABLES").fetchall()}
        if "chunks" not in tables:
            return 0
        return int(con.execute("SELECT count(*) FROM chunks").fetchone()[0])
    finally:
        con.close()


def _snapshot_id(manifest: dict) -> str:
    return _digest({key: manifest[key] for key in (
        "data_dir", "inputs", "embedding_key", "chunker_version", "render_version",
    )})


def require_current_index(manifest: dict) -> Embedder:
    scope = manifest.get("data_dir")
    command = f"Run: python -m src.rag index --data {scope or '<catalog-directory>'}"
    name, dim = manifest.get("model_name"), manifest.get("embedding_dim")
    expected = embedding_model()
    if name != expected or dim != EMBED_DIM:
        raise RuntimeError(f"Index was built with {name} ({dim} dimensions). {command}")
    version = manifest.get("schema_version")
    if version is None:
        raise RuntimeError(f"Index is missing an embedding identity. {command}")
    if version != INDEX_SCHEMA:
        raise RuntimeError("Unsupported catalog schema. Use a compatible catalog version.")
    if (manifest.get("chunker_version") != CHUNKER_VERSION or
            manifest.get("render_version") != RENDER_VERSION):
        raise RuntimeError(f"Index pipeline changed. {command}")
    inputs = manifest.get("inputs")
    revision = manifest.get("embedding_revision")
    count = manifest.get("chunk_count")
    if (not isinstance(scope, str) or not scope or not isinstance(inputs, dict)
            or not isinstance(revision, str) or not isinstance(count, int) or count <= 0
            or not isinstance(manifest.get("embedding_key"), str)
            or not all(isinstance(path, str) and isinstance(digest, str) and
                       re.fullmatch(r"[0-9a-f]{64}", digest) for path, digest in inputs.items())
            or manifest.get("snapshot_id") != _snapshot_id(manifest)):
        raise RuntimeError(f"Index metadata is inconsistent. {command}")
    identity = embedding_identity(revision=revision)
    if identity.revision != revision or identity.key != manifest["embedding_key"]:
        raise RuntimeError(f"Index embedding identity changed. {command}")
    return identity


def input_fingerprints(
    data_dir: Path,
    *,
    source_files: dict[str, Path] | None = None,
) -> dict[str, str]:
    if source_files is not None:
        return {
            source: _file_hash(Path(path))
            for source, path in sorted(source_files.items())
            if Path(path).is_file()
        }
    paths = iter_catalog_files(data_dir)
    scope = ROOT / "data/processed/literature_catalog.csv"
    if scope.is_file() and scope not in paths:
        paths.append(scope)
    hashes = {}
    for path in paths:
        hashes[rel_path(path)] = _file_hash(path)
    return hashes


def read_manifest(con=None) -> dict:
    """Metadata lives in the same snapshot as the vectors."""
    if con is None:
        with connect(read_only=True) as db:
            return read_manifest(db)
    try:
        rows = con.execute("SELECT payload FROM catalog_metadata").fetchall()
        if len(rows) == 1:
            payload = json.loads(rows[0][0])
            if isinstance(payload, dict):
                return payload
    except (duckdb.Error, ValueError, TypeError):
        pass
    raise IndexDamaged()


def _sync_directory(path: Path) -> None:
    if os.name == "nt":
        return
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _validate_staged(path: Path, manifest: dict) -> None:
    with duckdb.connect(str(path), read_only=True) as db:
        if read_manifest(db) != manifest:
            raise RuntimeError("Staged catalog metadata differs from the build.")
        db.execute("SELECT chunk_id, source_path, modality, locator, chunk_text FROM chunks LIMIT 1").fetchone()
        count, invalid = db.execute(f"""
            SELECT count(*), count(*) FILTER (
                WHERE embedding IS NULL
                   OR array_length(embedding) <> {EMBED_DIM}
                   OR list_count(list_filter(embedding, lambda v: v IS NULL OR NOT isfinite(v) OR abs(v) > 3.4e38)) > 0
                   OR NOT COALESCE(array_cosine_similarity(embedding, embedding) BETWEEN 0.99 AND 1.01, FALSE)
            ) FROM chunks
        """).fetchone()
        if count != manifest["chunk_count"] or count <= 0 or invalid:
            raise RuntimeError("Staged catalog failed its vector integrity check.")
        db.execute("SELECT source_path, page, length(hex(jpeg)), image_area, chars FROM page_images LIMIT 1").fetchone()
        missing_pdf_pages = db.execute(r"""
            SELECT count(*) FROM (
                SELECT DISTINCT source_path, CAST(regexp_extract(locator, '^p\.\s*(\d+)', 1) AS INTEGER) AS page
                FROM chunks
                WHERE modality = 'pdf' AND regexp_matches(locator, '^p\.\s*(\d+)')
                EXCEPT
                SELECT source_path, page FROM page_images
                WHERE jpeg IS NOT NULL AND octet_length(jpeg) > 0
            )
        """).fetchone()[0]
        if missing_pdf_pages:
            raise RuntimeError("Staged catalog is missing PDF page images.")


def _preserve_damaged() -> None:
    target = DB_PATH.parent / f"{DB_PATH.name}.recovery-{uuid.uuid4().hex}"
    target.mkdir(mode=0o700)
    wal = DB_PATH.with_suffix(DB_PATH.suffix + ".wal")
    for path in (DB_PATH, wal):
        if path.is_file():
            saved = target / path.name
            shutil.copyfile(path, saved)
            with saved.open("r+b") as file:
                os.fsync(file.fileno())
    _sync_directory(target)
    _sync_directory(target.parent)
    wal.unlink(missing_ok=True)


def _can_reuse_vectors(manifest: dict | None, identity: Embedder) -> bool:
    return (
        manifest is not None
        and manifest.get("schema_version") == INDEX_SCHEMA
        and manifest.get("model_name") == embedding_model()
        and manifest.get("embedding_dim") == EMBED_DIM
        and manifest.get("embedding_key") == identity.key
        and manifest.get("embedding_revision") == identity.revision
    )


def _load_reusable_vectors(manifest: dict | None, identity: Embedder) -> dict[str, list[float]]:
    if not DB_PATH.exists() or not _can_reuse_vectors(manifest, identity):
        return {}
    try:
        with duckdb.connect(str(DB_PATH), read_only=True) as db:
            rows = db.execute(f"""
                SELECT chunk_text, embedding FROM chunks
                WHERE array_length(embedding) = {EMBED_DIM}
                  AND list_count(list_filter(embedding, lambda v: v IS NULL OR NOT isfinite(v))) = 0
                  AND array_cosine_similarity(embedding, embedding) BETWEEN 0.99 AND 1.01
            """).fetchall()
    except (duckdb.Error, ValueError, TypeError):
        return {}
    reusable: dict[str, list[float]] = {}
    for text, vector in rows:
        if not isinstance(text, str):
            continue
        values = [float(v) for v in vector]
        if len(values) == EMBED_DIM and all(math.isfinite(v) and abs(v) <= 3.4e38 for v in values):
            reusable[text] = values
    return reusable


def _is_catalog_current(manifest: dict, data_dir: Path, inputs: dict[str, str]) -> bool:
    expected_model = embedding_model()
    expected_dir = rel_path(data_dir)
    try:
        count = manifest.get("chunk_count")
        if not (
            manifest.get("schema_version") == INDEX_SCHEMA
            and manifest.get("model_name") == expected_model
            and manifest.get("embedding_dim") == EMBED_DIM
            and manifest.get("chunker_version") == CHUNKER_VERSION
            and manifest.get("render_version") == RENDER_VERSION
            and manifest.get("data_dir") == expected_dir
            and manifest.get("layout") == "blocks"
            and manifest.get("page_images")
            and isinstance(count, int)
            and not isinstance(count, bool)
            and count > 0
            and manifest.get("snapshot_id") == _snapshot_id(manifest)
            and manifest.get("inputs") == inputs
        ):
            return False
        _validate_staged(DB_PATH, manifest)
    except (RuntimeError, duckdb.Error, ValueError, TypeError, KeyError):
        return False
    identity = embedding_identity(download=True)
    return (
        manifest.get("embedding_key") == identity.key
        and manifest.get("embedding_revision") == identity.revision
    )


def index_catalog(
    rebuild: bool = True,
    data_dir: Path | None = None,
    *,
    force: bool = False,
    source_files: dict[str, Path] | None = None,
    cancel_event: Event | None = None,
    progress_cb: Callable[[str, str, int, int], None] | None = None,
    skip_errors: bool = False,
) -> dict[str, object]:
    if force and not rebuild:
        raise ValueError("force=True requires rebuild=True.")
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    try:
        with FileLock(DB_PATH.parent / ".publish.lock", timeout=5):
            return _index_catalog(
                rebuild,
                data_dir,
                force=force,
                source_files=source_files,
                cancel_event=cancel_event,
                progress_cb=progress_cb,
                skip_errors=skip_errors,
            )
    except Timeout:
        raise RuntimeError("Another catalog build is in progress. Retry when it finishes.") from None


def _index_catalog(
    rebuild: bool,
    data_dir: Path | None,
    *,
    force: bool = False,
    source_files: dict[str, Path] | None = None,
    cancel_event: Event | None = None,
    progress_cb: Callable[[str, str, int, int], None] | None = None,
    skip_errors: bool = False,
) -> dict[str, object]:
    _check_cancel(cancel_event)
    damaged = False
    manifest = None
    if DB_PATH.exists():
        try:
            manifest = read_manifest()
        except IndexDamaged:
            if (data_dir is None and source_files is None) or not rebuild:
                raise
            damaged = True
    if manifest is not None and manifest.get("schema_version", 0) not in (0, INDEX_SCHEMA):
        raise RuntimeError("Unsupported catalog schema. Use a compatible catalog version.")
    if not rebuild and manifest is not None:
        require_current_index(manifest)
    data_dir = data_dir or (
        ROOT / manifest["data_dir"]
        if manifest and isinstance(manifest.get("data_dir"), str) and manifest["data_dir"]
        else DATA_DIR
    )
    inputs = (
        input_fingerprints(data_dir, source_files=source_files)
        if source_files is not None
        else input_fingerprints(data_dir)
    )
    if not force and manifest is not None and _is_catalog_current(manifest, data_dir, inputs):
        print(f"catalog up to date: reused {manifest['chunk_count']}, computed 0")
        return manifest
    collect_kwargs: dict[str, object] = {}
    if source_files is not None:
        collect_kwargs["source_files"] = source_files
    if cancel_event is not None:
        collect_kwargs["cancel_event"] = cancel_event
    if progress_cb is not None:
        collect_kwargs["progress_cb"] = progress_cb
    if skip_errors:
        collect_kwargs["skip_errors"] = True
    chunks, indexed, skipped, empty_pages = collect_chunks(data_dir, **collect_kwargs)  # type: ignore[arg-type]
    if not chunks:
        raise RuntimeError(f"no chunks produced from {data_dir}")
    _check_cancel(cancel_event)
    identity = embedding_identity(download=True)
    reusable = {} if (force or damaged) else _load_reusable_vectors(manifest, identity)
    missing_texts = list(dict.fromkeys(
        chunk.chunk_text for chunk in chunks if chunk.chunk_text not in reusable
    ))
    reused_count = sum(1 for chunk in chunks if chunk.chunk_text in reusable)
    computed_count = len(missing_texts)
    print(f"embeddings: reused {reused_count}, computed {computed_count} with {embedding_model()}")
    if missing_texts:
        _check_cancel(cancel_event)
        if cancel_event is not None or progress_cb is not None:
            computed_vectors = embed_texts(
                missing_texts,
                prompt_name=DOCUMENT_PROMPT,
                identity=identity,
                cancel_event=cancel_event,
                progress_cb=progress_cb,
            )
        else:
            computed_vectors = embed_texts(
                missing_texts,
                prompt_name=DOCUMENT_PROMPT,
                identity=identity,
            )
        if len(computed_vectors) != len(missing_texts):
            raise ValueError(
                f"embed_texts returned {len(computed_vectors)} vectors for {len(missing_texts)} chunks"
            )
        reusable.update(zip(missing_texts, computed_vectors, strict=True))
    _check_cancel(cancel_event)
    vectors = [reusable[chunk.chunk_text] for chunk in chunks]
    counts: dict[str, int] = {}
    for item in indexed:
        modality = str(item["modality"])
        counts[modality] = counts.get(modality, 0) + 1
    manifest: dict[str, object] = {
        "schema_version": INDEX_SCHEMA,
        "embedding_key": identity.key,
        "embedding_revision": identity.revision,
        "chunker_version": CHUNKER_VERSION,
        "render_version": RENDER_VERSION,
        "model_name": embedding_model(),
        "embedding_dim": EMBED_DIM,
        "similarity": "array_cosine_similarity",
        "vector_db": "duckdb",
        "vector_db_path": DB_PATH.relative_to(ROOT).as_posix(),
        "chunk_count": len(chunks),
        "counts_by_modality": counts,
        "files_indexed": indexed,
        "files_skipped": skipped,
        "empty_pdf_pages": empty_pages,
        "data_dir": rel_path(data_dir),
        "inputs": inputs,
        "layout": "blocks",
        "page_images": True,
    }
    manifest["snapshot_id"] = _snapshot_id(manifest)
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=DB_PATH.parent) as tmp:
        staged = Path(tmp) / DB_PATH.name
        payload = json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
        if progress_cb is not None:
            progress_cb("publish", "Writing staged database", 0, 1)
        _build_database(staged, chunks, vectors, payload, source_files=source_files)
        _validate_staged(staged, manifest)
        with staged.open("r+b") as file:
            os.fsync(file.fileno())
        _check_cancel(cancel_event)
        current_inputs = (
            input_fingerprints(data_dir, source_files=source_files)
            if source_files is not None
            else input_fingerprints(data_dir)
        )
        if current_inputs != inputs:
            raise RuntimeError("Catalog inputs changed during indexing. Retry the build.")
        _close_snapshot()
        if damaged:
            _preserve_damaged()
        try:
            staged.replace(DB_PATH)
        except OSError:
            raise RuntimeError("Could not replace the catalog. Close active readers and retry "
                               "python -m src.rag index with the same --data scope.") from None
        try:
            _sync_directory(DB_PATH.parent)
        except OSError:
            warnings.warn("Catalog published, but its directory could not be synced.", stacklevel=2)
        try:
            mirror = Path(tmp) / MANIFEST_PATH.name
            mirror.write_text(payload, encoding="utf-8")
            mirror.replace(MANIFEST_PATH)
        except OSError:
            warnings.warn("Catalog published, but the inspection mirror could not be updated.", stacklevel=2)
    print(f"wrote {manifest['vector_db_path']} chunks={len(chunks)}")
    if progress_cb is not None:
        progress_cb("done", "Catalog published", 1, 1)
    return manifest


def _build_database(
    path: Path,
    chunks: list[Chunk],
    vectors: list[list[float]],
    payload: str,
    *,
    source_files: dict[str, Path] | None = None,
) -> None:
    from src.rag.images import index_pages

    with duckdb.connect(str(path)) as con:
        index_pages(
            con,
            ROOT,
            {chunk.source_path for chunk in chunks if chunk.modality == "pdf"},
            source_files=source_files,
        )
        con.execute("CREATE TABLE catalog_metadata AS SELECT ? AS payload", [payload])
        con.execute(
            f"""
            CREATE TABLE chunks (
                chunk_id VARCHAR PRIMARY KEY,
                source_path VARCHAR NOT NULL,
                modality VARCHAR NOT NULL,
                locator VARCHAR NOT NULL,
                chunk_text VARCHAR NOT NULL,
                embedding FLOAT[{EMBED_DIM}] NOT NULL
            )
            """
        )
        rows = [
            (
                chunk.chunk_id,
                chunk.source_path,
                chunk.modality,
                chunk.locator,
                chunk.chunk_text,
                vector,
            )
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]
        con.executemany("INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?)", rows)


def content_tokens(question: str) -> list[str]:
    tokens: list[str] = []
    seen: set[str] = set()
    for token in TOKEN_RE.findall(question):
        key = token.lower()
        if key in _STOP or key in seen:
            continue
        seen.add(key)
        tokens.append(token)
    return tokens


def is_rare(token: str) -> bool:
    if any(char in token for char in "@/_"):
        return True
    has_digit = any(char.isdigit() for char in token)
    has_alpha = any(char.isalpha() for char in token)
    if has_digit and has_alpha:
        return True
    if has_digit and not has_alpha and len(token) >= 6:
        return True
    return False


def query_needles(question: str) -> tuple[list[str], bool]:
    """Return AND-needles plus whether to also look for an email.

    A filename in the question sits in every chunk header of that file, so OR
    with the filename drowns a row id. Digit ids are required together with at
    most one filename token.
    """
    rare = [token for token in content_tokens(question) if is_rare(token)]
    digit_ids = [token for token in rare if any(char.isdigit() for char in token)]
    digit_ids.sort(key=len, reverse=True)
    file_tokens = [token for token in rare if token not in digit_ids and "." in token]
    required: list[str] = []
    if digit_ids:
        required.append(digit_ids[0])
    if file_tokens:
        required.append(file_tokens[0])
    elif not required:
        underscored = [token for token in rare if "_" in token]
        if underscored:
            required.append(max(underscored, key=len))
    lowered = question.lower()
    wants_email = any(
        word in lowered for word in ("correo", "email", "correspondence", "correspondencia")
    )
    return required, wants_email


def is_spanish(question: str) -> bool:
    if any(char in question for char in "¿¡ñáéíóú"):
        return True
    words = set(re.findall(r"[a-záéíóúñ]+", question.lower()))
    return bool(words & _SPANISH_HINTS)


def hits_from_rows(rows: list[tuple[object, ...]]) -> list[Hit]:
    hits: list[Hit] = []
    for row in rows:
        hits.append(
            Hit(
                chunk_id=str(row[0]),
                source_path=str(row[1]),
                modality=str(row[2]),
                locator=str(row[3]),
                chunk_text=str(row[4]),
                similarity=float(row[5]),
            )
        )
    return hits


def semantic_hits(
    con: duckdb.DuckDBPyConnection,
    vector: list[float],
    limit: int,
    *,
    allowed_sources: frozenset[str] | None = None,
) -> list[Hit]:
    if allowed_sources is not None:
        if not allowed_sources:
            return []
        rows = con.execute(
            f"""
            SELECT chunk_id, source_path, modality, locator, chunk_text,
                   array_cosine_similarity(embedding, ?::FLOAT[{EMBED_DIM}]) AS similarity
            FROM chunks
            WHERE source_path IN (SELECT unnest(?))
            ORDER BY similarity DESC, chunk_id
            LIMIT ?
            """,
            [vector, sorted(allowed_sources), limit],
        ).fetchall()
        return hits_from_rows(rows)
    rows = con.execute(
        f"""
        SELECT chunk_id, source_path, modality, locator, chunk_text,
               array_cosine_similarity(embedding, ?::FLOAT[{EMBED_DIM}]) AS similarity
        FROM chunks
        ORDER BY similarity DESC, chunk_id
        LIMIT ?
        """,
        [vector, limit],
    ).fetchall()
    return hits_from_rows(rows)


def lexical_hits(
    con: duckdb.DuckDBPyConnection,
    vector: list[float],
    required: list[str],
    wants_email: bool,
    limit: int,
    *,
    allowed_sources: frozenset[str] | None = None,
) -> list[Hit]:
    if allowed_sources is not None and not allowed_sources:
        return []
    if required:
        where = " AND ".join(["contains(chunk_text, ?)"] * len(required))
        params: list[object] = [vector, *required]
    elif wants_email:
        where = "contains(chunk_text, '@')"
        params = [vector]
    else:
        return []
    if allowed_sources is not None:
        where = f"({where}) AND source_path IN (SELECT unnest(?))"
        params.append(sorted(allowed_sources))
    params.append(limit)
    rows = con.execute(
        f"""
        SELECT chunk_id, source_path, modality, locator, chunk_text,
               array_cosine_similarity(embedding, ?::FLOAT[{EMBED_DIM}]) AS similarity
        FROM chunks
        WHERE {where}
        ORDER BY similarity DESC, chunk_id
        LIMIT ?
        """,
        params,
    ).fetchall()
    return hits_from_rows(rows)


def name_phrases(question: str) -> list[str]:
    found: list[str] = []
    for phrase in NAME_RE.findall(question):
        words = phrase.split()
        if any(word.lower() in _STOP or word.isupper() for word in words):
            continue
        found.append(phrase)
    return found[:2]


def _bm25_hits(
    con: duckdb.DuckDBPyConnection,
    question: str,
    vector: list[float],
    depth: int,
    *,
    allowed_sources: frozenset[str] | None = None,
) -> tuple[list[Hit], float]:
    """Return the BM25 ranking and the share of query terms the catalog contains."""
    if allowed_sources is not None and not allowed_sources:
        return [], 0.0
    current = _pinned.get()
    snapshot = current.snapshot if current else _snapshot
    assert snapshot is not None
    if snapshot.lexicon is None:
        texts = con.execute("SELECT chunk_id, chunk_text FROM chunks").fetchall()
        snapshot.lexicon = BM25.build(texts)
    allowed_ids: frozenset[str] | None = None
    if allowed_sources is not None:
        id_rows = con.execute(
            "SELECT chunk_id FROM chunks WHERE source_path IN (SELECT unnest(?))",
            [sorted(allowed_sources)],
        ).fetchall()
        allowed_ids = frozenset(str(r[0]) for r in id_rows)
        if not allowed_ids:
            return [], 0.0
    ids = snapshot.lexicon.search(question, depth, allowed_ids=allowed_ids)
    if not ids:
        return [], snapshot.lexicon.coverage(question, allowed_ids=allowed_ids)
    rows = con.execute(
        f"""SELECT chunk_id, source_path, modality, locator, chunk_text,
                   array_cosine_similarity(embedding, ?::FLOAT[{EMBED_DIM}])
            FROM chunks WHERE chunk_id IN (SELECT unnest(?))""",
        [vector, ids],
    ).fetchall()
    matches = {hit.chunk_id: hit for hit in hits_from_rows(rows)}
    return [matches[key] for key in ids if key in matches], snapshot.lexicon.coverage(
        question, allowed_ids=allowed_ids
    )


_RATIO = re.compile(r"\b(?:fraction|ratio|proportion|porcentaje|proporción)\b", re.I)
_WEAK_NOTICE = "Low confidence · weak retrieval match."
_ATTRIBUTE_NOTICE = "Missing attribute evidence · check the passages."
_OPERAND_NOTICE = "Incomplete numerical evidence · check the required operands."


def _same_unit_operands(hits: list[Hit]) -> bool:
    from src.rag.draft import _quantities

    units: dict[str, set[str]] = {}
    for hit in hits:
        body = hit.chunk_text.partition("\n")[2] if hit.chunk_text.startswith("[") else hit.chunk_text
        for number, unit in _quantities(body):
            if unit:
                units.setdefault(unit, set()).add(number)
    return any(len(values) >= 2 for values in units.values())


def warning_reason(question: str, ranked: list[Hit]) -> str:
    """Separate a weak page match from a gap in the requested evidence."""
    if not ranked:
        return ""
    required, _ = query_needles(question)
    if required and any(all(key in hit.chunk_text for key in required) for hit in ranked):
        return ""
    tokens = terms(question)
    words = {word for word in tokens if len(word) >= 4 and word not in _STOP}
    top = ranked[:3]
    bodies = [set(terms(hit.chunk_text.partition("\n")[2] if hit.chunk_text.startswith("[")
                        else hit.chunk_text)) for hit in top]
    coverage = max(len(words & body) for body in bodies) / max(1, len(words))
    cosine = max(hit.similarity for hit in top)
    if 0.8 * cosine + 0.2 * coverage < 0.55:
        return _WEAK_NOTICE

    if _RATIO.search(question):
        return ""

    # A separated top match with substantial term coverage can use paraphrases.
    other = [hit.similarity for hit in top[1:] if page_key(hit) != page_key(top[0])]
    if other and top[0].similarity >= 0.8 and top[0].similarity - max(other) >= 0.025 and coverage >= 0.3:
        return ""
    if tokens and tokens[0] in {"what", "which"} and "and" not in tokens and question.count("?") <= 1:
        acronyms = {w.lower() for w in re.findall(r"\b[A-Z]{2,3}\b", question)}
        keys = [w for w in tokens if (w in words or w in acronyms)
                and w not in {"could", "would", "should", "does", "will"}]
        present = set.union(*bodies)
        if keys and keys[0] in present:
            keys = keys[1:]
        if keys and keys[0] not in present:
            return _ATTRIBUTE_NOTICE
    return ""


def decide(question: str, ranked: list[Hit]) -> Decision:
    """Only an empty search abstains."""
    if not ranked:
        return Decision.ABSTAIN
    return Decision.LOW if warning_reason(question, ranked) else Decision.ANSWER


def lookup(
    question: str,
    k: int,
    *,
    allowed_sources: frozenset[str] | None = None,
) -> tuple[list[Hit], Decision]:
    """Apply the terminal policy after ranking, even for a one-hit display."""
    ranked = (
        retrieve(question, k=max(k, 3))
        if allowed_sources is None
        else retrieve(question, k=max(k, 3), allowed_sources=allowed_sources)
    )
    return ranked[:k], decide(question, ranked)


def retrieve(
    question: str,
    k: int = 8,
    *,
    allowed_sources: frozenset[str] | None = None,
) -> list[Hit]:
    """Return the raw ranking. The caller decides whether to answer."""
    if not DB_PATH.exists():
        raise FileNotFoundError("No index yet. Run: python -m src.rag index")
    if allowed_sources is not None and not allowed_sources:
        return []
    k = max(1, k)
    depth = max(k, 40)
    with catalog_read() as reading:
        con = reading.open()
        if reading.manifest is None:
            reading.manifest = read_manifest(con)
            reading.identity = require_current_index(reading.manifest)
        vector = cached_query_vector(question, identity=reading.identity)
        dense = semantic_hits(con, vector, depth, allowed_sources=allowed_sources)
        lexical, coverage = _bm25_hits(
            con, question, vector, depth, allowed_sources=allowed_sources
        )
        # Retain exact identifiers, paths and addresses even when punctuation
        # separates their terms in the lexical index.
        required, wants_email = query_needles(question)
        exact = lexical_hits(
            con, vector, required, wants_email, k, allowed_sources=allowed_sources
        )
        ordered = {hit.chunk_id: hit for hit in exact}
        ordered.update((hit.chunk_id, hit) for hit in lexical)
    # Terms the catalog lacks (another language, typos, jargon) dilute the BM25
    # vote by the share of terms it knows.
    candidates = fuse(dense, list(ordered.values()), max(k, 3), coverage,
                      frozenset(hit.chunk_id for hit in exact))
    # Break close rank ties with complete names, preserving the rest of the order.
    phrases = [phrase.casefold() for phrase in name_phrases(question)]
    if phrases:
        def matched(hit: Hit) -> int:
            body = " ".join(hit.chunk_text.casefold().split())
            return sum(phrase in body for phrase in phrases)

        candidates[:3] = sorted(candidates[:3], key=matched, reverse=True)
    return candidates[:k]


def supporting_hits(question: str, hits: list[Hit]) -> list[Hit]:
    tokens = content_tokens(question)
    rare = [token for token in tokens if is_rare(token)]
    digit_ids = [token for token in rare if any(char.isdigit() for char in token)]
    if digit_ids:
        primary = max(digit_ids, key=len)
        return [hit for hit in hits if primary.lower() in hit.chunk_text.lower()]
    phrases = name_phrases(question)
    if phrases:
        phrase = phrases[0].lower()
        named = [hit for hit in hits if phrase in hit.chunk_text.lower()]
        if "doi" in question.lower():
            with_doi = [hit for hit in named if DOI_RE.search(hit.chunk_text)]
            if with_doi:
                return with_doi
        if named:
            return named
    if rare:
        return [hit for hit in hits if any(token.lower() in hit.chunk_text.lower() for token in rare)]
    overlapped = []
    for hit in hits:
        lowered = hit.chunk_text.lower()
        if hit.similarity >= 0.25 and any(token.lower() in lowered for token in tokens):
            overlapped.append(hit)
    if overlapped:
        return overlapped
    if hits and hits[0].similarity >= 0.72:
        return hits[:1]
    return []


def short_quote(text: str, question: str, width: int = 360) -> str:
    flat = " ".join(text.split())
    lowered = flat.lower()
    anchors: list[str] = []
    question_lower = question.lower()
    rare = [token for token in content_tokens(question) if is_rare(token)]
    anchors.extend(token for token in rare if any(char.isdigit() for char in token))
    if "doi" in question_lower:
        anchors.extend(DOI_RE.findall(flat)[:1])
    if any(word in question_lower for word in ("correo", "email", "correspondence", "correspondencia")):
        anchors.extend(EMAIL_RE.findall(flat))
    anchors.extend(token for token in rare if token not in anchors)
    anchors.extend(content_tokens(question))
    pos = 0
    for anchor in anchors:
        idx = lowered.find(anchor.lower())
        if idx >= 0:
            pos = idx
            break
    start = max(0, pos - 80)
    end = min(len(flat), start + width)
    return flat[start:end].strip()


INSUFFICIENT = {
    "es": (
        "No hay evidencia suficiente en el catálogo. "
        "Los fragmentos más cercanos no contienen ese hecho. "
        "No invento una cifra ni un estudio."
    ),
    "en": (
        "The catalog does not contain enough evidence for that question. "
        "The closest chunks do not state the asked fact. "
        "No figure and no study was added."
    ),
}

CLOSING = {
    "es": (
        "Eso es lo que dicen los fragmentos recuperados. "
        "No hay otra cifra en esta respuesta."
    ),
    "en": "That is the retrieved text. This answer adds no other figure.",
}


def format_answer(question: str, hits: list[Hit], grounded: list[Hit]) -> str:
    spanish = is_spanish(question)
    lines: list[str] = []
    if spanish:
        lines.append("Respuesta")
        if not grounded:
            lines.append(INSUFFICIENT["es"])
        else:
            for hit in grounded[:2]:
                quote = short_quote(hit.chunk_text, question)
                lines.append(
                    f'"{quote}" Fuente: {hit.source_path}, {hit.locator}, '
                    f"similitud {hit.similarity:.4f}."
                )
            lines.append(CLOSING["es"])
        lines.append("")
        lines.append("Trazas")
    else:
        lines.append("Answer")
        if not grounded:
            lines.append(INSUFFICIENT["en"])
        else:
            for hit in grounded[:2]:
                quote = short_quote(hit.chunk_text, question)
                lines.append(
                    f'"{quote}" Source: {hit.source_path}, {hit.locator}, '
                    f"similarity {hit.similarity:.4f}."
                )
            lines.append(CLOSING["en"])
        lines.append("")
        lines.append("Traces")
    for index, hit in enumerate(hits, start=1):
        lines.append(f"[{index}] similarity={hit.similarity:.4f}")
        lines.append(f"    source: {hit.source_path}")
        lines.append(f"    locator: {hit.locator}")
        lines.append(f"    quote: {short_quote(hit.chunk_text, question)}")
    return "\n".join(lines)


def _operand_excerpt(anchor: Hit, candidate: Hit) -> Hit | None:
    from src.rag.draft import _quantities

    def body(hit):
        return hit.chunk_text.partition("\n")[2] if hit.chunk_text.startswith("[") else hit.chunk_text

    known = set(_quantities(body(anchor)))
    units = {unit for _, unit in known if unit}
    for sentence in re.split(r"(?<=[.!?])\s+", " ".join(body(candidate).split())):
        if any(unit in units and (number, unit) not in known for number, unit in _quantities(sentence)):
            return replace(candidate, chunk_text=sentence)
    return None


def answer_question(
    question: str,
    k: int = 8,
    *,
    allowed_sources: frozenset[str] | None = None,
) -> Answer:
    from src.rag.session import split_query

    search = split_query(question).search_text
    with catalog_read() as catalog:
        ranked = (
            retrieve(search, k=max(k, 3))
            if allowed_sources is None
            else retrieve(search, k=max(k, 3), allowed_sources=allowed_sources)
        )
        decision = decide(search, ranked)
        hits = ranked[:k]
        grounded = supporting_hits(search, hits)
        notice = warning_reason(search, ranked) if decision == Decision.LOW else ""
        if _RATIO.search(search) and grounded and not _same_unit_operands(grounded):
            notice = "\n".join(filter(None, (notice, _OPERAND_NOTICE)))
        if _OPERAND_NOTICE in notice and catalog.db is not None:
            anchor = grounded[0]
            chunk_list = (
                file_chunks(anchor.source_path)
                if allowed_sources is None
                else file_chunks(anchor.source_path, allowed_sources=allowed_sources)
            )
            peers = [
                hit
                for hit in chunk_list
                if hit.chunk_id != anchor.chunk_id and page_key(hit) == page_key(anchor)
            ]
            supporting = next((excerpt for peer in peers if (excerpt := _operand_excerpt(anchor, peer))), None)
            if supporting:
                grounded = [anchor, supporting]
                notice = notice.replace(_OPERAND_NOTICE, "").rstrip()
    text = format_answer(search, hits, grounded)
    language = "es" if is_spanish(question) else "en"
    return Answer(text, hits, bool(grounded), language, decision, notice, grounded)
