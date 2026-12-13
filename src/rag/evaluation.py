"""Page-level retrieval evaluation. Gold answers never enter a query."""

from __future__ import annotations

import hashlib
import json
import math
import re
import statistics
import tempfile
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from src.rag import engine
from src.rag.draft import Earlier
from src.rag.session import resolve, source_hint


@dataclass(frozen=True)
class Case:
    id: str
    question: str
    doc: str
    gold_pages: tuple[int, ...]
    answer: str
    type: str
    split: str
    conversation: str = ""
    turn: int = 0


@dataclass(frozen=True)
class Observation:
    case: Case
    # First chunk rank for each page, in gold_pages order. None means missing.
    ranks: tuple[int | None, ...]
    latency_ms: float
    chunk_ids: tuple[str, ...]


def _items(path: Path, followups: bool):
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        try:
            row = json.loads(line)
            if not followups:
                yield number, row
                continue
            if not isinstance(row["turns"], list) or len(row["turns"]) < 2:
                raise ValueError("expected a conversation with follow-ups")
            for turn, item in enumerate(row["turns"], 1):
                yield number, dict(item, conversation=row["id"], turn=turn, type="followup",
                                   id=f"{row['id']}-{turn}", doc=row["doc"], split=row["split"])
        except (KeyError, ValueError, TypeError) as exc:
            raise ValueError(f"{path}:{number}: {exc}") from exc


def load_cases(path: Path, split: str, followups: bool = False) -> list[Case]:
    cases = []
    seen = set()
    for number, row in _items(path, followups):
        try:
            pages = row["gold_pages"]
            if not isinstance(pages, list) or not pages or any(type(p) is not int or p < 1 for p in pages):
                raise ValueError("gold_pages must be a nonempty list of positive integers")
            if len(set(pages)) != len(pages):
                raise ValueError("duplicate gold page")
            row["gold_pages"] = tuple(pages)
            case = Case(**row)
            fields = (case.id, case.question, case.doc, case.answer, case.type)
            if not all(isinstance(s, str) and s.strip() for s in fields):
                raise ValueError("expected nonempty text fields")
            if case.split not in ("dev", "heldout") or Path(case.doc).name != case.doc:
                raise ValueError("expected dev or heldout and a document filename")
            if case.id in seen:
                raise ValueError(f"duplicate id {case.id}")
            seen.add(case.id)
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"{path}:{number}: {exc}") from exc
        if split == "all" or case.split == split:
            cases.append(case)
    if not cases:
        raise ValueError(f"No cases for {split} in {path}")
    return cases


# PDF locators, including section/window suffixes, contact windows and page spans.
_PAGE = re.compile(r"^(?:pp?\.\s*|pages?:)(\d+)(?:\s*[-–]\s*(\d+))?(?=$|[\s:])")


def page_ranks(case: Case, hits: list[engine.Hit]) -> tuple[int | None, ...]:
    found = {}
    for rank, hit in enumerate(hits, 1):
        if Path(hit.source_path).name != case.doc:
            continue
        match = _PAGE.match(hit.locator)
        if match:
            first = int(match[1])
            last = int(match[2] or first)
            for page in case.gold_pages:
                if first <= page <= last:
                    found.setdefault(page, rank)
    return tuple(found.get(page) for page in case.gold_pages)


def metrics(rows: list[Observation], k: int) -> dict:
    """Macro averages over questions. MRR and page recall are truncated at k."""
    first = [min((r for r in row.ranks if r is not None), default=math.inf) for row in rows]
    latencies = sorted(row.latency_ms for row in rows)
    result: dict[str, int | float] = {"n": len(rows)}
    for cutoff in sorted({1, 3, 5, k}):
        result[f"hit@{cutoff}"] = statistics.mean(rank <= cutoff for rank in first)
    result["mrr"] = statistics.mean(1 / rank if rank <= k else 0 for rank in first)
    result[f"recall@{k}"] = statistics.mean(
        sum(rank is not None and rank <= k for rank in row.ranks) / len(row.ranks)
        for row in rows
    )
    result["median_ms"] = statistics.median(latencies)
    result["p95_ms"] = latencies[math.ceil(0.95 * len(rows)) - 1]
    return result


def breakdown(rows: list[Observation], k: int, field: str) -> dict:
    groups: dict[str, list[Observation]] = {}
    for row in rows:
        groups.setdefault(getattr(row.case, field), []).append(row)
    return {name: metrics(group, k) for name, group in sorted(groups.items())}


def measure(cases: list[Case], k: int, followups: str | None = None) -> list[Observation]:
    depth = max(5, k)
    rows = []
    # DB_PATH and MANIFEST_PATH are fixed at import. Redirect only the mutable
    # query cache, keeping both the user's cached vectors and retrieval intact.
    original = engine.INDEX_DIR, engine._QUERY_MEMORY
    with tempfile.TemporaryDirectory() as tmp:
        try:
            engine._QUERY_MEMORY = {}
            engine.INDEX_DIR = Path(tmp) / "warmup"
            engine.retrieve("Retrieval timing warmup", k=depth)
            engine.INDEX_DIR = Path(tmp) / "queries"
            history = []
            for case in cases:
                if case.turn == 1:
                    history.clear()
                start = time.perf_counter()
                query = case.question
                if followups == "resolved":
                    query = resolve(query, history)
                elif followups == "legacy" and history and len(engine.content_tokens(query)) < 4:
                    query = f"{history[-1].question} {query}"
                hits = engine.retrieve(query, k=depth)
                ms = (time.perf_counter() - start) * 1000
                hits = hits[:depth]  # pinned hits can exceed k
                if followups:
                    # Simulate a citation from the top prediction. Never expose references.
                    hint = source_hint(hits[0]) if hits else ""
                    history.append(Earlier(case.question, "", (), hint))
                    if case.turn == 1:
                        continue
                rows.append(Observation(case, page_ranks(case, hits), ms, tuple(h.chunk_id for h in hits)))
        finally:
            engine.INDEX_DIR, engine._QUERY_MEMORY = original
    return rows


def run_eval(path: Path, split: str, k: int, label: str | None, followups: str | None = None) -> None:
    if k < 1:
        raise ValueError("--k must be positive")
    if label is not None and not re.fullmatch(r"[\w-][\w.-]*", label):
        raise ValueError("--label must be a filename without directory components")
    cases = load_cases(path, split, bool(followups))
    if not engine.DB_PATH.exists():
        raise FileNotFoundError("No index yet. Run: python -m src.rag index --data data/raw")
    manifest = engine.read_manifest()
    docs = Counter(Path(f["path"]).name for f in manifest["files_indexed"])
    for doc in sorted({case.doc for case in cases}):
        if docs[doc] != 1:
            raise ValueError(f"Expected one indexed file named {doc}, found {docs[doc]}")
    if engine.stored_chunk_count() != manifest["chunk_count"]:
        raise ValueError("Index size differs from manifest. Rebuild the index before evaluating.")
    rows = measure(cases, k, followups)
    report = {
        "set": path.name,
        "set_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "model": manifest["model_name"],
        "chunk_count": manifest["chunk_count"],
        "split": split,
        "k": k,
        "depth": max(5, k),
        "overall": metrics(rows, k),
        "by_doc": breakdown(rows, k, "doc"),
        "by_type": breakdown(rows, k, "type"),
        "queries": [
            {
                "id": row.case.id,
                "gold_page_ranks": row.ranks,
                "latency_ms": row.latency_ms,
                "chunk_ids": row.chunk_ids,
            }
            for row in rows
        ],
    }
    if split == "all":
        report["by_split"] = breakdown(rows, k, "split")
    if followups:
        report["followups"] = followups
    suffix = f"-{followups}" if followups else ""
    label = label or f"{path.stem}{suffix}-{split}-k{k}"
    output = Path("eval/results") / f"{label}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"{path.name} · {split} · MRR at {k} · latency in ms")
    columns = list(report["overall"])[1:]
    print(f"{'group':<32} {'n':>5}", *(f"{key:>10}" for key in columns))
    print(f"{'overall':<32} {len(rows):5}", *(f"{report['overall'][key]:10.4f}" for key in columns))
    for section in ("by_split", "by_doc", "by_type"):
        if section in report:
            print(section)
            for name, group in report[section].items():
                print(f"{name:<32} {group['n']:5}", *(f"{group[key]:10.4f}" for key in columns))
    print(f"Wrote {output}")
