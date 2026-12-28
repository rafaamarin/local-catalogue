"""Bounded retrieval for a single catalog turn. No writer or session side effects."""
from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

from src.rag import engine
from src.rag.draft import Reading, catalog_readings
from src.rag.options import Options
from src.rag.ranking import Decision, page_key, terms


@dataclass(frozen=True)
class Step:
    stage: Literal["plan", "retrieve", "read", "answer", "stop"]
    detail: str


@dataclass(frozen=True)
class Evidence:
    hits: list[engine.Hit]
    anchors: list[engine.Hit]
    readings: list[Reading]
    low_confidence: bool
    clauses: tuple[str, ...] = ()


def plan(question: str) -> list[str]:
    """Search the whole question first, then at most two comparison clauses."""
    parts = re.split(r"\s+(?:and|versus|vs\.?|compared (?:with|to)|y)\s+", question,
                     maxsplit=1, flags=re.I)
    steps = [question]
    if len(parts) == 2:
        for part in parts:
            part = re.sub(r"^compare\s+", "", part.strip(" ,?"), flags=re.I)
            if part and part not in steps:
                steps.append(part)
    return steps


_CONTENTS_ENTRY = re.compile(r"(?:[.·]\s*){3,}\d+\s*$")


def _covers(clause: str, text: str) -> bool:
    text = "\n".join(line for line in text.splitlines()
                     if not line.startswith(("[pdf] ", "[table] ", "[text] ", "[dataset] "))
                     and not _CONTENTS_ENTRY.search(line))
    names = engine.name_phrases(clause)
    if names:
        normalized = " ".join(text.casefold().split())
        return all(name.casefold() in normalized for name in names)
    words = {word for word in terms(clause) if len(word) >= 4 and word not in
             {"what", "where", "when", "which", "that", "this", "were", "does", "with", "from"}}
    return bool(words) and len(words.intersection(terms(text))) * 2 >= len(words)


def missing_sides(clauses: tuple[str, ...], readings: list[Reading]) -> list[str]:
    return [clause for clause in clauses if not any(_covers(clause, r.text) for r in readings)]


def gather(
    question: str,
    limits: Options,
    emit: Callable[[Step], None],
    resolved: str | None = None,
    *,
    allowed_sources: frozenset[str] | None = None,
) -> Evidence:
    queries = plan(question)
    clauses = tuple(queries[1:])
    if allowed_sources is not None and not allowed_sources:
        emit(Step("stop", "no selected sources"))
        return Evidence([], [], [], False, clauses)
    queries[0] = resolved or question
    attribute = set(terms(question)) if resolved and resolved != question else set()
    emit(Step("plan", "check both parts" if len(queries) > 1 else "look up sources"))
    load = lru_cache(maxsize=None)(
        engine.file_chunks
        if allowed_sources is None
        else (lambda source_path: engine.file_chunks(source_path, allowed_sources=allowed_sources))
    )
    hits = {}
    chosen = {}
    low_confidence = False
    for i, query in enumerate(queries):
        if i and any(_covers(query, hit.chunk_text) for hit in chosen.values()):
            continue
        emit(Step("retrieve", "catalog" if not i else "missing evidence"))
        found, decision = (
            engine.lookup(query, limits.k)
            if allowed_sources is None
            else engine.lookup(query, limits.k, allowed_sources=allowed_sources)
        )
        hits.update((h.chunk_id, h) for h in found)
        accepted = engine.supporting_hits(query, found)
        if attribute and not i:
            def best_chunk(hit):
                same_page = [candidate for candidate in load(hit.source_path)
                             if page_key(candidate) == page_key(hit)]
                return max([hit, *same_page],
                           key=lambda h: len(attribute.intersection(terms(h.chunk_text))))
            accepted = [best_chunk(hit) for hit in accepted]
        if i:
            accepted = [hit for hit in found if page_key(hit) not in chosen and _covers(query, hit.chunk_text)][:1]
        elif clauses:
            required = [next((hit for hit in found if _covers(clause, hit.chunk_text)), None) for clause in clauses]
            accepted = [hit for hit in required if hit is not None] or accepted[:1]
        fresh = {page_key(h): h for h in accepted if page_key(h) not in chosen}
        if not fresh:
            continue
        chosen.update(fresh)
        low_confidence |= decision == Decision.LOW
        emit(Step("read", f"{len(fresh)} new passages" if len(fresh) > 1 else "one new passage"))
    readings = catalog_readings(list(chosen.values()), load, limits.evidence_chars)
    if not chosen:
        emit(Step("stop", "no supporting passage"))
    return Evidence(list(hits.values()), list(chosen.values()), readings, low_confidence, clauses)
