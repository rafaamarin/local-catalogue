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


def _covered(clause: str, readings: list[Reading]) -> bool:
    words = {w for w in terms(clause) if len(w) >= 4 and w not in
             {"what", "where", "when", "which", "that", "this", "were", "does", "with", "from"}}
    if not words:
        return True
    return any(len(words.intersection(terms(r.text))) * 2 >= len(words) for r in readings)


def gather(question: str, limits: Options, emit: Callable[[Step], None],
           resolved: str | None = None) -> Evidence:
    queries = plan(question)
    queries[0] = resolved or question
    attribute = set(terms(question)) if resolved and resolved != question else set()
    emit(Step("plan", "check both parts" if len(queries) > 1 else "look up sources"))
    load = lru_cache(maxsize=None)(engine.file_chunks)
    hits = {}
    chosen = {}
    readings = []
    low_confidence = False
    for i, query in enumerate(queries):
        if i and _covered(query, readings):
            continue
        emit(Step("retrieve", "catalog" if not i else "missing evidence"))
        found, decision = engine.lookup(query, limits.k)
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
            # Prioritize a new supporting page without displacing the main anchor.
            accepted = accepted[:1]
        fresh = {page_key(h): h for h in accepted if page_key(h) not in chosen}
        if not fresh:
            continue
        emit(Step("read", f"{len(fresh)} new passages" if len(fresh) > 1 else "one new passage"))
        proposed = fresh
        if chosen:
            first = next(iter(chosen))
            proposed = {first: chosen[first], **fresh, **chosen}
        passages = catalog_readings(list(proposed.values()), load, limits.evidence_chars)
        if i and not _covered(query, passages):
            continue
        low_confidence |= decision == Decision.LOW
        chosen, readings = proposed, passages
    if not chosen:
        emit(Step("stop", "no supporting passage"))
    return Evidence(list(hits.values()), list(chosen.values()), readings, low_confidence)
