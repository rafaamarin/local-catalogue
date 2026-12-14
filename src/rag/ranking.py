"""Small CPU lexical index. Rank fusion leaves cosine values interpretable."""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.rag.engine import Hit


class Decision(StrEnum):
    ANSWER = "answer"
    LOW = "low_confidence"
    ABSTAIN = "abstain"


LOW_CONFIDENCE = "Low confidence · check the cited passages."


def terms(text: str) -> list[str]:
    words = re.findall(r"[^\W_]+", text.casefold())
    result = []
    for word in words:
        if len(word) == 1 and not word.isdigit():
            continue
        if len(word) > 4 and word.endswith("ies"):
            word = word[:-3] + "y"
        elif len(word) > 4 and word.endswith("s") and not word.endswith("ss"):
            word = word[:-1]
        result.append(word)
    return result


@dataclass(frozen=True)
class BM25:
    # Each posting holds the entire per-term contribution at index time.
    postings: dict[str, list[tuple[str, float]]]

    @classmethod
    def build(cls, rows: list[tuple[str, str]]) -> BM25:
        bags = [(key, Counter(terms(body.partition("\n")[2] or body))) for key, body in rows]
        frequency = Counter(term for _, bag in bags for term in bag)
        size = len(bags)
        average = sum(bag.total() for _, bag in bags) / max(1, size) or 1
        postings = defaultdict(list)
        for key, bag in bags:
            norm = 1.2 * (0.25 + 0.75 * bag.total() / average)
            for term, count in bag.items():
                weight = math.log((size + 1) / (frequency[term] + 0.5))
                postings[term].append((key, weight * count * 2.2 / (norm + count)))
        return cls(dict(postings))

    def search(self, text: str, limit: int) -> list[str]:
        scores = defaultdict(float)
        for word in dict.fromkeys(terms(text)):
            for key, value in self.postings.get(word, ()):
                scores[key] += value
        return sorted(scores, key=lambda k: (-scores[k], k))[:limit]


def page_key(hit: Hit) -> tuple[str, str]:
    match = re.match(r"^(?:p\. |page:)(\d+)", hit.locator) if hit.modality == "pdf" else None
    return hit.source_path, match[1] if match else hit.chunk_id


def fuse(dense: list[Hit], lexical: list[Hit], limit: int) -> list[Hit]:
    """RRF over distinct pages. Pick a representative chunk with chunk-level RRF."""
    scores = defaultdict(float)
    chunks = defaultdict(float)
    by_id = {}
    for ranking in (dense, lexical):
        seen = set()
        for i, hit in enumerate(ranking, 1):
            key = page_key(hit)
            by_id[hit.chunk_id] = hit
            chunks[hit.chunk_id] += 1 / (5 + i)
            if key not in seen:
                seen.add(key)
                scores[key] += 1 / (5 + len(seen))
    best = {}
    for hit in by_id.values():
        key = page_key(hit)
        if key not in best or chunks[hit.chunk_id] > chunks[best[key].chunk_id]:
            best[key] = hit
    return [best[key] for key in sorted(scores, key=scores.get, reverse=True)[:limit]]
