"""Research-reply policy. No socket and no embeddings.

Advice questions never call the model. A hypothesis is labeled as one
and still has to pass the figure guard.
"""

from __future__ import annotations

import re
from collections.abc import Callable

HYPOTHESIS_LABEL = "Hypothesis, not a catalog finding."
ADVICE_REPLY = (
    "This session does not diagnose or recommend treatment. "
    "Ask a question about the catalog instead."
)

_ADVICE_RE = re.compile(
    r"\b("
    r"diagnos(?:e|ing)\b|"
    r"what(?:'s| is) my diagnos(?:is|tico)|"
    r"do i have|"
    r"should i (?:take|treat|use)|"
    r"what (?:treatment|medicine) should|"
    r"prescri(?:be|bed|bing)\b|"
    r"treatment advice|"
    r"my (?:symptoms|diagnosis|patient)|"
    r"qu[eé] debo tomar|"
    r"recomiendas tratamiento"
    r")\b",
    re.IGNORECASE,
)
_HYPOTHESIS_RE = re.compile(r"\bhypothes(?:is|es|ize|ise)\b", re.IGNORECASE)


def advice_request(question: str) -> bool:
    return _ADVICE_RE.search(question) is not None


def hypothesis_request(question: str) -> bool:
    return _HYPOTHESIS_RE.search(question) is not None


def steer_reply(question: str, complete: Callable[[], str]) -> str:
    """Run one completion, or none when the question asks for clinical advice."""
    if advice_request(question):
        return ADVICE_REPLY
    paragraph = complete().strip()
    if not hypothesis_request(question):
        return paragraph
    if paragraph.startswith(HYPOTHESIS_LABEL):
        return paragraph
    return f"{HYPOTHESIS_LABEL}\n{paragraph}" if paragraph else HYPOTHESIS_LABEL
