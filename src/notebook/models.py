"""Model ids and the embedding width the vec table must match.

The embedding id is NOTEBOOK_EMBED_MODEL. The instruct model is the local
folder named by NOTEBOOK_LLM_MODEL. A missing folder raises. Nothing is
downloaded.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

EMBED_DIM = 768
_EMBED_EXAMPLE = "org/your-embedding-model"

# PyPI distribution. The import name is mlx_embeddings.
EMBEDDING_DISTRIBUTION = "mlx-embeddings"


def embedding_width() -> int:
    """Float width for the vec table.

    `NOTEBOOK_EMBED_DIM` wins. Otherwise a local `config.json` next to
    `NOTEBOOK_EMBED_MODEL` supplies `hidden_size`. The default checkpoint
    is 768.
    """
    override = os.environ.get("NOTEBOOK_EMBED_DIM", "").strip()
    if override:
        width = int(override)
        if width < 1:
            raise ValueError("NOTEBOOK_EMBED_DIM must be positive")
        return width
    chosen = os.environ.get("NOTEBOOK_EMBED_MODEL", "").strip()
    config = Path(chosen) / "config.json" if chosen else None
    if config is not None and config.is_file():
        hidden = json.loads(config.read_text(encoding="utf-8")).get("hidden_size")
        if isinstance(hidden, int) and hidden > 0:
            return hidden
    return EMBED_DIM


def embedding_model() -> str:
    chosen = os.environ.get("NOTEBOOK_EMBED_MODEL", "").strip()
    if not chosen:
        raise RuntimeError(
            "Set NOTEBOOK_EMBED_MODEL to an embedding id, "
            f"for example {_EMBED_EXAMPLE}."
        )
    return chosen


def language_model() -> str:
    """Return the local instruct folder named by NOTEBOOK_LLM_MODEL."""
    chosen = os.environ.get("NOTEBOOK_LLM_MODEL", "").strip()
    if not chosen:
        raise RuntimeError(
            "Set NOTEBOOK_LLM_MODEL to a local model folder. Nothing is downloaded."
        )
    if not Path(chosen).is_dir():
        raise RuntimeError(
            f"Local model not found at {chosen}. Nothing is downloaded."
        )
    return chosen
