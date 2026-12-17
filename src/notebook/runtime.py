"""In-process Metal compute. One lock, one model load, cache cleared after use."""

from __future__ import annotations

import threading
from collections.abc import Iterator
from typing import Any

from src.notebook.guard import refuse_if_writer_up
from src.notebook.models import EMBEDDING_DISTRIBUTION, embedding_model, embedding_width, language_model

# Metal is not thread-safe. Embed and generate share this lock.
metal_lock = threading.Lock()

_EMBEDDER: tuple[Any, Any] | None = None
_LLM: tuple[Any, Any] | None = None


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed a batch on Metal. A second caller blocks until this returns."""
    with metal_lock:
        try:
            return _embed_locked(texts)
        finally:
            try:
                import mlx.core as mx
            except ImportError:
                pass
            else:
                mx.clear_cache()


def generate_stream(messages: list[dict[str, str]]) -> Iterator[str]:
    """Stream one reply. The lock is held until the generator finishes."""
    with metal_lock:
        try:
            yield from _generate_locked(messages)
        finally:
            try:
                import mlx.core as mx
            except ImportError:
                pass
            else:
                mx.clear_cache()


def complete_turn(system: str, user: str) -> str:
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    return "".join(generate_stream(messages))


def _embed_locked(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    refuse_if_writer_up()
    import mlx.core as mx
    from mlx_embeddings import generate
    from mlx_embeddings import load as load_embedder

    model, tokenizer = _embedder(load_embedder)
    vectors: list[list[float]] = []
    width = embedding_width()
    batch = 8
    for start in range(0, len(texts), batch):
        piece = texts[start : start + batch]
        result = generate(model, tokenizer, texts=piece)
        embeds = result.text_embeds
        mx.eval(embeds)
        rows = embeds.tolist()
        for row in rows:
            if len(row) != width:
                raise ValueError(
                    f"{EMBEDDING_DISTRIBUTION} returned width {len(row)}, expected {width}"
                )
            vectors.append([float(value) for value in row])
    return vectors


def _embedder(load_embedder: Any) -> tuple[Any, Any]:
    global _EMBEDDER
    if _EMBEDDER is None:
        _EMBEDDER = load_embedder(embedding_model())
    return _EMBEDDER


def _generate_locked(messages: list[dict[str, str]]) -> Iterator[str]:
    refuse_if_writer_up()
    import mlx_lm

    model, tokenizer = _language_model(mlx_lm.load)
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    for piece in mlx_lm.stream_generate(model, tokenizer, prompt, max_tokens=512):
        text = piece.text
        if text:
            yield text


def _language_model(load_model: Any) -> tuple[Any, Any]:
    global _LLM
    if _LLM is None:
        _LLM = load_model(language_model())
    return _LLM
