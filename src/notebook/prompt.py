"""Grounded chat messages. The model may use only the packed blocks."""

from __future__ import annotations

from collections.abc import Sequence

from src.notebook.retrieve import Retrieved, block_text

SYSTEM_PROMPT = """You are a grounded research reader. Use only the source blocks in the user message. Each block is labeled [Fuente: X | Pág: Y | ID: Z].
Cite [ID: Z] on every claim, using the id of the block that supports that claim.
If the fact is not in those blocks, refuse to answer. Say that the sources do not contain the fact. Do not add outside knowledge, and do not cite an id that was not in the blocks.
"""


def build_messages(question: str, chunks: Sequence[Retrieved]) -> list[dict[str, str]]:
    blocks = "\n\n".join(block_text(chunk) for chunk in chunks)
    user = f"{blocks}\n\nQuestion: {question}" if blocks else f"Question: {question}"
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def render_prompt(question: str, chunks: Sequence[Retrieved]) -> str:
    """One string the tests can scan for labels and the refuse / cite rules."""
    return "\n\n".join(
        f"{message['role']}\n{message['content']}"
        for message in build_messages(question, chunks)
    )
