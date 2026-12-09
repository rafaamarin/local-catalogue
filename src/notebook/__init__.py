"""Local notebook: one SQLite file, hybrid retrieval, in-process MLX."""

from src.notebook.models import embedding_width
from src.notebook.prompt import build_messages, render_prompt
from src.notebook.retrieve import pack_context, reciprocal_rank_fusion
from src.notebook.schema import connect, create_schema

__all__ = [
    "build_messages",
    "connect",
    "create_schema",
    "embedding_width",
    "pack_context",
    "reciprocal_rank_fusion",
    "render_prompt",
]
