"""Local catalog RAG: index data/ and answer from retrieved chunks."""

# Lazy so `import src.rag.investigate` does not load the embedding stack.
__all__ = ["answer_question", "index_catalog"]


def __getattr__(name: str):
    if name in __all__:
        from src.rag import engine

        value = getattr(engine, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
