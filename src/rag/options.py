"""Runtime budgets shared by the terminal commands."""
from __future__ import annotations

import argparse
import os
from dataclasses import dataclass, fields


@dataclass(frozen=True)
class Options:
    k: int = 8
    history_chars: int = 12000
    evidence_chars: int = 24000
    context_tokens: int = 32768
    max_tokens: int = 1500
    images: int = 0

    @property
    def input_bytes(self) -> int:
        # Conservative for byte-level tokenizers. Reserve chat-template overhead.
        return self.context_tokens - self.max_tokens - 128

    def __post_init__(self):
        if self.k < 1 or self.history_chars < 0 or self.evidence_chars < 1 or self.max_tokens < 1:
            raise ValueError("Budgets must be positive. History may be zero.")
        if self.images < 0:
            raise ValueError("--images cannot be negative")
        if self.input_bytes <= 0:
            raise ValueError("Context must fit output tokens plus template and input.")


def add_options(parser: argparse.ArgumentParser, *, search_only: bool = False) -> None:
    for field in fields(Options):
        if search_only and field.name != "k":
            continue
        name = field.name
        env = "RAG_" + name.upper()
        flags = ["--" + name.replace("_", "-")]
        if name == "k":
            flags.append("-k")
        parser.add_argument(*flags, type=int, default=os.getenv(env, field.default),
                            help=f"{env} (default {field.default})")


def options(args: argparse.Namespace) -> Options:
    return Options(**{f.name: getattr(args, f.name, f.default) for f in fields(Options)})
