"""Runtime budgets shared by the terminal commands."""
from __future__ import annotations

import argparse
import os
from dataclasses import dataclass, fields

DEFAULT_WRITER_URL = "http://127.0.0.1:8080/v1/chat/completions"
_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}


def writer_url() -> str:
    """OpenAI-compatible completion endpoint. `RAG_LLM_URL` overrides the default."""
    return os.environ.get("RAG_LLM_URL", DEFAULT_WRITER_URL)


def _parse_bool(env: str, raw: str) -> bool:
    value = raw.strip().lower()
    if value in _TRUE:
        return True
    if value in _FALSE:
        return False
    raise ValueError(f"{env} must be a boolean (0/1, true/false).")


@dataclass(frozen=True)
class Options:
    k: int = 8
    history_chars: int = 12000
    evidence_chars: int = 24000
    context_tokens: int = 32768
    max_tokens: int = 1500
    images: int = 0
    verify_citations: bool = False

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


_PROFILES = {
    "cpu": Options(k=3, history_chars=2000, evidence_chars=4000, context_tokens=8192,
                   max_tokens=256),
    "mac": Options(),
}


def add_options(parser: argparse.ArgumentParser, *, search_only: bool = False) -> None:
    parser.add_argument("--profile", choices=tuple(_PROFILES),
                        help="writer budgets from RAG_PROFILE or this override")
    for field in fields(Options):
        if search_only and field.name != "k":
            continue
        name = field.name
        env = "RAG_" + name.upper()
        flags = ["--" + name.replace("_", "-")]
        if name == "k":
            flags.append("-k")
        if isinstance(field.default, bool):
            default = "on" if field.default else "off"
            parser.add_argument(*flags, action=argparse.BooleanOptionalAction, default=None,
                                help=f"{env} (generic default {default})")
        else:
            parser.add_argument(*flags, type=int, help=f"{env} (generic default {field.default})")


def options(args: argparse.Namespace) -> Options:
    name = getattr(args, "profile", None) or os.getenv("RAG_PROFILE")
    if name and name not in _PROFILES:
        raise ValueError("RAG_PROFILE must be cpu or mac.")
    defaults = _PROFILES.get(name, Options())
    selected = {}
    for field in fields(Options):
        if not hasattr(args, field.name):
            selected[field.name] = getattr(defaults, field.name)
            continue
        flag = getattr(args, field.name)
        env = "RAG_" + field.name.upper()
        if flag is not None:
            selected[field.name] = flag
        elif env in os.environ:
            if isinstance(field.default, bool):
                selected[field.name] = _parse_bool(env, os.environ[env])
            else:
                try:
                    selected[field.name] = int(os.environ[env])
                except ValueError:
                    raise ValueError(f"{env} must be an integer.") from None
        else:
            selected[field.name] = getattr(defaults, field.name)
    return Options(**selected)
