"""ANSI roles for the chat session. Off until the CLI enables color."""

from __future__ import annotations

import os
import re
import sys
from collections.abc import Iterator
from contextlib import contextmanager

# 39 is the terminal foreground. The passage stays normal weight, not cyan.
_SGR = {
    "dim": "90",
    "accent": "96",
    "value": "1",
    "quote": "39",
    "rule": "90",
    "good": "92",
    "warn": "93",
    "bad": "91",
    "title": "97",
}

_CSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
_enabled = False


def set_enabled(on: bool) -> None:
    global _enabled
    _enabled = bool(on)


@contextmanager
def color_scope(on: bool) -> Iterator[None]:
    global _enabled
    previous = _enabled
    _enabled = bool(on)
    try:
        yield
    finally:
        _enabled = previous


def links_enabled() -> bool:
    """OSC 8 follows the same switch as color: on for a live terminal only."""
    return _enabled and not os.environ.get("NO_COLOR")


def terminal_color(stream: object | None = None) -> bool:
    target = sys.stdout if stream is None else stream
    isatty = getattr(target, "isatty", None)
    if not callable(isatty) or not isatty():
        return False
    if os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("TERM") == "dumb":
        return False
    return True


def paint(role: str, text: str, *, bold: bool = False) -> str:
    if text == "" or not _enabled or os.environ.get("NO_COLOR"):
        return text
    code = _SGR[role]
    if bold and "1" not in code.split(";"):
        code = "1;" + code
    return f"\033[{code}m{text}\033[0m"


def visible_width(text: str) -> int:
    return len(_CSI.sub("", text))
