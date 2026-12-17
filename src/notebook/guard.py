"""Block notebook model loads while the catalog writer port is open."""

from __future__ import annotations

import socket
from urllib.parse import urlparse

from src.rag.options import writer_url


class WriterAlreadyRunning(RuntimeError):
    """The catalog writer accepted a TCP connection."""


def writer_endpoint(url: str | None = None) -> tuple[str, int]:
    raw = writer_url() if url is None else url
    parsed = urlparse(raw)
    host = parsed.hostname or "127.0.0.1"
    if parsed.port is not None:
        port = parsed.port
    elif parsed.scheme == "https":
        port = 443
    else:
        port = 80
    return host, port


def writer_is_listening(url: str | None = None, timeout: float = 0.2) -> bool:
    host, port = writer_endpoint(url)
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def refuse_if_writer_up(url: str | None = None, timeout: float = 0.2) -> None:
    if not writer_is_listening(url, timeout):
        return
    host, port = writer_endpoint(url)
    raise WriterAlreadyRunning(
        f"Writer server is accepting connections at {host}:{port}. "
        "Stop it before loading the notebook model."
    )
