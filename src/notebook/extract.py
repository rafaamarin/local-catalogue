"""PDF pages via PyMuPDF and URL/HTML via Trafilatura, as Markdown."""

from __future__ import annotations

from pathlib import Path

from src.notebook.split import PageText


def extract_pdf(path: str | Path) -> list[PageText]:
    """One markdown page per PDF page. A larger short line becomes a heading."""
    import pymupdf

    document = pymupdf.open(path)
    try:
        pages = [
            PageText(page_num=index, text=_page_markdown(page))
            for index, page in enumerate(document, start=1)
        ]
    finally:
        document.close()
    return pages


def extract_html(html: str) -> list[PageText]:
    """Trafilatura markdown for one HTML document. The page number is 1."""
    import trafilatura

    markdown = trafilatura.extract(
        html,
        output_format="markdown",
        include_formatting=True,
        include_links=False,
    )
    return [PageText(page_num=1, text=markdown or "")]


def extract_url(url: str) -> list[PageText]:
    """Download a URL with Trafilatura and extract it as one page."""
    import trafilatura

    downloaded = trafilatura.fetch_url(url)
    return extract_html(downloaded or "")


def _page_markdown(page: object) -> str:
    data = page.get_text("dict")  # type: ignore[attr-defined]
    rows: list[tuple[float, str]] = []
    for block in data.get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            spans = line.get("spans") or []
            text = "".join(str(span.get("text", "")) for span in spans).strip()
            if not text:
                continue
            size = max(float(span.get("size", 0.0)) for span in spans)
            rows.append((size, text))
    if not rows:
        plain = page.get_text("text")  # type: ignore[attr-defined]
        return str(plain or "").strip()
    largest = max(size for size, _text in rows)
    smallest = min(size for size, _text in rows)
    parts: list[str] = []
    body: list[str] = []

    def flush_body() -> None:
        if body:
            parts.append(" ".join(body))
            body.clear()

    for size, text in rows:
        heading = largest > smallest and size == largest and len(text) <= 80
        if heading:
            flush_body()
            parts.append(f"# {text}")
        else:
            body.append(text)
    flush_body()
    return "\n\n".join(parts)
