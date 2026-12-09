"""Three-pane Textual notebook: sources, streaming chat, citation inspector."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from textual import work
from textual.app import App, ComposeResult
from textual.containers import Horizontal, Vertical
from textual.widgets import Button, Checkbox, Input, Markdown, Static

from src.notebook.prompt import build_messages
from src.notebook.retrieve import PackedContext, Retrieved, hybrid_search, pack_context, search_fts
from src.notebook.runtime import embed_texts, generate_stream
from src.notebook.schema import connect, set_source_active

_CITE_PREFIX = "cite-"
_SOURCE_PREFIX = "src-"


class StreamMarkdown(Markdown):
    """Markdown view that keeps the source text it was given."""

    plain: str = ""

    def update(self, markdown: str) -> object:
        self.plain = markdown
        return super().update(markdown)


class NotebookApp(App[None]):
    """Left sources, center chat, right inspector. Metal runs off the UI thread."""

    CSS = """
    Screen { layout: horizontal; }
    #sources { width: 32; height: 100%; border: solid $primary; }
    #chat { width: 1fr; height: 100%; border: solid $accent; }
    #inspector { width: 42; height: 100%; border: solid $secondary; }
    #answer { height: 1fr; }
    #context { height: 12; }
    #inspector-body { height: 1fr; }
    #source-list { height: 1fr; }
    """

    def __init__(self, db_path: str | Path) -> None:
        super().__init__()
        self.db_path = Path(db_path)
        self.conn: sqlite3.Connection = connect(self.db_path)
        self.packed: tuple[Retrieved, ...] = ()
        self.context_text = ""
        self.answer_text = ""
        self.generation_error = ""

    def compose(self) -> ComposeResult:
        with Horizontal():
            with Vertical(id="sources"):
                yield Static("Sources", id="sources-title")
                yield Vertical(id="source-list")
            with Vertical(id="chat"):
                yield Static("Chat", id="chat-title")
                yield StreamMarkdown("", id="answer")
                yield Vertical(id="citations")
                yield Static("", id="context")
                yield Input(placeholder="Ask the active sources", id="question")
            with Vertical(id="inspector"):
                yield Static("Inspector", id="inspector-title")
                yield Static("Select a citation.", id="inspector-body")

    def on_mount(self) -> None:
        self._reload_sources()

    def _reload_sources(self) -> None:
        listing = self.query_one("#source-list", Vertical)
        listing.remove_children()
        rows = self.conn.execute(
            "SELECT id, title, is_active FROM sources ORDER BY id"
        ).fetchall()
        for row in rows:
            listing.mount(
                Checkbox(
                    str(row["title"]),
                    value=bool(row["is_active"]),
                    id=f"{_SOURCE_PREFIX}{int(row['id'])}",
                )
            )

    def on_checkbox_changed(self, event: Checkbox.Changed) -> None:
        checkbox_id = event.checkbox.id or ""
        if not checkbox_id.startswith(_SOURCE_PREFIX):
            return
        source_id = int(checkbox_id.removeprefix(_SOURCE_PREFIX))
        set_source_active(self.conn, source_id, event.value)

    def on_input_submitted(self, event: Input.Submitted) -> None:
        question = event.value.strip()
        if not question:
            return
        event.input.value = ""
        self.run_question(question)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        button_id = event.button.id or ""
        if not button_id.startswith(_CITE_PREFIX):
            return
        chunk_id = int(button_id.removeprefix(_CITE_PREFIX))
        self._show_citation(chunk_id)

    def _show_citation(self, chunk_id: int) -> None:
        row = self.conn.execute(
            """
            SELECT chunks.id, chunks.page_num, chunks.content, sources.title
            FROM chunks
            JOIN sources ON sources.id = chunks.source_id
            WHERE chunks.id = ?
            """,
            (chunk_id,),
        ).fetchone()
        body = self.query_one("#inspector-body", Static)
        if row is None:
            text = f"No chunk for [ID: {chunk_id}]"
        else:
            text = (
                f"[Fuente: {row['title']} | Pág: {row['page_num']} | ID: {row['id']}]\n"
                f"{row['content']}"
            )
        body.update(text)

    def show_context(self, packed: PackedContext, note: str) -> None:
        self.packed = packed.chunks
        blocks = [
            f"[Fuente: {chunk.title} | Pág: {chunk.page_num} | ID: {chunk.id}]\n{chunk.content}"
            for chunk in packed.chunks
        ]
        self.context_text = "\n\n".join(blocks)
        if note:
            self.context_text = f"{note}\n\n{self.context_text}".strip()
        self.query_one("#context", Static).update(self.context_text)
        citations = self.query_one("#citations", Vertical)
        citations.remove_children()
        for chunk in packed.chunks:
            citations.mount(
                Button(
                    f"[ID: {chunk.id}]",
                    id=f"{_CITE_PREFIX}{chunk.id}",
                    variant="warning",
                )
            )

    def show_answer(self, text: str) -> None:
        self.answer_text = text
        self.query_one("#answer", StreamMarkdown).update(text)

    @work(thread=True, exclusive=True, exit_on_error=False)
    def run_question(self, question: str) -> None:
        """Retrieve, then stream. Exclusive so two Metal calls are not queued together."""
        self.generation_error = ""
        note = ""
        vector: list[float] | None = None
        try:
            vector = embed_texts([question])[0]
        except Exception as exc:
            note = f"{type(exc).__name__}: {exc}"
        conn = connect(self.db_path)
        try:
            if vector is None:
                ids = search_fts(conn, question, limit=20)
                hits = _load_ids(conn, ids)
            else:
                hits = hybrid_search(conn, question, vector)
        finally:
            conn.close()
        packed = pack_context(hits)
        self.call_from_thread(self.show_context, packed, note)
        if not packed.chunks:
            self.call_from_thread(
                self.show_answer,
                "The sources do not contain the fact.",
            )
            return
        messages = build_messages(question, packed.chunks)
        parts: list[str] = []
        try:
            for piece in generate_stream(messages):
                parts.append(piece)
                self.call_from_thread(self.show_answer, "".join(parts))
            if not "".join(parts).strip():
                self.call_from_thread(
                    self.record_generation_error,
                    "empty answer",
                )
                return
        except Exception as exc:
            self.call_from_thread(
                self.record_generation_error,
                f"{type(exc).__name__}: {exc}",
            )

    def record_generation_error(self, text: str) -> None:
        self.generation_error = text
        self.show_answer(text)


def _load_ids(conn: sqlite3.Connection, ids: list[int]) -> list[Retrieved]:
    if not ids:
        return []
    placeholders = ",".join("?" * len(ids))
    rows = conn.execute(
        f"""
        SELECT chunks.id, chunks.source_id, sources.title, chunks.page_num, chunks.content
        FROM chunks
        JOIN sources ON sources.id = chunks.source_id
        WHERE chunks.id IN ({placeholders}) AND sources.is_active = 1
        """,
        tuple(ids),
    ).fetchall()
    by_id = {
        int(row[0]): Retrieved(
            id=int(row[0]),
            source_id=int(row[1]),
            title=str(row[2]),
            page_num=int(row[3]),
            content=str(row[4]),
            score=0.0,
        )
        for row in rows
    }
    return [by_id[item] for item in ids if item in by_id]


def run(db_path: str | Path) -> None:
    NotebookApp(db_path).run()
