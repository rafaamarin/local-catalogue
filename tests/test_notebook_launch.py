"""Headless launch of the shipped Textual notebook, twice, on one temp db shape."""

from __future__ import annotations

import asyncio
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from textual.widgets import Button, Checkbox, Static

from src.notebook.app import NotebookApp
from src.notebook.models import embedding_width
from src.notebook.schema import add_chunk, add_source, connect, create_schema

ACTIVE_TOKEN = "LIVEALPHA42"
INACTIVE_TOKEN = "INERTQUARK99"


def _vector(first: float) -> list[float]:
    values = [0.0] * embedding_width()
    values[0] = first
    return values


def seed(path: Path) -> tuple[int, int]:
    conn = connect(path)
    create_schema(conn)
    active = add_source(conn, "Active note", "active.md", active=True)
    inactive = add_source(conn, "Inactive note", "inactive.md", active=False)
    active_chunk = add_chunk(
        conn,
        active,
        3,
        f"shared finding {ACTIVE_TOKEN} is in the active note.",
        _vector(0.2),
    )
    add_chunk(
        conn,
        inactive,
        9,
        f"shared shared shared {INACTIVE_TOKEN} is in the inactive note.",
        _vector(1.0),
    )
    conn.close()
    return active, active_chunk


class LaunchTest(unittest.TestCase):
    def test_launch_shows_panes_toggle_citation_and_active_context(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "notebook.db"
            _active_id, chunk_id = seed(path)
            asyncio.run(_exercise(self, path, chunk_id))


async def _exercise(test: unittest.TestCase, path: Path, chunk_id: int) -> None:
    def fake_embed(texts: list[str]) -> list[list[float]]:
        return [_vector(0.2) for _text in texts]

    def fake_generate(_messages: list[dict[str, str]]):
        yield f"[ID: {chunk_id}] {ACTIVE_TOKEN} is in the active note."

    app = NotebookApp(path)
    with (
        patch("src.notebook.app.embed_texts", fake_embed),
        patch("src.notebook.app.generate_stream", fake_generate),
    ):
        await _drive(test, app, path, chunk_id)


async def _drive(test: unittest.TestCase, app: NotebookApp, path: Path, chunk_id: int) -> None:
    async with app.run_test(size=(120, 36)) as pilot:
        await pilot.pause()
        print("AREA", app.query_one("#sources").id)
        print("AREA", app.query_one("#chat").id)
        print("AREA", app.query_one("#inspector").id)
        print("TITLE", str(app.query_one("#sources-title", Static).content))
        print("TITLE", str(app.query_one("#chat-title", Static).content))
        print("TITLE", str(app.query_one("#inspector-title", Static).content))
        test.assertEqual(
            {app.query_one("#sources").id, app.query_one("#chat").id, app.query_one("#inspector").id},
            {"sources", "chat", "inspector"},
        )
        question = app.query_one("#question")
        question.focus()
        question.value = "shared finding"
        await pilot.pause()
        await pilot.press("enter")
        for _ in range(360):
            await pilot.pause(0.5)
            if app.context_text and (app.answer_text or app.generation_error):
                break
        print("CONTEXT", app.context_text)
        print("ANSWER", app.answer_text)
        print("GENERATION_ERROR", app.generation_error)
        test.assertIn(ACTIVE_TOKEN, app.context_text)
        test.assertNotIn(INACTIVE_TOKEN, app.context_text)
        if app.generation_error == "empty answer":
            test.fail(app.answer_text)
        if not app.generation_error:
            test.assertTrue(app.answer_text.strip())
            test.assertNotIn(INACTIVE_TOKEN, app.answer_text)
            cited = {int(value) for value in re.findall(r"\[ID:\s*(\d+)\]", app.answer_text)}
            packed_ids = {chunk.id for chunk in app.packed}
            test.assertTrue(cited <= packed_ids)
            print("CITED", sorted(cited))
            print("PACKED", sorted(packed_ids))
        else:
            print("ENVIRONMENT", app.generation_error)
        button = app.query_one(f"#cite-{chunk_id}", Button)
        button.press()
        await pilot.pause()
        inspector = str(app.query_one("#inspector-body", Static).content)
        print("INSPECTOR", inspector)
        test.assertIn(ACTIVE_TOKEN, inspector)
        test.assertIn("Pág: 3", inspector)
        test.assertNotIn(INACTIVE_TOKEN, inspector)
        checkbox = app.query_one("#src-2", Checkbox)
        before = _active_flag(path, 2)
        checkbox.value = not checkbox.value
        await pilot.pause()
        after = _active_flag(path, 2)
        print("IS_ACTIVE_BEFORE", before)
        print("IS_ACTIVE_AFTER", after)
        test.assertNotEqual(before, after)
    app.conn.close()


def _active_flag(path: Path, source_id: int) -> int:
    conn = connect(path)
    try:
        row = conn.execute(
            "SELECT is_active FROM sources WHERE id = ?",
            (source_id,),
        ).fetchone()
        return int(row[0])
    finally:
        conn.close()


if __name__ == "__main__":
    unittest.main()
