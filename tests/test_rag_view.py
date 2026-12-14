"""Layout of the ask terminal view. No index and no model."""

from __future__ import annotations

import os
import re
import unittest
from unittest.mock import patch

from src.rag.engine import INSUFFICIENT, Answer, Hit, format_answer
from src.rag.theme import paint, set_enabled, visible_width
from src.rag.view import render_ask

_CSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")

WIDTH = 80
QUESTION = "¿Qué figura tiene la nota de ejemplo?"
QUOTE = "La nota de ejemplo registra la figura 17."
FILE_NAME = "sample-note.pdf"


def hit(
    similarity: float,
    modality: str = "pdf",
    text: str = QUOTE,
    source: str | None = None,
    locator: str = "p. 1",
    chunk_id: str = "c1",
) -> Hit:
    path = source or ("examples/" + ("nested/" * 12) + FILE_NAME)
    return Hit(chunk_id, path, modality, locator, text, similarity)


def answer(hits: list[Hit], sufficient: bool, language: str = "es", text: str = "PLAIN") -> Answer:
    return Answer(text=text, hits=hits, sufficient=sufficient, language=language)


def box_lines(rendered: str) -> list[str]:
    return [
        line
        for line in rendered.splitlines()
        if line.startswith("┌") or line.startswith("│") or line.startswith("└")
    ]


class RenderAskTest(unittest.TestCase):
    def test_hybrid_order_with_nonmonotonic_cosines(self):
        rendered = render_ask(QUESTION, answer([hit(.63, chunk_id="first"), hit(.79, chunk_id="second")],
                                               True, language="en"), width=42)
        self.assertIn("Hybrid rank", rendered)
        self.assertLess(rendered.index("1  cosine 0.63"), rendered.index("2  cosine 0.79"))
        self.assertNotIn("████", rendered)

    def test_panel_and_trace_cards(self) -> None:
        rendered = render_ask(
            QUESTION,
            answer(
                [
                    hit(0.8, chunk_id="a"),
                    hit(1.0, modality="text", text="otra fila del índice", chunk_id="b", locator="§ Note"),
                    hit(0.0, modality="table", text="fila lejana", chunk_id="c", locator="fila 14"),
                ],
                sufficient=True,
            ),
            width=WIDTH,
        )
        lines = rendered.splitlines()
        panel = rendered.split("\nTrazas · orden híbrido\n", 1)[0]

        self.assertEqual(lines[0], QUESTION)
        self.assertEqual(lines[1], "")
        self.assertTrue(lines[2].startswith("┌─ Respuesta "))
        self.assertIn(QUOTE, panel.replace("\n", " ").replace("│", ""))
        self.assertIn(f"…/{FILE_NAME} · p. 1 · cosine 0.80", panel)
        self.assertNotIn("nested/nested", panel)
        self.assertIn("Eso es lo que dicen los fragmentos recuperados.", panel)
        self.assertIn("No hay otra cifra en esta respuesta.", panel)
        self.assertNotIn("PLAIN", rendered)
        self.assertNotIn("otra fila del índice", panel)

        self.assertIn("1  cosine 0.80  pdf", rendered)
        self.assertIn("2  cosine 1.00  text", rendered)
        self.assertIn("3  cosine 0.00  table", rendered)
        self.assertIn(f"…/{FILE_NAME} · § Note", rendered)
        self.assertIn("fila lejana", rendered)
        self.assertNotIn("nested/nested", rendered)
        self.assertTrue(all(len(line) <= WIDTH for line in lines))
        self.assertTrue(all(len(line) == WIDTH for line in box_lines(rendered)))

    def test_long_quote_wraps_inside_the_box(self) -> None:
        text = (
            "sample note figure 17 "
            + ("palabra " * 20)
            + "FIN_CITA"
        )
        rendered = render_ask(QUESTION, answer([hit(0.8, text=text)], True), width=WIDTH)
        panel = rendered.split("\nTrazas · orden híbrido\n", 1)[0]
        self.assertGreater(sum(1 for line in box_lines(rendered) if line.startswith("│")), 3)
        self.assertIn("FIN_CITA", panel)
        self.assertTrue(all(len(line) == WIDTH for line in box_lines(rendered)))

    def test_insufficient_panel_keeps_nearest_cards(self) -> None:
        rendered = render_ask(
            "¿Qué tasa reporta el ensayo inventado?",
            answer([hit(0.28, text="fragmento cercano sin el hecho", chunk_id="z")], False),
            width=WIDTH,
        )
        panel, traces = rendered.split("\nTrazas · orden híbrido\n", 1)
        for part in (
            "No hay evidencia suficiente en el catálogo.",
            "Los fragmentos más cercanos no contienen ese hecho.",
            "No invento una cifra ni un estudio.",
        ):
            self.assertIn(part, panel)
        self.assertNotIn("fragmento cercano", panel)
        self.assertNotIn("No hay otra cifra", panel)
        self.assertIn("1  cosine 0.28  pdf", traces)
        self.assertIn("fragmento cercano sin el hecho", traces)
        self.assertTrue(all(len(line) == WIDTH for line in box_lines(rendered)))

    def test_english_labels(self) -> None:
        rendered = render_ask(
            "What figure does the sample note report?",
            answer([hit(0.8)], True, language="en"),
            width=WIDTH,
        )
        self.assertIn("┌─ Answer ", rendered)
        self.assertIn("\nTraces · Hybrid rank\n", rendered)
        self.assertIn("That is the retrieved text.", rendered)
        self.assertNotIn("Trazas", rendered)

    def test_plain_answer_text_stays(self) -> None:
        plain = format_answer("¿Qué correo figura?", [], [])
        self.assertTrue(plain.startswith("Respuesta\n"))
        self.assertIn(INSUFFICIENT["es"], plain)
        self.assertTrue(plain.endswith("\n\nTrazas"))
        cited = format_answer(QUESTION, [hit(0.81234)], [hit(0.81234)])
        self.assertIn("Fuente:", cited)
        self.assertIn("similitud 0.8123.", cited)
        self.assertIn("[1] similarity=0.8123", cited)

    def test_trace_card_path_links_and_the_panel_path_stays_plain(self) -> None:
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pdf = root / "note.pdf"
            pdf.write_bytes(b"%PDF-1.1")
            with patch.dict(os.environ, {"NO_COLOR": ""}):
                rendered = render_ask(
                    "What figure was reported?",
                    answer(
                        [hit(0.8, text="the figure was 17%", source="note.pdf", locator="p. 2")],
                        True,
                        language="en",
                    ),
                    width=WIDTH,
                    color=True,
                    root=root,
                )
        uri = pdf.resolve().as_uri()
        box_end = rendered.rfind("└")
        self.assertGreater(box_end, 0)
        self.assertNotIn("\033]8;;", rendered[:box_end])
        self.assertIn(uri, rendered[box_end:])
        self.assertIn("\033]8;;", rendered[box_end:])
        self.assertIn("note.pdf", rendered)


def _plain(text: str) -> str:
    return _CSI.sub("", text)


class ColoredRenderTest(unittest.TestCase):
    def tearDown(self) -> None:
        set_enabled(False)

    def test_colored_box_keeps_visible_width_and_the_quote(self) -> None:
        set_enabled(True)
        with patch.dict(os.environ, {"NO_COLOR": ""}):
            rendered = render_ask(
                QUESTION,
                answer(
                    [
                        hit(0.8),
                        hit(0.28, text="fragmento cercano", chunk_id="z", locator="p. 2"),
                    ],
                    sufficient=True,
                ),
                width=WIDTH,
                color=True,
            )
            quoted = paint("quote", f'"{QUOTE}"')
            strong = "cosine 0.80"
            weak = "cosine 0.28"
        self.assertEqual(rendered.splitlines()[0], QUESTION)
        self.assertIn(QUOTE, rendered)
        self.assertIn(quoted, rendered)
        self.assertIn(strong, rendered)
        self.assertIn(weak, rendered)
        self.assertIn(" Eso es lo que dicen los fragmentos recuperados.", rendered)
        box = [
            line
            for line in rendered.splitlines()
            if _plain(line).startswith(("┌", "│", "└"))
        ]
        self.assertTrue(box)
        self.assertTrue(all(visible_width(line) == WIDTH for line in box))
        self.assertTrue(all(len(line) > WIDTH for line in box))
        with patch.dict(os.environ, {"NO_COLOR": "1"}):
            forced = render_ask(
                QUESTION,
                answer([hit(0.8)], True),
                width=WIDTH,
                color=True,
            )
        self.assertEqual(forced, render_ask(QUESTION, answer([hit(0.8)], True), width=WIDTH))


if __name__ == "__main__":
    unittest.main()
