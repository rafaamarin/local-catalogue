import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import duckdb
import httpx
import pymupdf

from src.rag.__main__ import _chat_turn, completion_payload
from src.rag.engine import Hit
from src.rag.images import PageImage, index_pages, page_images
from src.rag.options import Options


class ImageTest(unittest.TestCase):
    hit = Hit("a", "file.pdf", "pdf", "p. 2", "Alpha photo.", 0.8)

    def test_real_pdf_render_and_facing_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with pymupdf.open() as doc:
                doc.new_page()
                doc.new_page().insert_text((20, 60), "Alpha photo.")
                face = doc.new_page()
                pix = pymupdf.Pixmap(pymupdf.csRGB, (0, 0, 50, 50))
                pix.clear_with(50)
                face.insert_image(face.rect, pixmap=pix)
                doc.save(root / "file.pdf")
            db = root / "test.duckdb"
            with duckdb.connect(str(db)) as con:
                index_pages(con, root, {"file.pdf"})
            with patch("src.rag.engine.DB_PATH", db):
                images = page_images([self.hit, self.hit], 2)
            self.assertEqual([(img.citation, img.page) for img in images], [(1, 3), (1, 2)])
            self.assertTrue(images[0].jpeg.startswith(b"\xff\xd8"))
            with patch.dict(os.environ, RAG_LLM_MODEL="fixture"):
                content = completion_payload("s", "q", images=images)["messages"][1]["content"]
            self.assertEqual(content[0]["text"], "q")
            self.assertIn("page 3", content[1]["text"])
            self.assertTrue(content[2]["image_url"]["url"].startswith("data:image/jpeg;base64,"))

    def test_default_never_loads_images_and_rejection_retries_once(self):
        with (
            patch("src.rag.engine.retrieve", return_value=[self.hit]),
            patch("src.rag.engine.file_chunks", return_value=[self.hit]),
            patch("src.rag.images.page_images", return_value=[PageImage(1, 2, b"jpeg")]) as load,
            patch.dict(os.environ, RAG_LLM_MODEL="fake"),
            patch("httpx.post") as post,
        ):
            request = httpx.Request("POST", "http://localhost/")
            ok = httpx.Response(200, request=request, json={"choices": [
                {"message": {"content": "Alpha photo [1]."}}]})
            post.side_effect = [ok, httpx.Response(415, request=request), ok]
            _chat_turn("Alpha photo?")
            load.assert_not_called()
            turn = _chat_turn("Alpha photo?", limits=Options(images=1))
            self.assertIn("Retried with text only", turn.text)
            self.assertEqual(post.call_count, 3)
            payloads = [call.kwargs["json"]["messages"][1]["content"] for call in post.call_args_list]
            self.assertIsInstance(payloads[0], str)
            self.assertIsInstance(payloads[1], list)
            self.assertEqual(payloads[1][0]["text"], payloads[2])
