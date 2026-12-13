import unittest

from src.rag.chunks import layout_chunks
from src.rag.engine import Hit
from src.rag.ranking import BM25, fuse


def hit(key, source, locator):
    return Hit(key, source, "pdf", locator, "a passage", 0.4)


class RankingTest(unittest.TestCase):
    def test_lexical_evidence_excludes_the_catalog_header(self):
        index = BM25.build([("x", "nebula.pdf\nordinary stars"),
                            ("y", "other.pdf\nNebula and galaxies")])
        self.assertEqual(index.search("nebula galaxy", 10), ["y"])
        self.assertEqual(index.search("absent", 10), [])

    def test_corroboration_at_page_level_and_no_duplicate_vote(self):
        a = hit("a", "a.pdf", "p. 1")
        b = hit("b", "a.pdf", "p. 1 c1")
        c = hit("c", "b.pdf", "p. 1")
        d = hit("d", "c.pdf", "p. 2")
        self.assertEqual(fuse([d, a, b], [c, b], 3), [b, d, c])
        self.assertEqual(fuse([a, b, c], [], 2), [a, c])

    def test_layout_keeps_a_paragraph_and_caption_separate(self):
        blocks = [(0, 0, 0, 0, t) for t in
                  ("7", "Intro", "First. " * 30, "A cap\xad\ntion. " * 20, "Credit: Artist")]
        parts = layout_chunks(blocks, 7)
        self.assertIn("First.", parts[0][1])
        self.assertEqual(parts[1][0], "p. 7 caption")
        self.assertIn("A caption.", parts[1][1])
        self.assertIn("Artist", parts[-1][1])

    def test_abstention_uses_evidence_without_source_headers(self):
        from src.rag.engine import should_abstain

        weak = Hit("a", "file.pdf", "pdf", "p. 1", "[pdf] comet.pdf | p. 1\nother words", 0.62)
        strong = Hit("b", "b.pdf", "pdf", "p. 9", "comet orbit", 0.62)
        self.assertTrue(should_abstain("Comet orbit", []))
        self.assertTrue(should_abstain("Comet orbit", [weak]))
        self.assertFalse(should_abstain("Comet orbit", [weak, strong]))

    def test_related_topic_without_the_requested_property(self):
        from src.rag.engine import should_abstain

        question = "What annual revenue did Northern Rail report last year?"
        subject = Hit("s", "note", "text", "lines:1-2", "Northern Rail report last year.", 0.88)
        fact = Hit("f", "note", "text", "lines:3-4", "Annual revenue doubled.", 0.78)
        self.assertTrue(should_abstain(question, [subject]))
        self.assertFalse(should_abstain(question, [subject, fact]))
        self.assertFalse(should_abstain("Compare Northern Rail and Southern Rail.", [subject]))

    def test_low_word_overlap_alone_does_not_discard_an_image_caption(self):
        from src.rag.engine import should_abstain

        graphic = Hit("p", "a.pdf", "pdf", "p. 8", "Clouds above a city.", 0.68)
        self.assertFalse(should_abstain("In the illustration which city belongs below the label?", [graphic]))
