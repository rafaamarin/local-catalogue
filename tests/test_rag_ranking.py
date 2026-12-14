import unittest

from src.rag.chunks import layout_chunks
from src.rag.engine import Hit, decide
from src.rag.ranking import BM25, Decision, fuse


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

    def test_paraphrased_ratio_with_both_operands_is_not_a_weak_match(self):
        question = "What fraction of the machine's weight is the rotor?"
        evidence = Hit("a", "file.pdf", "pdf", "p. 2",
                       "The machine weighs 1,000 pounds and the rotor is 200 pounds.", .8)
        self.assertEqual(decide(question, [evidence]), Decision.ANSWER)

    def test_ratio_supplement_brings_the_actual_denominator_into_view(self):
        from src.rag.engine import _operand_excerpt
        rotor = Hit("a", "file.pdf", "pdf", "p. 2 c2", "The rotor weighs 200 pounds.", .8)
        machine = Hit("b", "file.pdf", "pdf", "p. 2 c1",
                      "[pdf] file.pdf | p. 2 c1\nThe machine weighs 1,000 pounds. "
                      + "The weight is comparable to other equipment. " * 10, 0)
        self.assertEqual(_operand_excerpt(rotor, machine).chunk_text, "The machine weighs 1,000 pounds.")

    def test_subject_match_does_not_prove_missing_attribute(self):
        from src.rag.engine import warning_reason
        question = "What alloy is used in the rotor of the mixer?"
        evidence = Hit("a", "file.pdf", "pdf", "p. 2",
                       "The mixer rotor weighs 45 pounds.", .79)
        self.assertIn("Missing attribute evidence", warning_reason(question, [evidence]))

    def test_weak_evidence_warns_and_only_empty_results_abstain(self):
        weak = Hit("a", "file.pdf", "pdf", "p. 1", "[pdf] comet.pdf | p. 1\nother words", 0.62)
        strong = Hit("b", "b.pdf", "pdf", "p. 9", "comet orbit", 0.62)
        self.assertEqual(decide("Comet orbit", []), Decision.ABSTAIN)
        self.assertEqual(decide("Comet orbit", [weak]), Decision.LOW)
        self.assertEqual(decide("Comet orbit", [weak, strong]), Decision.ANSWER)

    def test_related_topic_without_the_requested_property(self):
        question = "What annual operating revenue did Northern Rail report last year?"
        subject = Hit("s", "note", "text", "lines:1-2", "Northern Rail report last year.", 0.75)
        fact = Hit("f", "note", "text", "lines:3-4", "Annual operating revenue doubled.", 0.78)
        self.assertEqual(decide(question, [subject]), Decision.LOW)
        self.assertEqual(decide(question, [subject, fact]), Decision.ANSWER)
        self.assertEqual(decide("Compare Northern Rail and Southern Rail.", [subject]), Decision.ANSWER)
        self.assertEqual(decide(question.replace("operating ", ""), [subject]), Decision.LOW)

    def test_semantic_match_protects_a_paraphrase_with_three_missing_terms(self):
        question = "What annual operating revenue did Northern Rail report last year?"
        fact = Hit("f", "note", "text", "p. 1", "Northern Rail report last year. Sales rose.", 0.83)
        self.assertEqual(decide(question, [fact]), Decision.LOW)

    def test_low_word_overlap_alone_does_not_discard_an_image_caption(self):
        graphic = Hit("p", "a.pdf", "pdf", "p. 8", "Clouds above a city.", 0.68)
        self.assertEqual(decide("In the illustration which city belongs below the label?", [graphic]),
                         Decision.ANSWER)
