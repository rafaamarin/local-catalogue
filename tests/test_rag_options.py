import argparse
import os
import unittest
from unittest.mock import Mock, patch

from src.rag.__main__ import complete_chat, completion_payload
from src.rag.draft import Earlier, Reading, READING, fit_prompt
from src.rag.options import Options, add_options, options


class BudgetTest(unittest.TestCase):
    def test_environment_defaults_cli_wins_and_negatives_fail(self):
        parser = argparse.ArgumentParser()
        with patch.dict(os.environ, RAG_K="7", RAG_MAX_TOKENS="2000"):
            add_options(parser)
            config = options(parser.parse_args(["--max-tokens", "2800"]))
        self.assertEqual((config.k, config.max_tokens), (7, 2800))
        for args in (["--k", "0"], ["--history-chars", "-1"], ["--context-tokens", "50"]):
            with self.assertRaises(ValueError):
                options(parser.parse_args(args))

    def test_profile_precedence_and_multibyte_fit(self):
        parser = argparse.ArgumentParser()
        add_options(parser)
        with patch.dict(os.environ, {"RAG_PROFILE": "cpu", "RAG_K": "5"}, clear=True):
            self.assertEqual(options(parser.parse_args([])), Options(5, 2000, 4000, 8192, 256, 0))
            explicit = options(parser.parse_args(["--profile", "mac", "-k", "2"]))
            self.assertEqual(explicit, Options(k=2))
        reading = Reading("source.txt", "lines:1-1", "é" * 20000)
        prompt = fit_prompt("¿Pregunta?", [reading], None, [], explicit)
        self.assertLessEqual(len((READING + prompt.user).encode()), explicit.input_bytes)

    def test_only_real_clipping_warns(self):
        from src.rag.engine import Hit
        hit = Hit("abc", "file.pdf", "pdf", "p. 1", "Anchor evidence.", .8)
        page = Reading("file.pdf", "p. 1-2", "Anchor evidence. " + "Nearby detail. " * 100, True, hit)
        full_anchor = fit_prompt("question", [page], None, [], Options(evidence_chars=30))
        self.assertEqual(full_anchor.notices, ())
        clipped = fit_prompt("question", [page], None, [], Options(evidence_chars=5))
        self.assertEqual(clipped.notices, ("Selected evidence clipped to fit the configured budget.",))

    def test_joint_budget_covers_question_headers_and_multibyte_evidence(self):
        limits = Options(context_tokens=2500, max_tokens=500)
        page = Reading("file.pdf", "p. 1", "é" * 2000)
        prompt = fit_prompt("question", [page], None, [Earlier("q", "L"*2000, ())], limits)
        self.assertTrue(prompt.notices)
        self.assertNotIn("Earlier:", prompt.user)
        self.assertNotIn("�", prompt.user)
        self.assertLessEqual(len((READING + prompt.user).encode()), limits.input_bytes)
        with patch.dict(os.environ, RAG_LLM_MODEL="fake"):
            self.assertEqual(completion_payload(READING, prompt.user, limits)["max_tokens"], 500)
        with self.assertRaisesRegex(ValueError, "No room"):
            fit_prompt("x" * 2400, [page], None, [], limits)

    def test_omitted_evidence_is_not_in_the_guard_corpus(self):
        pages = [Reading("a", "p. 1", "hello world"), Reading("b", "p. 2", "secret")]
        result = fit_prompt("?", pages, None, [], Options(evidence_chars=5))
        self.assertTrue(result.notices)
        self.assertEqual([r.text for r in result.readings], ["hello"])
        self.assertNotIn("secret", result.user)

    def test_server_length_stop_is_visible_even_if_completion_is_empty(self):
        response = Mock()
        choice = {"finish_reason": "length", "message": {"content": "partial"}}
        response.json.return_value = {"choices": [choice]}
        with patch("httpx.post", return_value=response), patch.dict(os.environ, RAG_LLM_MODEL="test"):
            self.assertIn("length limit", complete_chat("s", "q").notices[0])
            choice["message"]["content"] = None
            with self.assertRaisesRegex(RuntimeError, "length limit"):
                complete_chat("s", "q")

    def test_verify_citations_defaults_off_and_respects_env_and_cli_precedence(self):
        parser = argparse.ArgumentParser()
        add_options(parser)
        with patch.dict(os.environ, {}, clear=True):
            self.assertFalse(options(parser.parse_args([])).verify_citations)
            self.assertFalse(options(parser.parse_args(["--profile", "cpu"])).verify_citations)
            self.assertTrue(options(parser.parse_args(["--verify-citations"])).verify_citations)
        with patch.dict(os.environ, {"RAG_VERIFY_CITATIONS": "1"}, clear=True):
            self.assertTrue(options(parser.parse_args([])).verify_citations)
            self.assertFalse(options(parser.parse_args(["--no-verify-citations"])).verify_citations)
        with patch.dict(os.environ, {"RAG_VERIFY_CITATIONS": "0"}, clear=True):
            self.assertFalse(options(parser.parse_args([])).verify_citations)
            self.assertTrue(options(parser.parse_args(["--verify-citations"])).verify_citations)
        with patch.dict(os.environ, {"RAG_VERIFY_CITATIONS": "maybe"}, clear=True):
            with self.assertRaises(ValueError):
                options(parser.parse_args([]))

    def test_search_only_ignores_unrelated_env_vars(self):
        ask_parser = argparse.ArgumentParser()
        add_options(ask_parser, search_only=True)
        with patch.dict(os.environ, {"RAG_VERIFY_CITATIONS": "maybe", "RAG_MAX_TOKENS": "oops"}, clear=True):
            cfg = options(ask_parser.parse_args([]))
            self.assertEqual(cfg.k, 8)
            self.assertFalse(cfg.verify_citations)
