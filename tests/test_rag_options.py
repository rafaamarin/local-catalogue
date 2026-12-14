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

    def test_joint_budget_covers_question_headers_and_multibyte_evidence(self):
        limits = Options(context_tokens=2500, max_tokens=500)
        page = Reading("file.pdf", "p. 1", "é" * 2000)
        prompt = fit_prompt("question", [page], None, [Earlier("q", "L"*2000, ())], limits)
        self.assertTrue(prompt.truncated)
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
        self.assertTrue(result.truncated)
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
