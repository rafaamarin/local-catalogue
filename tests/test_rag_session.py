import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.rag import engine
from src.rag.chat import Turn, Trace, run_chat
from src.rag.draft import earlier_block
from src.rag.evaluation import load_cases, measure
from src.rag.session import Session, resolve


class SessionTest(unittest.TestCase):
    def legacy(self, path):
        with sqlite3.connect(path) as db:
            db.executescript("""
                CREATE TABLE sessions(name TEXT PRIMARY KEY);
                CREATE TABLE turns(id INTEGER PRIMARY KEY, session TEXT, question TEXT,
                                   answer TEXT, cited TEXT, hint TEXT);
                INSERT INTO sessions VALUES ('orbit');
                INSERT INTO turns VALUES (42, 'orbit', '¿Qué?', 'Órbita', '["c"]', 'hint');
            """)

    def test_migrate_unversioned_twice_preserves_ids_and_unicode(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sessions.db"
            self.legacy(path)
            self.assertEqual(Session(path, "orbit", 0).turns, [])
            self.assertEqual(Session(path, "orbit").turns[0].answer, "Órbita")
            with sqlite3.connect(path) as db:
                self.assertEqual(db.execute("PRAGMA user_version").fetchone(), (1,))
                self.assertEqual(db.execute(
                    "SELECT id, question, cited, hint, search_text, kind, refs FROM turns"
                ).fetchone(), (42, "¿Qué?", '["c"]', "hint", "¿Qué?", "legacy", "[]"))
            self.assertEqual(len(list(path.parent.glob("*.backup-*"))), 1)

    def test_migration_failure_rolls_back_version_and_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sessions.db"
            self.legacy(path)
            with sqlite3.connect(path) as db:
                db.execute("CREATE INDEX turns_session_id ON turns(id)")
            with self.assertRaises(sqlite3.OperationalError):
                Session(path, "orbit")
            with sqlite3.connect(path) as db:
                self.assertEqual(db.execute("PRAGMA user_version").fetchone(), (0,))
                self.assertEqual(db.execute("SELECT * FROM turns").fetchone(),
                                 (42, "orbit", "¿Qué?", "Órbita", '["c"]', "hint"))

    def test_future_schema_is_read_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sessions.db"
            self.legacy(path)
            with sqlite3.connect(path) as db:
                db.execute("PRAGMA user_version=2")
            saved = path.read_bytes()
            with self.assertRaisesRegex(ValueError, "Unsupported"):
                Session(path, "new")
            self.assertEqual(path.read_bytes(), saved)

    def test_restart_restores_full_turns_and_keeps_only_budgeted_prompt(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sessions.db"
            code = """
from pathlib import Path
from src.rag.session import Session, Earlier
import sys
chat = Session(Path(sys.argv[1]), "orbit", 60)
for n in range(6):
    chat.remember(Earlier(f"topic {n}", "a"*100, ("c",), "red glow"))
"""
            subprocess.run([sys.executable, "-c", code, str(path)], check=True)
            chat = Session(path, "orbit", 60)
            self.assertLessEqual(len(earlier_block(chat.turns)), 60)
            self.assertEqual(chat.turns[0].question, "topic 5")
            self.assertIn("red glow", resolve("And what caused it?", chat.turns))
            full = Session(path, "orbit")
            self.assertEqual(len(full.turns), 6)
            self.assertEqual(full.turns[-1].answer, "a"*100)
            self.assertIn("orbit · 6 turns", full.listing())
            full.new()
            self.assertFalse(full.turns)
            with self.assertRaises(ValueError):
                full.new("orbit")
            with self.assertRaises(ValueError):
                full.new("../escape")
            self.assertEqual(Session(path, "orbit", 0).turns, [])

    def test_new_clears_openable_traces(self):
        with tempfile.TemporaryDirectory() as tmp:
            chat = Session(Path(tmp) / "test.db", "one")
            output = []
            run_chat(["question", "/new two", "/sessions", "/open 1"], output.append,
                     ask=lambda q: Turn("answer", [Trace("private", "a", "p. 1")]),
                     reindex=str, sources=str, sessions=chat.listing, new=chat.new)
            self.assertIn("Ask a question first", "".join(output))
            self.assertIn("* two", "".join(output))
            self.assertNotIn("private", "".join(output))

    def test_followup_uses_predicted_citation_and_no_gold_or_other_dialogue(self):
        cases = load_cases(Path("eval/nasa_followups_v1.jsonl"), "dev", True)
        fake = engine.Hit("123", "file", "pdf", "p. 1", "header\npredicted evidence", 1)
        with patch.object(engine, "retrieve", return_value=[fake]) as search:
            rows = measure(cases, 5, "resolved")
        self.assertEqual(len(rows), sum(c.turn > 1 for c in cases))
        self.assertIn("predicted evidence", search.call_args_list[2].args[0])
        for case, call in zip(cases, search.call_args_list[1:], strict=True):
            if case.turn == 1:
                self.assertEqual(call.args[0], case.question)
            self.assertNotIn(case.answer, call.args[0])
