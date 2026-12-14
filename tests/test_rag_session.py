import sqlite3
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from src.rag import engine
from src.rag.chat import Turn, Trace, run_chat
from src.rag.draft import earlier_block
from src.rag.evaluation import load_cases, measure
from src.rag.session import Earlier, Session, SessionConflict, SessionDamaged, maintain, resolve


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

    def test_two_threads_same_head_one_commit_one_visible_conflict(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sessions.db"
            Session(path, "orbit")
            barrier = threading.Barrier(2, timeout=5)
            outcomes = []
            def write(label):
                session = Session(path, "orbit")
                request = session.begin()
                barrier.wait()
                try:
                    session.remember(Earlier(label, label, ()), request)
                    outcomes.append(("committed", label))
                except SessionConflict:
                    outcomes.append(("conflict", session.turns[-1].answer))

            workers = [threading.Thread(target=write, args=(label,)) for label in ("a", "b")]
            for worker in workers:
                worker.start()
            for worker in workers:
                worker.join(timeout=6)
            winner = Session(path, "orbit").turns
            self.assertEqual(len(winner), 1)
            self.assertCountEqual(outcomes, [("conflict", winner[0].answer),
                                            ("committed", winner[0].answer)])

    def test_duplicate_request_after_restart_is_idempotent(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sessions.db"
            session = Session(path, "orbit")
            request = session.begin()
            Session(path, "other").remember(Earlier("independent", "saved", ()))
            session.remember(Earlier("question", "answer", ()), request)
            reopened = Session(path, "orbit")
            reopened.remember(Earlier("different", "do not replace", ()), request)
            self.assertEqual([turn.answer for turn in reopened.turns], ["answer"])
            self.assertEqual(Session(path, "other").turns[0].answer, "saved")

    def test_kill_before_commit_and_after_commit_before_acknowledgement(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sessions.db"
            Session(path, "orbit")
            code = """
import os
import sqlite3
import sys
from pathlib import Path
from src.rag.session import Earlier, Request, Session
session = Session(Path(sys.argv[1]), "orbit")
point = sys.argv[2]
request = Request("orbit", 0, "fixed-request")
connect = sqlite3.connect
def instrument(*args, **kwargs):
    db = connect(*args, **kwargs)
    def trace(sql):
        if sql.upper() == "COMMIT":
            os._exit(41)
    db.set_trace_callback(trace)
    return db
if point == "before":
    sqlite3.connect = instrument
else:
    session.refresh = lambda: os._exit(42)
session.remember(Earlier("question", "committed answer", ()), request)
"""
            before = subprocess.run([sys.executable, "-c", code, str(path), "before"], timeout=10)
            self.assertEqual(before.returncode, 41)
            self.assertEqual(Session(path, "orbit").turns, [])
            after = subprocess.run([sys.executable, "-c", code, str(path), "after"], timeout=10)
            self.assertEqual(after.returncode, 42)
            from src.rag.session import Request
            reopened = Session(path, "orbit")
            reopened.remember(Earlier("question", "ignored replay", ()), Request("orbit", 0, "fixed-request"))
            self.assertEqual([turn.answer for turn in reopened.turns], ["committed answer"])

    def test_bad_cited_json_keeps_other_turns(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sessions.db"
            session = Session(path, "orbit")
            session.remember(Earlier("first", "first answer", ("c1",), "first hint"))
            session.remember(Earlier("second", "second answer", ("c2",), "unsafe hint"))
            with sqlite3.connect(path) as db:
                db.execute("UPDATE turns SET cited='[' WHERE id=2")
            with self.assertWarnsRegex(UserWarning, "malformed"):
                recovered = Session(path, "orbit")
            self.assertEqual([turn.answer for turn in recovered.turns],
                             ["first answer", "second answer"])
            self.assertEqual(recovered.turns[-1].cited, ())
            self.assertEqual(recovered.turns[-1].hint, "")

    def test_zero_byte_and_truncated_session_are_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sessions.db"
            Session(path, "orbit").remember(Earlier("question", "saved", ()))
            for content in (path.read_bytes()[:512], b""):
                path.write_bytes(content)
                with self.assertRaisesRegex(SessionDamaged, "preserved"):
                    Session(path, "orbit")
                self.assertEqual(path.read_bytes(), content)

    def test_restore_verified_backup_reopens_last_committed_turn(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sessions.db"
            backup = path.with_name("backup.db")
            Session(path, "orbit").remember(Earlier("question", "private answer", ()))
            maintain(path, backup, restore=False)
            path.write_bytes(b"damaged")
            with patch.object(Path, "replace", side_effect=InterruptedError):
                with self.assertRaises(InterruptedError):
                    maintain(path, backup, restore=True)
            self.assertEqual(path.read_bytes(), b"damaged")
            self.assertIn("last turn 1", maintain(path, backup, restore=True))
            self.assertEqual(Session(path, "orbit").turns[0].answer, "private answer")
            self.assertTrue(any(saved.read_bytes() == b"damaged"
                                for saved in path.parent.glob("*.recovery-*/sessions.db")))

    def test_locked_db_is_not_corruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sessions.db"
            Session(path, "orbit")
            with sqlite3.connect(path) as db, patch("src.rag.session._TIMEOUT", .05):
                db.execute("BEGIN EXCLUSIVE")
                with self.assertRaisesRegex(RuntimeError, "busy"):
                    Session(path, "orbit")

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
            self.assertIn("topic 5", resolve("And what caused it?", chat.turns))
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

    def test_shown_answers_survive_resume_as_context_only(self):
        from io import StringIO
        from src.rag.__main__ import _chat_turn, _interactive_chat
        from src.rag.draft import Completion
        from src.rag.options import Options

        question = "How many stars does Alpha count?"
        followup = "How many stars does Beta count?"
        alpha = engine.Hit("alpha", "stars.pdf", "pdf", "p. 1", "Alpha counts 11 stars.", .9)
        beta = engine.Hit("beta", "stars.pdf", "pdf", "p. 2", "Beta counts 22 stars.", .9)
        with (tempfile.TemporaryDirectory() as tmp,
              patch("src.rag.__main__.__file__", str(Path(tmp) / "src/rag/__main__.py")),
              patch.object(engine, "read_manifest", return_value={}),
              patch.object(engine, "require_current_index"),
              patch.object(engine, "retrieve") as retrieve,
              patch.object(engine, "file_chunks") as chunks,
              patch("src.rag.__main__.complete_chat") as writer):
            path = Path(tmp) / "rag_index/sessions.sqlite3"
            path.parent.mkdir()
            path.with_name("catalog.duckdb").touch()
            for kind, completion, cited in (
                ("uncited", Completion("Alpha has 11 stars."), ()),
                ("excerpt", Completion("Alpha has 22 stars [1]."), ()),
                ("mixed", Completion("Alpha has 11 stars [1]. They shine brightly."), ("alpha",)),
                ("cited", Completion("Alpha has 11 stars [1].", "length"), ("alpha",)),
            ):
                with self.subTest(kind=kind):
                    retrieve.return_value = chunks.return_value = [alpha]
                    writer.return_value = completion
                    turn = _chat_turn(question, recall=Session(path, kind))
                    shown = turn.text.split("\nExplanation\n")[1]
                    reopened = Session(path, kind)
                    turn_id, saved = reopened.history()[0]
                    self.assertEqual((saved.kind, saved.answer, saved.cited), (kind, shown, cited))
                    self.assertEqual(reopened.turns, [saved])

                    retrieve.return_value = chunks.return_value = [beta]
                    writer.return_value = Completion("Beta counts 11 stars [1].")
                    commands = f"/resume {kind}\n/last\n/history\n/thread\n{followup}\n"
                    with (patch("sys.stdin", StringIO(commands)),
                          patch("sys.stdout", new_callable=StringIO) as output):
                        _interactive_chat("other", Options())
                    # No live references in this catalog. Even a stored slot cannot supply evidence.
                    window = f"Earlier:\nQuestion: {question}\nAnswer: {shown}\nCited:"
                    self.assertIn(f"Question: {question}\n{shown}\n"
                                  f"Turn {turn_id} · {kind}\nQuestion: {question}\n{shown}\n{window}\n",
                                  output.getvalue())
                    self.assertEqual(writer.call_args.args[1].partition(f"\n\nQuestion: {followup}")[0], window)
                    self.assertEqual(reopened.latest().answer, "Closest excerpt\nBeta counts 22 stars.")

    def test_missing_saved_answers_are_marked_only_on_read(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sessions.db"
            session = Session(path, "orbit")
            session.remember(Earlier("first", "", ()))
            session.remember(Earlier("second", "saved", ()))
            with sqlite3.connect(path) as db:
                db.execute("UPDATE turns SET answer=NULL WHERE question='second'")
            reopened = Session(path, "orbit")
            self.assertEqual([turn.answer for turn in reopened.turns], ["[No answer recorded]"] * 2)
            with sqlite3.connect(path) as db:
                self.assertEqual(db.execute("SELECT answer FROM turns ORDER BY id").fetchall(),
                                 [("",), (None,)])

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

    def test_style_suffixes_share_queries_hits_and_cache_key(self):
        from src.rag.__main__ import _chat_turn
        from src.rag.draft import Completion

        bare = "What stores Hubble's power?"
        styled = bare + " Answer in one sentence ending with the passage number in brackets, like [1]."
        hit = engine.Hit("c", "facts.pdf", "pdf", "p. 2", "Large batteries store Hubble's power.", .8)
        with (tempfile.TemporaryDirectory() as temp,
              patch.object(engine, "retrieve", return_value=[hit]) as search,
              patch.object(engine, "file_chunks", return_value=[hit]),
              patch("src.rag.__main__.complete_chat", return_value=Completion(
                  "Batteries store Hubble's power [1].")) as writer):
            session = Session(Path(temp) / "sessions.db", "orbit")
            first = _chat_turn(bare)
            second = _chat_turn(styled, recall=session)
            self.assertEqual(first.traces, second.traces)
            self.assertEqual([call.args[0] for call in search.call_args_list], [bare, bare])
            self.assertIn(styled, writer.call_args.args[1])
            self.assertEqual(session.latest().question, styled)
            self.assertEqual(session.latest().search_text, bare)

    def test_literal_citation_question_and_identifiers_are_preserved(self):
        from src.rag.session import split_query

        for question in ("What do citations like [1] mean?", "What is DOI 10.1000/ABC?",
                         'What does "Cite the passage like [1]." mean?',
                         "What are its limits? Use only page 2 of the HST fact sheet.",
                         "Who wrote it? Cite the source NASA-113."):
            self.assertEqual(split_query(question).search_text, question)
        self.assertEqual(split_query("What stores power? Cite the passage like [1].").search_text,
                         "What stores power?")

    def test_each_one_same_after_process_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sessions.db"
            session = Session(path, "orbit")
            session.remember(Earlier("What do the four reaction wheels on Hubble do?",
                                     "Unverified explanation.", (), kind="uncited"))
            Session(path, "orbit").remember(Earlier("Find the unrelated cloud.", "Failed.", (), kind="error"))
            code = """
import sys
from pathlib import Path
from src.rag.session import Session, resolve
s = Session(Path(sys.argv[1]), "orbit")
print(resolve("How much does each one weigh?", s.turns))
"""
            replay = subprocess.run([sys.executable, "-c", code, str(path)],
                                    check=True, capture_output=True, text=True)
            result = replay.stdout.strip()
            self.assertTrue(result.startswith("How much does each one weigh?"))
            self.assertIn("reaction wheels on Hubble", result)
            self.assertNotIn("cloud", result)

    def test_topic_switch_and_zero_history_ignore_hints(self):
        question = "And what are Saturn's rings made of?"
        turns = [Earlier("What does Hubble weigh?", "27,000 pounds.", ("c",), "old weight")]
        self.assertEqual(resolve(question, turns), question)
        follow = "How much does each one weigh?"
        self.assertEqual(resolve(follow, []), follow)
        old = Earlier("How big is Hubble compared to a school bus?", "", ())
        orbit = "How far above Earth does it orbit?"
        self.assertEqual(resolve(orbit, [old]), orbit + " Hubble")

    def test_new_attribute_displaces_old_answer(self):
        from src.rag.__main__ import _chat_turn
        from src.rag.draft import Completion

        hit = engine.Hit("wheel", "hst.pdf", "pdf", "p. 2",
                         "Hubble has four 100-pound reaction wheels. They turn the telescope.", .9)
        with (tempfile.TemporaryDirectory() as temp,
              patch.object(engine, "retrieve", return_value=[hit]) as search,
              patch.object(engine, "file_chunks", return_value=[hit]),
              patch("src.rag.__main__.complete_chat", return_value=Completion(
                  "They turn the telescope [1].")) as writer):
            path = Path(temp) / "sessions.db"
            session = Session(path, "orbit")
            session.remember(Earlier("What do the reaction wheels do?", "They turn the telescope [1].",
                                     ("wheel",), kind="cited"))
            turn = _chat_turn("How much does each one weigh?", recall=Session(path, "orbit"))
            self.assertIn("react", search.call_args.args[0])
            self.assertIn("Resolved subject", writer.call_args.args[1])
            self.assertIn("100-pound", writer.call_args.args[1])
            self.assertIn("Closest excerpt", turn.text)

    def test_followup_uses_topic_without_predicted_citation_or_gold(self):
        cases = load_cases(Path("eval/nasa_followups_v1.jsonl"), "dev", True)
        fake = engine.Hit("123", "file", "pdf", "p. 1", "header\npredicted evidence", 1)
        with patch.object(engine, "retrieve", return_value=[fake]) as search:
            rows = measure(cases, 5, "resolved")
        self.assertEqual(len(rows), sum(c.turn > 1 for c in cases))
        self.assertNotIn("predicted evidence", search.call_args_list[2].args[0])
        self.assertIn("Surabaya", search.call_args_list[2].args[0])
        for case, call in zip(cases, search.call_args_list[1:], strict=True):
            if case.turn == 1:
                self.assertEqual(call.args[0], case.question)
            self.assertNotIn(case.answer, call.args[0])
