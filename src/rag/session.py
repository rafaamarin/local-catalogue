"""Named, local conversations. Only the prompt window is disposable."""
from __future__ import annotations

import json
import re
import sqlite3
import uuid
from contextlib import contextmanager, closing
from pathlib import Path
from typing import TYPE_CHECKING

from src.rag.draft import Earlier, THREAD_CAP, fit_turns

if TYPE_CHECKING:
    from src.rag.engine import Hit


def source_hint(hit: Hit) -> str:
    body = hit.chunk_text.partition("\n")[2] or hit.chunk_text
    return " ".join(body.split())[:180]


_FOLLOW = re.compile(
    r"^(?:and|but|also|what about|how about|y|además)\b|"
    r"\b(?:it|its|them|their|they|those|there|that|these|then|he|she|his|her|"
    r"eso|esa|ese|esos|allí|ellos|ella)\b", re.I
)


def resolve(question: str, turns: list[Earlier]) -> str:
    """Anchor an elliptical question to its topic and latest cited passage."""
    if not turns or not _FOLLOW.search(question):
        return question
    topic = next((t for t in reversed(turns) if not _FOLLOW.search(t.question)), turns[0])
    hint = turns[-1].hint
    return " ".join(filter(None, (topic.question, hint, question)))


class Session:
    def __init__(self, path: Path, name: str | None, budget: int = THREAD_CAP):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.budget = budget
        self.name = name or self._generate()
        self._validate(self.name)
        self.turns: list[Earlier] = []
        with self._connect() as db:
            db.execute("CREATE TABLE IF NOT EXISTS sessions(name TEXT PRIMARY KEY)")
            db.execute("""CREATE TABLE IF NOT EXISTS turns(
                id INTEGER PRIMARY KEY, session TEXT, question TEXT, answer TEXT,
                cited TEXT, hint TEXT)""")
            db.execute("INSERT OR IGNORE INTO sessions VALUES (?)", (self.name,))
            rows = db.execute("""SELECT question, answer, cited, hint FROM turns
                                 WHERE session=? ORDER BY id DESC""", (self.name,))
            size = 0
            for q, a, ids, hint in rows:
                self.turns.append(Earlier(q, a, tuple(json.loads(ids)), hint))
                size += len(q) + len(a)
                if size >= budget:
                    break
        self.turns = fit_turns(self.turns[::-1], budget)

    @contextmanager
    def _connect(self):
        with closing(sqlite3.connect(self.path)) as db, db:
            yield db

    @staticmethod
    def _generate() -> str:
        return uuid.uuid4().hex[:12]

    @staticmethod
    def _validate(name: str) -> None:
        if not re.fullmatch(r"[\w.-]{1,80}", name):
            raise ValueError("Use letters, numbers, dots, underscores or dashes for a session.")

    def remember(self, turn: Earlier) -> None:
        with self._connect() as db:
            db.execute("""INSERT INTO turns(session, question, answer, cited, hint)
                          VALUES (?, ?, ?, ?, ?)""",
                       (self.name, turn.question, turn.answer, json.dumps(turn.cited), turn.hint))
        self.turns = fit_turns([*self.turns, turn], self.budget)

    def new(self, name: str = "") -> str:
        name = name or self._generate()
        self._validate(name)
        with self._connect() as db:
            try:
                db.execute("INSERT INTO sessions VALUES (?)", (name,))
            except sqlite3.IntegrityError:
                raise ValueError(f"Session exists. Resume with chat --session {name}") from None
        self.name, self.turns = name, []
        return f"Session · {name}"

    def listing(self) -> str:
        with self._connect() as db:
            rows = db.execute("""SELECT name, count(id) FROM sessions LEFT JOIN turns
                                 ON session=name GROUP BY name ORDER BY max(id) DESC""")
            return "\n".join(f"{'*' if name == self.name else ' '} {name} · {n} turns"
                             for name, n in rows)
