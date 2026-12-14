"""Named, local conversations. Only the prompt window is disposable."""
from __future__ import annotations

import json
import os
import re
import sqlite3
import uuid
from contextlib import contextmanager, closing
from pathlib import Path
from typing import TYPE_CHECKING

from filelock import FileLock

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


_SCHEMA = 1
_TIMEOUT = 3
_LEGACY = {
    "sessions": (("name", "TEXT", 1),),
    "turns": (("id", "INTEGER", 1), ("session", "TEXT", 0),
              ("question", "TEXT", 0), ("answer", "TEXT", 0), ("cited", "TEXT", 0),
              ("hint", "TEXT", 0)),
}
_TURN_COLUMNS = {
    "request_id": "TEXT",
    "search_text": "TEXT",
    "snapshot_id": "TEXT",
    "kind": "TEXT",
    "refs": "TEXT",
}


def _version(db):
    return db.execute("PRAGMA user_version").fetchone()[0]


def _schema(db):
    tables = db.execute("SELECT name FROM sqlite_schema WHERE type='table'").fetchall()
    if any(name not in _LEGACY for name, in tables):
        raise ValueError("Unsupported session database layout.")
    return {name: tuple((row[1], row[2], row[5]) for row in db.execute(f"PRAGMA table_info({name})"))
            for name, in tables}


def _backup(db, target: Path) -> None:
    fd = os.open(target, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    os.close(fd)
    try:
        with closing(sqlite3.connect(target, timeout=_TIMEOUT)) as saved, saved:
            db.backup(saved)
            if saved.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
                raise ValueError("Session backup failed its integrity check.")
    except BaseException:
        target.unlink(missing_ok=True)
        raise


def migrate(db, path: Path) -> None:
    version = _version(db)
    layout = _schema(db)
    current = {**_LEGACY, "turns": _LEGACY["turns"] + tuple(
        (name, kind, 0) for name, kind in _TURN_COLUMNS.items())}
    if version == _SCHEMA and layout == current:
        return
    if version != 0 or layout not in ({}, _LEGACY):
        raise ValueError("Unsupported session database schema.")
    if layout:
        _backup(db, path.with_name(f"{path.name}.backup-{uuid.uuid4().hex}"))
    with db:
        db.execute("BEGIN IMMEDIATE")
        if _version(db) != version or _schema(db) != layout:
            raise ValueError("Session database changed during migration. Retry.")
        if not layout:
            db.execute("CREATE TABLE sessions(name TEXT PRIMARY KEY)")
            db.execute("""CREATE TABLE turns(
                id INTEGER PRIMARY KEY, session TEXT, question TEXT, answer TEXT,
                cited TEXT, hint TEXT)""")
        for name, kind in _TURN_COLUMNS.items():
            db.execute(f"ALTER TABLE turns ADD COLUMN {name} {kind}")
        db.execute("""UPDATE turns SET request_id='legacy-' || id, search_text=question,
                   kind='legacy', refs='[]'""")
        db.execute("CREATE UNIQUE INDEX turns_request ON turns(session, request_id)")
        db.execute("CREATE INDEX turns_session_id ON turns(session, id)")
        db.execute(f"PRAGMA user_version={_SCHEMA}")


class Session:
    def __init__(self, path: Path, name: str | None, budget: int = THREAD_CAP):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.budget = budget
        self.name = name or self._generate()
        self._validate(self.name)
        self.turns: list[Earlier] = []
        with FileLock(path.with_suffix(".maintenance.lock"), timeout=_TIMEOUT):
            with self._connect() as db:
                migrate(db, path)
        with self._connect() as db:
            db.execute("INSERT OR IGNORE INTO sessions VALUES (?)", (self.name,))
            rows = db.execute("""SELECT question, answer, cited, hint, kind FROM turns
                                 WHERE session=? ORDER BY id DESC""", (self.name,))
            size = 0
            for q, a, ids, hint, kind in rows:
                self.turns.append(Earlier(q, a, tuple(json.loads(ids)), hint if kind != "legacy" else ""))
                size += len(q) + len(a)
                if size >= budget:
                    break
        self.turns = fit_turns(self.turns[::-1], budget)

    @contextmanager
    def _connect(self):
        with closing(sqlite3.connect(self.path, timeout=_TIMEOUT)) as db, db:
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
            db.execute("""INSERT INTO turns(session, question, answer, cited, hint,
                          request_id, search_text, kind, refs) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                       (self.name, turn.question, turn.answer, json.dumps(turn.cited), turn.hint,
                        uuid.uuid4().hex, turn.question, "cited" if turn.cited else "uncited", "[]"))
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
