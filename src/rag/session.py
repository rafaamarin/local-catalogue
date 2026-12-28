"""Named, local conversations. Only the prompt window is disposable."""
from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
import warnings
import sqlite3
import uuid
from contextlib import contextmanager, closing
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from filelock import FileLock, Timeout

from src.rag.draft import Earlier, SourceRef, THREAD_CAP, fit_turns

if TYPE_CHECKING:
    from src.rag.engine import Hit


SESSION_DB = Path("rag_index/sessions.sqlite3")


def session_db(root: Path) -> Path:
    return Path(root) / SESSION_DB


_FORMAT_SUFFIX = re.compile(
    r"(?<=[?!.])\s+(?:"
    r"cite (?:it|(?:the |your )?(?:passages?|sources?)|(?:using )?passage numbers)"
    r"(?: (?:in brackets|like \[\d+\]|as \[\d+\]))?"
    r"|(?:answer|respond|reply) in (?:one|two|three|[1-3]|a single) sentences?"
    r"(?: (?:ending with|with) (?:the )?passage numbers? in brackets(?:, like \[\d+\])?)?"
    r")\.?\s*\Z", re.I,
)


@dataclass(frozen=True)
class Query:
    original: str
    search_text: str


def split_query(question: str) -> Query:
    search = question.strip()
    while match := _FORMAT_SUFFIX.search(search):
        search = search[:match.start()]
    return Query(question, search)


def source_hint(hit: Hit) -> str:
    body = hit.chunk_text.partition("\n")[2] or hit.chunk_text
    return " ".join(body.split())[:180]


_ADDITIVE = re.compile(r"^(?:and|but|also|what about|how about|y|además)\b", re.I)
_ANAPHOR = re.compile(
    r"\b(?:it|its|them|their|they|those|that|these|then|he|she|his|her|each one|"
    r"eso|esa|ese|esos|allí|ellos|ella)\b|\bhow many (?:are|were) there\b", re.I,
)
_TOPIC_OPENING = re.compile(
    r"^(?:what(?: (?:do|did|does|is|are|was|were))?|which|when (?:did|does|do)|"
    r"how (?:big|far|heavy|old|high|long|much|many) (?:is|are|was|were|does|do)|"
    r"where (?:is|are|was|were|did)|why (?:does|do|did))\s+", re.I,
)
_ENTITY = re.compile(r"\b[A-Z][a-zA-Z]+(?:['’]s)?\b|\b[A-Z]{2,}\b")


def _dependent(question: str) -> bool:
    prefix = _ADDITIVE.match(question)
    clause = question[prefix.end():].strip() if prefix else question
    pronoun = _ANAPHOR.search(clause)
    if pronoun:
        opening = clause[:pronoun.start()]
        # An auxiliary directly before the pronoun identifies it as the subject,
        # even when an earlier phrase includes a place or other named entity.
        if re.search(r"\b(?:is|are|was|were|does|did|do|has|have|can|will|would)\s+$", opening, re.I):
            return True
        opening = _TOPIC_OPENING.sub("", opening).strip()
        opening = re.sub(r"^(?:what|which|when|where|how|why|who)\b", "", opening, flags=re.I)
        return not _ENTITY.search(opening)
    return bool(prefix and len(clause.split()) <= 4)


def subject_for(question: str, turns: list[Earlier]) -> str:
    """Find an earlier subject without treating a previous answer as evidence."""
    if not _dependent(question):
        return ""
    eligible = [turn for turn in turns if turn.kind not in ("error", "insufficient", "finding")]
    topics = [(turn, split_query(turn.question).search_text) for turn in eligible]
    for _, topic in reversed(topics):
        if not _dependent(topic):
            subject = _TOPIC_OPENING.sub("", topic).strip(" ?.!")
            subject = re.split(r"\s+(?:compared (?:with|to)|while)\s+", subject, maxsplit=1, flags=re.I)[0]
            subject = re.sub(r"\s+(?:do|did|does)$", "", subject, flags=re.I)
            return subject
    return ""


def resolve(question: str, turns: list[Earlier]) -> str:
    subject = subject_for(question, turns)
    return f"{question} {subject}" if subject else question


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


_CURRENT = {**_LEGACY, "turns": _LEGACY["turns"] + tuple(
    (name, kind, 0) for name, kind in _TURN_COLUMNS.items())}


def migrate(db, path: Path) -> None:
    version = _version(db)
    layout = _schema(db)
    if version == _SCHEMA and layout == _CURRENT:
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


class SessionDamaged(RuntimeError):
    def __init__(self, path: Path):
        super().__init__(f"Session database damaged and preserved at {path}. "
                         "Use chat --restore-from with a verified backup.")


def _maintenance(path: Path):
    return FileLock(path.with_suffix(".maintenance.lock"), timeout=_TIMEOUT)


@contextmanager
def _db_errors(path: Path):
    try:
        yield
    except Timeout:
        raise RuntimeError("Session database is busy. Retry shortly.") from None
    except sqlite3.Error as exc:
        code = getattr(exc, "sqlite_errorcode", 0) & 255
        if code in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
            raise RuntimeError("Session database is busy. Retry shortly.") from None
        if code in (sqlite3.SQLITE_CORRUPT, sqlite3.SQLITE_NOTADB):
            raise SessionDamaged(path) from None
        if code in (sqlite3.SQLITE_PERM, sqlite3.SQLITE_READONLY, sqlite3.SQLITE_CANTOPEN):
            raise RuntimeError(f"Cannot access session database at {path}.") from None
        raise


def _text_array(raw: str) -> tuple[str, ...]:
    items = json.loads(raw)
    if not isinstance(items, list) or not all(isinstance(item, str) for item in items):
        raise ValueError("Expected an array of text values")
    return tuple(items)


def _check_existing(path: Path) -> None:
    if path.exists() and path.stat().st_size == 0:
        raise SessionDamaged(path)


@contextmanager
def active_chat(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with _db_errors(path), _maintenance(path):
        lease = FileLock(path.with_name(f"{path.name}.chat-{uuid.uuid4().hex}.lock"))
        lease.acquire()
    try:
        yield
    finally:
        with _maintenance(path):
            lease.release()
            Path(lease.lock_file).unlink(missing_ok=True)


def maintain(path: Path, other: Path, *, restore: bool) -> str:
    if path.resolve() == other.resolve():
        raise ValueError("Choose a separate file for the session backup.")
    path.parent.mkdir(parents=True, exist_ok=True)
    source = other if restore else path
    with _db_errors(source), _maintenance(path):
        if restore:
            for marker in path.parent.glob(f"{path.name}.chat-*.lock"):
                try:
                    with FileLock(marker, timeout=0):
                        pass
                except Timeout:
                    raise ValueError("Close other chats before restoring sessions.") from None
                marker.unlink(missing_ok=True)
        _check_existing(source)
        if not source.is_file():
            raise ValueError(f"Session database missing at {source}.")
        with tempfile.TemporaryDirectory(dir=path.parent) as temp:
            target = Path(temp) / path.name if restore else other
            with closing(sqlite3.connect(source.resolve().as_uri() + "?mode=ro", uri=True,
                                         timeout=_TIMEOUT)) as db:
                if _version(db) != _SCHEMA or _schema(db) != _CURRENT:
                    raise ValueError("Unsupported session backup schema.")
                _backup(db, target)
            with closing(sqlite3.connect(target)) as checked:
                last = checked.execute("SELECT coalesce(max(id), 0) FROM turns").fetchone()[0]
            if restore:
                with target.open("r+b") as staged:
                    os.fsync(staged.fileno())
                family = [path, *(path.with_name(path.name + suffix)
                                  for suffix in ("-wal", "-shm", "-journal"))]
                if any(file.exists() for file in family):
                    preserved = path.parent / f"{path.name}.recovery-{uuid.uuid4().hex}"
                    preserved.mkdir(mode=0o700)
                    for file in family:
                        if file.exists():
                            shutil.copyfile(file, preserved / file.name)
                    for sidecar in family[1:]:
                        sidecar.unlink(missing_ok=True)
                target.replace(path)
    return f"Session {'restored' if restore else 'backup saved'} · last turn {last}."


@dataclass(frozen=True)
class Request:
    session: str
    head: int
    id: str


class SessionConflict(RuntimeError):
    def __init__(self):
        super().__init__("Session changed. Ask again.")


class Session:
    def __init__(self, path: Path, name: str | None, budget: int = THREAD_CAP):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.budget = budget
        self.name = name or self._generate()
        self._validate(self.name)
        self.turns: list[Earlier] = []
        self._warned: set[int] = set()
        with _db_errors(path), _maintenance(path):
            _check_existing(path)
            with closing(sqlite3.connect(path, timeout=_TIMEOUT)) as db:
                migrate(db, path)
        with self._connect() as db:
            self.resumed = db.execute("INSERT OR IGNORE INTO sessions VALUES (?)", (self.name,)).rowcount == 0
        self.refresh()

    def _head(self, db) -> int:
        return db.execute("SELECT coalesce(max(id), 0) FROM turns WHERE session=?",
                          (self.name,)).fetchone()[0]

    _SELECT = "SELECT id, question, answer, cited, hint, kind, refs, snapshot_id, search_text FROM turns"

    def _turn(self, row) -> Earlier:
        row_id, question, answer, ids, hint, kind, raw_refs, snapshot, search_text = row
        try:
            cited = _text_array(ids)
            items = json.loads(raw_refs)
            if not isinstance(items, list):
                raise ValueError("Expected a source array")
            refs = tuple(SourceRef(**item) for item in items)
            if any(type(ref.slot) is not int or ref.slot != slot or
                   any(not isinstance(value, str) for key, value in asdict(ref).items() if key != "slot")
                   for slot, ref in enumerate(refs, 1)):
                raise ValueError("Invalid source reference")
        except (TypeError, ValueError):
            cited, hint, refs = (), "", ()
            if row_id not in self._warned:
                warnings.warn(f"Session turn {row_id} has malformed references.", stacklevel=2)
                self._warned.add(row_id)
        return Earlier(question, answer or "[No answer recorded]", cited, hint if kind == "cited" else "",
                       kind, refs, snapshot, search_text)

    def history(self, before: int | None = None, limit: int = 10) -> list[tuple[int, Earlier]]:
        if before is not None and not 0 < before <= 2**63 - 1:
            raise ValueError("Use a positive turn ID with /history.")
        with self._connect() as db:
            rows = db.execute(self._SELECT + """ WHERE session=? AND (? IS NULL OR id<?)
                                                ORDER BY id DESC LIMIT ?""",
                              (self.name, before, before, limit)).fetchall()
        return [(row[0], self._turn(row)) for row in rows]

    def latest(self) -> Earlier | None:
        page = self.history(limit=1)
        return page[0][1] if page else None

    def _window(self, db, name: str) -> list[Earlier]:
        turns = []
        if self.budget > 0:
            rows = db.execute(self._SELECT + " WHERE session=? ORDER BY id DESC", (name,))
            size = 0
            for row in rows:
                turn = self._turn(row)
                turns.append(turn)
                size += len(turn.question) + len(turn.answer)
                if size >= self.budget:
                    break
        return fit_turns(turns[::-1], self.budget)

    def refresh(self) -> int:
        with self._connect() as db:
            db.execute("BEGIN")
            head = self._head(db)
            self.turns = self._window(db, self.name)
        return head

    def resume(self, name: str) -> str:
        self._validate(name)
        with self._connect() as db:
            db.execute("BEGIN")
            if not db.execute("SELECT 1 FROM sessions WHERE name=?", (name,)).fetchone():
                raise ValueError(f"No local session named {name}.")
            turns = self._window(db, name)
            count = db.execute("SELECT count(*) FROM turns WHERE session=?", (name,)).fetchone()[0]
        self.name, self.turns, self.resumed = name, turns, True
        return f"Resumed {name} · {count} turns"

    def banner(self) -> str:
        with self._connect() as db:
            count = db.execute("SELECT count(*) FROM turns WHERE session=?", (self.name,)).fetchone()[0]
        return f"{'Resumed' if self.resumed else 'New session'} {self.name} · {count} turns"

    def begin(self) -> Request:
        return Request(self.name, self.refresh(), uuid.uuid4().hex)

    @contextmanager
    def _connect(self):
        with _db_errors(self.path), _maintenance(self.path):
            _check_existing(self.path)
            uri = self.path.resolve().as_uri() + "?mode=rw"
            with closing(sqlite3.connect(uri, uri=True, timeout=_TIMEOUT)) as db, db:
                yield db

    @staticmethod
    def _generate() -> str:
        return uuid.uuid4().hex[:12]

    @staticmethod
    def _validate(name: str) -> None:
        if not re.fullmatch(r"[\w.-]{1,80}", name):
            raise ValueError("Use letters, numbers, dots, underscores or dashes for a session.")

    def remember(self, turn: Earlier, request: Request | None = None) -> None:
        request = request or self.begin()
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            duplicate = db.execute("SELECT 1 FROM turns WHERE session=? AND request_id=?",
                                   (request.session, request.id)).fetchone()
            conflict = request.session != self.name or (not duplicate and self._head(db) != request.head)
            if not duplicate and not conflict:
                db.execute("""INSERT INTO turns(session, question, answer, cited, hint,
                              request_id, search_text, kind, refs, snapshot_id) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                           (self.name, turn.question, turn.answer, json.dumps(turn.cited), turn.hint,
                            request.id, turn.search_text or turn.question, turn.kind or ("cited" if turn.cited else "uncited"),
                            json.dumps([asdict(ref) for ref in turn.refs]), turn.snapshot_id))
        self.refresh()
        if conflict:
            raise SessionConflict()

    def new(self, name: str = "") -> str:
        name = name or self._generate()
        self._validate(name)
        with self._connect() as db:
            try:
                db.execute("INSERT INTO sessions VALUES (?)", (name,))
            except sqlite3.IntegrityError:
                raise ValueError(f"Session exists. Resume with chat --session {name}") from None
        self.name, self.turns, self.resumed = name, [], False
        return f"Session · {name}"

    def listing(self) -> str:
        with self._connect() as db:
            rows = db.execute("""SELECT name, count(id) FROM sessions LEFT JOIN turns
                                 ON session=name GROUP BY name ORDER BY max(id) DESC""")
            return "\n".join(f"{'*' if name == self.name else ' '} {name} · {n} turns"
                             for name, n in rows)
