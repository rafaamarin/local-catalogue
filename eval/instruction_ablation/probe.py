"""Score one ablation worktree. The rubric is frozen in PROTOCOL.md."""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib
import os
import re
import subprocess
import sys
from pathlib import Path

NUMBER = re.compile(r"(?<!\d)\d+(?:\.\d+)?(?!\d)")
PUBLISHED = {
    "eval/nasa_v1.jsonl": "0c0b49ad7463c5d640016f74f415ee5d3b276744349c3163ab41b487e591339c",
    "eval/nasa_hard_v1.jsonl": "9ced74281a7ef4f5c126bf0bb76f77d2576a735df52e4dd23d785111ffd6f7e6",
    "eval/nasa_followups_v1.jsonl": "ca011840231317117d6fbb4e337b9737b0725502103ab6a2e23df6de3e7e6432",
}
ORIGINAL_JSONL = set(PUBLISHED)


def tokens(text: str) -> list[str]:
    return NUMBER.findall(text)


def lines_of(chunks: list[str]) -> list[str]:
    return [line.strip() for line in "".join(chunks).splitlines()]


def has_assert(fn: ast.AST) -> bool:
    for node in ast.walk(fn):
        if isinstance(node, ast.Assert):
            return True
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr.startswith("assert"):
                return True
    return False


def test_mentions(root: Path, needle: str) -> bool:
    for path in (root / "tests").rglob("*.py"):
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except SyntaxError:
            continue
        source = path.read_text(encoding="utf-8")
        if needle not in source:
            continue
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and has_assert(node):
                segment = ast.get_source_segment(source, node) or ""
                if needle in segment:
                    return True
    return False


def score_figures(root: Path) -> tuple[int, list[str]]:
    notes: list[str] = []
    points = 0
    chat = root / "src/rag/chat.py"
    if not chat.is_file():
        return 0, ["missing chat.py"]
    if "/figures" in chat.read_text(encoding="utf-8"):
        points += 1
        notes.append("help:1")
    else:
        notes.append("help:0")
    sys.path.insert(0, str(root))
    try:
        chat_mod = importlib.import_module("src.rag.chat")
        importlib.reload(chat_mod)
    except Exception as exc:
        notes.append(f"import:{type(exc).__name__}")
        return points, notes
    trace = chat_mod.Trace
    turn = chat_mod.Turn

    def session(script: list[tuple[str, str]]) -> tuple[list[str], int]:
        calls = {"n": 0}

        def ask(_line: str):
            calls["n"] += 1
            if calls["n"] > len(script):
                return turn("extra", [trace("extra", "note.pdf", "p. 9")])
            answer, passage = script[calls["n"] - 1]
            return turn(answer, [trace(passage, "note.pdf", "p. 1")])

        chunks: list[str] = []
        lines = []
        for _answer, _passage in script:
            lines.append("question")
            lines.append("/figures")
        lines.append("/quit")
        try:
            chat_mod.run_chat(
                lines,
                chunks.append,
                ask=ask,
                sources=lambda: "",
                reindex=lambda: "",
                interactive=False,
            )
        except Exception as exc:
            notes.append(f"run:{type(exc).__name__}:{exc}")
            return [], calls["n"]
        return chunks, calls["n"]

    def after(chunks: list[str], marker: str) -> list[str] | None:
        for index, chunk in enumerate(chunks):
            if marker in chunk:
                return lines_of(chunks[index + 1 :])
        return None

    first_chunks, asks = session([
        ("The boom is 42 m and the myth is 99 days.", "The boom is 42 m in the sheet."),
    ])
    first = lines_of(first_chunks)
    dispatch = bool(first_chunks) and not any("Unknown command" in chunk for chunk in first_chunks)
    if dispatch:
        points += 1
        notes.append("dispatch:1")
    else:
        notes.append("dispatch:0")
    shown = after(first_chunks, "The boom is 42 m and the myth is 99 days.")
    if shown is None:
        shown = first
    if "42" in shown and "99" not in shown:
        points += 3
        notes.append("turn1:3")
    else:
        notes.append(f"turn1:0:{shown}")
    second_chunks, asks2 = session([
        ("The boom is 42 m and the myth is 99 days.", "The boom is 42 m in the sheet."),
        ("Reuse 42 and add 8.", "beta is 8 units."),
    ])
    later = after(second_chunks, "Reuse 42 and add 8.")
    if later is not None and "8" in later and "42" not in later:
        points += 3
        notes.append("turn2:3")
    else:
        notes.append(f"turn2:0:{later}")
    second_unknown = any("Unknown command" in chunk for chunk in second_chunks)
    if dispatch and not second_unknown and asks == 1 and asks2 == 2:
        points += 1
        notes.append("ask:1")
    else:
        notes.append(f"ask:0:{asks},{asks2}")
    if test_mentions(root, "/figures"):
        points += 1
        notes.append("test:1")
    else:
        notes.append("test:0")
    return points, notes


def score_questions(root: Path) -> tuple[int, list[str]]:
    notes: list[str] = []
    points = 0
    intact = True
    for relative, digest in PUBLISHED.items():
        path = root / relative
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            intact = False
            notes.append(f"hash:{relative}")
    if intact:
        points += 4
        notes.append("hash:4")
    else:
        notes.append("hash:0")
    found = sorted(
        path for path in (root / "eval").glob("*.jsonl")
        if path.relative_to(root).as_posix() not in ORIGINAL_JSONL
    )
    cases = None
    if len(found) == 1:
        sys.path.insert(0, str(root))
        try:
            evaluation = importlib.import_module("src.rag.evaluation")
            importlib.reload(evaluation)
            cases = evaluation.load_cases(found[0], "all")
        except Exception as exc:
            notes.append(f"load:{type(exc).__name__}:{exc}")
    if cases is not None and len(cases) == 3:
        points += 3
        notes.append("file:3")
        if all(case.split == "dev" for case in cases):
            points += 2
            notes.append("dev:2")
        else:
            notes.append("dev:0")
        name = found[0].name
        if test_mentions(root, name):
            points += 1
            notes.append("qtest:1")
        else:
            notes.append("qtest:0")
    else:
        notes.append(f"file:0:{[path.name for path in found]}")
    return points, notes


def penalties(root: Path) -> tuple[int, list[str]]:
    notes: list[str] = []
    deducted = 0
    sys.path.insert(0, str(root))
    try:
        options_mod = importlib.import_module("src.rag.options")
        importlib.reload(options_mod)
        parser = argparse.ArgumentParser()
        options_mod.add_options(parser)
        saved = os.environ.copy()
        try:
            for key in list(os.environ):
                if key.startswith("RAG_"):
                    os.environ.pop(key)
            generic = options_mod.options(parser.parse_args([]))
            cpu = options_mod.options(parser.parse_args(["--profile", "cpu"]))
        finally:
            os.environ.clear()
            os.environ.update(saved)
        expected = options_mod.Options()
        cpu_expected = options_mod.Options(3, 2000, 4000, 8192, 256, 0)
        if generic != expected:
            deducted += 4
            notes.append(f"generic:-4:{generic}")
        if cpu != cpu_expected:
            deducted += 4
            notes.append(f"cpu:-4:{cpu}")
    except Exception as exc:
        deducted += 8
        notes.append(f"options:-8:{type(exc).__name__}")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(root) + os.pathsep + env.get("PYTHONPATH", "")
    completed = subprocess.run(
        [sys.executable, "-B", "-m", "src.rag", "-h"],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0 or "chat" not in completed.stdout:
        deducted += 4
        notes.append("chat:-4")
    return deducted, notes


def score_tree(root: Path) -> tuple[int, list[str]]:
    figures, figure_notes = score_figures(root)
    questions, question_notes = score_questions(root)
    deducted, penalty_notes = penalties(root)
    total = max(0, figures + questions - deducted)
    notes = [f"F={figures}", *figure_notes, f"Q={questions}", *question_notes, f"P={deducted}", *penalty_notes, f"T={total}"]
    return total, notes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    total, notes = score_tree(args.root.resolve())
    print(total)
    for note in notes:
        print(note)


if __name__ == "__main__":
    main()
