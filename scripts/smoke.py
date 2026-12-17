"""Exercise the installed catalog in fresh processes against a running writer."""
import os
import shlex
import sqlite3
import subprocess
import sys
import uuid
from pathlib import Path
from time import perf_counter

from src.rag.session import SESSION_DB


def run(*args: str, lines: str = "", evidence: int = 3000) -> str:
    cmd = [sys.executable, "-m", "src.rag", *args, "--k", "1",
           "--evidence-chars", str(evidence), "--max-tokens", "96", "--progress"]
    print("$", shlex.join(cmd))
    if lines:
        print("stdin", repr(lines))
    start = perf_counter()
    retrieve = answer = finished = None
    output = []
    with subprocess.Popen(cmd, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT) as proc:
        proc.stdin.write(lines)
        proc.stdin.close()
        for line in proc.stdout:
            now = perf_counter()
            if "retrieve ·" in line and retrieve is None:
                retrieve = now
            if "answer ·" in line:
                answer = now
            if answer and finished is None and "Read " in line:
                finished = now
            print(line, end="", flush=True)
            output.append(line)
        if proc.wait():
            raise SystemExit("Catalog command failed.")
    elapsed = perf_counter() - start
    text = "".join(output)
    if not (retrieve and answer and finished) or "model did not answer" in text:
        raise SystemExit("No writer completion.")
    print(f"\nSearch + read {answer-retrieve:.3f}s · writer round trip {finished-answer:.3f}s · process {elapsed:.3f}s")
    return text


def smoke(images: bool = False) -> None:
    name = "smoke"
    db = Path(SESSION_DB)
    if db.exists():
        with sqlite3.connect(db) as con:
            if con.execute("SELECT 1 FROM sessions WHERE name=?", (name,)).fetchone():
                name += "-" + uuid.uuid4().hex[:8]
    os.environ.update(NO_COLOR="1", NO_PROXY="127.0.0.1", RAG_IMAGES="0")
    run("draft", "How many batteries keep Hubble running during an eclipse?")
    comparison = run("draft", "Compare squid fishing in the Java Sea and Bakken oil drilling at night.",
                     evidence=6000)
    if "[1] Read" not in comparison or "[2] Read" not in comparison:
        raise SystemExit("Comparison did not read a second source.")
    seed = "Which waters north of Surabaya are dotted with lights?"
    run("chat", "--session", name, lines=seed + "\n/quit\n")
    resumed = run("chat", "--session", name,
                  lines="/thread\nWhat were those boats trying to lure with the lights?\n/quit\n")
    if seed not in resumed:
        raise SystemExit("Session did not resume.")
    if images:
        figure = run("draft", "In the Persian Gulf Moon photographs, what changes between "
                     "the full Moon and new Moon?", "--images", "1")
        if "Image · p. 69" not in figure or "text only" in figure:
            raise SystemExit("Expected the Persian Gulf picture on PDF page 69 to be accepted.")


if __name__ == "__main__":
    smoke(images="--images" in sys.argv)
