"""Launch the notebook TUI: python -m src.notebook [path.db]"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.notebook.app import run
from src.notebook.guard import WriterAlreadyRunning, refuse_if_writer_up
from src.notebook.schema import connect, create_schema


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m src.notebook")
    parser.add_argument(
        "db",
        nargs="?",
        type=Path,
        default=Path("notebook.db"),
        help="SQLite notebook file",
    )
    args = parser.parse_args()
    try:
        refuse_if_writer_up()
    except WriterAlreadyRunning as exc:
        raise SystemExit(str(exc)) from None
    path = args.db
    fresh = not path.exists()
    if fresh:
        path.parent.mkdir(parents=True, exist_ok=True)
        conn = connect(path)
        try:
            create_schema(conn)
        finally:
            conn.close()
    run(path)


if __name__ == "__main__":
    main()
