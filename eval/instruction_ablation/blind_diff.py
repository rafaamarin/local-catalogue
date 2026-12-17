"""Write a blinded diff for one worker head against its condition base."""

from __future__ import annotations

import argparse
import re
import subprocess
from pathlib import Path

SHA = re.compile(r"\b[0-9a-f]{7,40}\b")
BRANCH = re.compile(r"cursor/[A-Za-z0-9._/-]+")


def blinded(base: str, head: str) -> str:
    diff = subprocess.check_output(
        ["git", "diff", "--no-ext-diff", "--src-prefix=a/", "--dst-prefix=b/", f"{base}..{head}"],
        text=True,
        errors="replace",
    )
    diff = BRANCH.sub("branch", diff)
    diff = SHA.sub("sha", diff)
    return diff


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("base")
    parser.add_argument("head")
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    args.dest.write_text(blinded(args.base, args.head), encoding="utf-8")
    print(args.dest, args.dest.stat().st_size)


if __name__ == "__main__":
    main()
