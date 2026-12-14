"""Score an isolated 1353d9c worktree using this branch's evaluator."""
import argparse
import json
import subprocess
from pathlib import Path

import src.rag


def main(root: Path, split: str) -> None:
    revision = subprocess.check_output(["git", "-C", root, "rev-parse", "HEAD"], text=True).strip()
    if not revision.startswith("1353d9c"):
        raise SystemExit("Expected a detached 1353d9c worktree.")
    subprocess.run(["git", "-C", root, "diff", "--exit-code", "HEAD", "--", "src/rag"], check=True)

    # Load the original engine first, then restore the branch package for scoring.
    src.rag.__path__.insert(0, str(root / "src/rag"))
    from src.rag import engine
    src.rag.__path__.pop(0)
    from src.rag import evaluation
    from src.rag.ranking import Decision

    assert evaluation.engine is engine and engine.ROOT == root
    print(revision, engine.__file__, engine.DB_PATH, evaluation.__file__)
    # This revision only has the JSON manifest. The retriever itself is untouched.
    engine.read_manifest = lambda: json.loads(engine.MANIFEST_PATH.read_text())
    engine.decide = lambda question, hits: Decision.ANSWER  # main always answers
    for name, dataset in (("v1", "nasa_v1"), ("hard", "nasa_hard_v1")):
        evaluation.run_eval(Path(f"eval/{dataset}.jsonl"), split, 5, f"main-{name}-{split}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--split", choices=("dev", "heldout"), required=True)
    args = parser.parse_args()
    main(args.root.resolve(), args.split)
