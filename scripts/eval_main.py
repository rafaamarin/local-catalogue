"""Score an isolated 1353d9c worktree using this branch's evaluator."""
import json
import subprocess
import sys
from pathlib import Path

import src.rag


def main(root: Path) -> None:
    revision = subprocess.check_output(["git", "-C", root, "rev-parse", "HEAD"], text=True).strip()
    if not revision.startswith("1353d9c"):
        raise SystemExit("Expected a detached 1353d9c worktree.")
    subprocess.run(["git", "-C", root, "diff", "--exit-code", "HEAD", "--", "src/rag"], check=True)

    # Load the original engine first, then restore the branch package for scoring.
    src.rag.__path__.insert(0, str(root / "src/rag"))
    from src.rag import engine
    src.rag.__path__.pop(0)
    from src.rag import evaluation

    assert evaluation.engine is engine and engine.ROOT == root
    print(revision, engine.__file__, engine.DB_PATH, evaluation.__file__)
    # This revision only has the JSON manifest. The retriever itself is untouched.
    engine.read_manifest = lambda: json.loads(engine.MANIFEST_PATH.read_text())
    for name, dataset in (("v1", "nasa_v1"), ("hard", "nasa_hard_v1")):
        for split in ("dev", "heldout"):
            evaluation.run_eval(Path(f"eval/{dataset}.jsonl"), split, 5, f"main-{name}-{split}")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
