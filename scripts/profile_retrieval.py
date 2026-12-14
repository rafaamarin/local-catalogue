"""Dev-only wall time breakdown. PYTHONPATH selects the checkout under test."""
import json
import math
import statistics
import tempfile
import time
from collections import defaultdict
from pathlib import Path

from src.rag import engine


def main():
    print(engine.__file__)
    times = defaultdict(float)

    def time_stage(name, key, owner=engine):
        original = getattr(owner, name)

        def call(*args, **kwargs):
            start = time.perf_counter()
            result = original(*args, **kwargs)
            times[key] += 1000 * (time.perf_counter() - start)
            return result

        setattr(owner, name, call)

    for name, key in (("connect", "open"), ("cached_query_vector", "cache"),
                      ("embed_texts", "embed"), ("semantic_hits", "dense"),
                      ("fuse", "fusion"), ("should_abstain", "decision"),
                      ("decide", "decision"), ("_bm25_hits", "lexical_fetch")):
        if hasattr(engine, name):
            time_stage(name, key)
    if hasattr(engine, "BM25"):
        time_stage("search", "bm25", engine.BM25)
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        engine.INDEX_DIR = Path(tmp)
        engine.retrieve("Retrieval timing warmup", k=5)
        for dataset in ("nasa_v1", "nasa_hard_v1"):
            engine.INDEX_DIR = Path(tmp) / dataset
            for line in Path(f"eval/{dataset}.jsonl").read_text().splitlines():
                case = json.loads(line)
                if case["split"] != "dev":
                    continue
                times.clear()
                start = time.perf_counter()
                hits = engine.retrieve(case["question"], k=5)
                if hasattr(engine, "decide"):
                    engine.decide(case["question"], hits)
                elapsed = 1000 * (time.perf_counter() - start)
                times["cache"] -= times["embed"]
                if "lexical_fetch" in times:
                    times["lexical_fetch"] -= times["bm25"]
                times["other"] = elapsed - sum(times.values())
                times["total"] = elapsed
                rows.append(dict(times))

    print("queries", len(rows), "median / p95 ms")
    for key in ("embed", "cache", "open", "dense", "bm25", "lexical_fetch", "fusion", "decision", "other", "total"):
        values = sorted(r.get(key, 0) for r in rows)
        print(f"{key:10} {statistics.median(values):8.3f} {values[math.ceil(len(rows)*.95)-1]:8.3f}")


if __name__ == "__main__":
    main()
