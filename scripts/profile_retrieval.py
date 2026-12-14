"""Dev-only wall time breakdown. PYTHONPATH selects the checkout under test."""
import argparse
import json
import math
import statistics
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

from src.rag import engine


_STARTUP_WORKER = """
import json, sys, time
from pathlib import Path
from src.rag import engine
from src.rag.session import split_query

engine.INDEX_DIR = Path(sys.argv[1])
load = engine.get_model
initializations = []
def measured(identity=None):
    previous = engine._MODEL
    start = time.perf_counter()
    result = load(identity)
    if previous is not engine._MODEL:
        initializations.append(time.perf_counter() - start)
    return result
engine.get_model = measured
for question in json.loads(sys.argv[2]):
    start = time.perf_counter()
    hits, _ = engine.lookup(split_query(question).search_text, k=5)
    print(json.dumps({
        "ids": [hit.chunk_id for hit in hits],
        "seconds": time.perf_counter() - start,
        "model_load_seconds": initializations,
        "torch_imported": "torch" in sys.modules,
    }), flush=True)
"""


def startup():
    rows = (json.loads(line) for line in Path("eval/nasa_v1.jsonl").read_text().splitlines())
    questions = list(dict.fromkeys(row["question"] for row in rows if row["split"] == "dev"))[:10]

    def run(path, prompts):
        command = [sys.executable, "-c", _STARTUP_WORKER, str(path), json.dumps(prompts)]
        start = time.perf_counter()
        with subprocess.Popen(command, stdout=subprocess.PIPE, text=True) as child:
            first_line = child.stdout.readline()
            first = time.perf_counter() - start
            report = [json.loads(first_line), *(json.loads(line) for line in child.stdout)]
            if child.wait():
                raise RuntimeError("Startup profiling subprocess failed.")
        return report, first, time.perf_counter() - start

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        cold = [run(root / str(i), [question]) for i, question in enumerate(questions)]
        cached, cached_first, cached_total = run(root / "0", questions[:1])
        warm, warm_first, warm_total = run(root / "warm", questions)
    assert [rows[0]["ids"] for rows, *_ in cold] == [row["ids"] for row in warm]
    assert cached[0]["ids"] == warm[0]["ids"] and not cached[0]["torch_imported"]
    assert len(warm[-1]["model_load_seconds"]) == 1
    assert all(len(rows[0]["model_load_seconds"]) == 1 for rows, *_ in cold)
    warm_ms = sorted(row["seconds"] * 1000 for row in warm[1:])
    print(json.dumps({
        "queries": len(questions),
        "uncached_first_result_s": cold[0][1],
        "uncached_first_process_s": cold[0][2],
        "fresh_process_median_s": statistics.median(total for _, _, total in cold),
        "disk_hit_first_result_s": cached_first,
        "disk_hit_process_s": cached_total,
        "warm_first_result_s": warm_first,
        "warm_first_model_load_s": warm[-1]["model_load_seconds"][0],
        "warm_total_s": warm_total,
        "warm_amortized_s": warm_total / len(warm),
        "warm_median_ms": statistics.median(warm_ms),
        "warm_p95_ms": warm_ms[math.ceil(len(warm_ms) * .95) - 1],
    }, indent=2))



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--startup", action="store_true")
    if parser.parse_args().startup:
        return startup()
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
