# Search distinct pages, resume local research and verify citations

The catalog now reaches the revised NASA page-retrieval targets. The [Linux smoke](SMOKE.md) also exposed a separate limitation. Qwen produced no usable citations in that run and the client showed source excerpts. Treat these measurements as retrieval results. Generated answer quality and Mac vision remain open.

## What changed and why

- Stage and validate the complete DuckDB index before replacing it. The authoritative manifest, input hashes, vectors and page thumbnails travel together. Bounded query-cache eviction no longer crashes long sessions.
- Combine CPU BM25 and cosine rankings by distinct page. Preserve paragraph and caption boundaries and use complete names to resolve close ranks. The cross-encoder trial hurt dev ranking, so it was dropped. A conservative evidence check can return no hits before writing.
- Persist named SQLite sessions and resolve follow-ups from earlier questions and cited source excerpts. Keep full turns on disk and fit recent history, evidence and output to [configurable limits](../README.md#runtime-budgets).
- Show the agent's plan and retrieval steps in the terminal. Search for missing comparison evidence within a fixed bound. Check numeric claims against cited passages and show the actual evidence via `/open N` using the platform handler.
- Keep text as the default. Attach rendered PDF pages on request and disclose a retry when the server rejects images. The [Mac profile](GENERATOR.md) uses the unified Gemma implementation in MLX VLM. Other writers keep the OpenAI-compatible client contract.

**Upgrade.** Rebuild with `.venv/bin/python -m src.rag index --data data/raw` for the new layout and thumbnails. Use the appropriate data path for other catalogs. Keep `rag_index/` private. Sessions and rendered pages are stored locally in plaintext. Only enable image delivery to a trusted writer.

## Evidence

Use the [environment and commands](../eval/RESULTS.md#reproduction). Baseline reports were produced on `2e20912`'s unchanged ranking implementation. Run their commands on that revision and the final rows on this branch. Scoring uses physical PDF pages. Hit credits any gold page at the cutoff. Recall counts distinct reference pages. MRR is truncated at the requested depth. Median and p95 exclude generation.

| Change | Split | Hit@1 | Hit@3 | Hit@5 | MRR@5 | Recall@5 | Median / p95 ms | Command |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| [Baseline](../eval/results/baseline-dev.json) | dev | 82.50% | 87.50% | 87.50% | 0.8500 | 87.50% | 73.03 / 87.33 | `.venv/bin/python -m src.rag eval --set eval/nasa_v1.jsonl --split dev --k 5 --label baseline-dev` |
| [Final](../eval/results/abstention-dev.json) | dev | 95.00% | 100.00% | 100.00% | 0.9750 | 100.00% | 80.75 / 121.40 | `.venv/bin/python -m src.rag eval --split dev --label abstention-dev` |
| [Baseline](../eval/results/baseline-heldout.json) | heldout | 80.00% | 95.00% | 97.50% | 0.8758 | 97.50% | 75.26 / 367.46 | `.venv/bin/python -m src.rag eval --set eval/nasa_v1.jsonl --split heldout --k 5 --label baseline-heldout` |
| [Final](../eval/results/abstention-heldout.json) | heldout | 95.00% | 100.00% | 100.00% | 0.9708 | 98.75% | 81.01 / 180.48 | `.venv/bin/python -m src.rag eval --split heldout --label abstention-heldout` |

The [follow-up comparison](../eval/RESULTS.md#follow-up-retrieval) improved hit@3 from 37.50% raw to 100% resolved on each split. Legacy scores were 75% dev and 62.50% heldout. The final run used `.venv/bin/python -m src.rag eval --followups resolved --split all --label followups-final`. Each split contains only 8 scored follow-ups. The evaluation uses a predicted citation as a proxy. The real restart is covered separately in the smoke transcript.

Check the frozen set hashes and recompute the comparisons from the committed reports.

```bash
.venv/bin/python - <<'PY'
import json
from pathlib import Path
def result(name):
    return json.loads(Path(f"eval/results/{name}.json").read_text())
for split in ("dev", "heldout"):
    old, new = (result(label + "-" + split) for label in ("baseline", "abstention"))
    assert old["set_sha256"] == new["set_sha256"]
    for run in (old, new):
        m = run["overall"]
        print(split, m["n"], *(round(m[k],4) for k in ("hit@1","hit@3","hit@5","mrr","recall@5","median_ms","p95_ms")),m.get("n_abstained"))
    print("followups", *(result("followups-"+mode+"-"+split)["overall"]["hit@3"] for mode in ("raw","legacy")),result("followups-final")["by_split"][split]["hit@3"])
PY
```

## Checks and remaining risks

- `.venv/bin/python -m unittest tests.test_investigate tests.test_reader tests.test_rag_{agent,chat,chunks,cite,draft,eval,images,index,options,ranking,session,view}` passed 196 tests. `.venv/bin/python -m unittest discover -s tests` ran 214 with 5 existing notebook errors. The Linux environment lacks sqlite_vec and textual. An MLX worker also reports a missing import. [Full checks](../eval/RESULTS.md#final-checks) include the clean lazy-import check.
- The original answerable set produced zero false abstentions. Abstention precision, recall and F1 need independent negative cases. The separate hard set has never been opened. Thresholds were selected on dev only. Small correlated samples and variable CPU latency limit generalization.
- Page matching can miss a second required page even when hit@3 is perfect. The comparison planner and facing-page selection are heuristics. Pixels alone are not searchable. The numeric check cannot establish semantic support for every sentence. An excerpt can include unrelated neighboring text.
- Run `bash scripts/mac_smoke.sh` on Apple Silicon to verify the [source-checked server](GENERATOR.md), actual memory use and image handling. Check the configured context window against that server. The budget uses conservative text estimates and a fixed image allowance. Follow with a separate citation and answer evaluation before drawing conclusions about generation.
