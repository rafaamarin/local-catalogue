# Local writer smoke

## Offline Linux CPU

Executed from the branch root. The [temporary server](../scripts/smoke_writer.py) loads the cached Qwen model with local files only, seeds PyTorch, decodes greedily and binds an ephemeral loopback port. It clears the model override in its own process so the client has to discover the model. The [shared driver](../scripts/smoke.py) starts a fresh catalog process per command. The tests use the indexed NASA PDFs, a short answer budget, and a single initial candidate to exercise the missing-evidence search. No other writer or notebook is involved.

```bash
export RAG_EMBED_MODEL=google/embeddinggemma-2 HF_HUB_OFFLINE=1 PYTHONHASHSEED=42 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
PYTHONUNBUFFERED=1 HF_HUB_DISABLE_PROGRESS_BARS=1 .venv/bin/python scripts/smoke_writer.py > /tmp/forja-15-smoke.log 2>&1
cat /tmp/forja-15-smoke.log
```

“Search + read” starts at the first live retrieval event and ends at the answer event. This includes any cold embedding load, vector cache access, extra retrieval and prompt assembly. The writer round trip runs from that event to the first displayed source, including discovery and citation checks. “Generate” times the server's model.generate call only. Process wall time includes CLI startup and exit. Cache state and CPU contention can affect these single observations.


| Task | Search + read s | Generate s | Writer round trip s | Process s |
| --- | ---: | ---: | ---: | ---: |
| Hubble draft | 7.472 | 4.578 | 4.637 | 13.218 |
| Java Sea and Bakken comparison | 5.855 | 14.504 | 14.559 | 21.886 |
| First chat process | 6.065 | 9.725 | 9.808 | 17.149 |
| Resumed chat process | 6.024 | 4.839 | 4.872 | 11.843 |

The writer ran for every question. The comparison retrieved again and read both source ranges, then hit the 96-token smoke limit. **None of the four completions passed the citation checks.** The excerpts below are the client's fallback. The first chat excerpt even mentions the Gulf of Mexico for a Surabaya question. The resumed excerpt mentions the Java Sea and squid. The transcript shows a restored question, reply and source ID. This tests transport, safety checks and persistence. It gives no estimate of answer faithfulness or vision quality.

The SQLite check returned `[('smoke', 2)]`. Repeated runs choose a fresh suffix when the name already exists.

```bash
.venv/bin/python - <<'PY'
import sqlite3
with sqlite3.connect("file:rag_index/sessions.sqlite3?mode=ro", uri=True) as db:
    print(db.execute("SELECT session, count(*) FROM turns WHERE session='smoke' GROUP BY session").fetchall())
PY
```

### Full terminal transcript

Only trailing prompt spaces are trimmed. The server prints its own generation timing between CLI lines.

```text
Qwen/Qwen2.5-1.5B-Instruct 1543714304 parameters · CPU · load 4.323s
Listening on http://127.0.0.1:35523/v1/chat/completions
$ /workspace/local-catalogue/tasks/forja-agentic-rag/.venv/bin/python -m src.rag draft 'How many batteries keep Hubble running during an eclipse?' --k 1 --evidence-chars 3000 --max-tokens 96
  plan · look up sources
  retrieve · catalog
  read · one new passage
  answer · local writer
Writer · 940 in · 11 out · stop · generate 4.578s
[1] Read p. 2 · data/raw/hst_overview_fact_sheet.pdf
Context truncated to fit the configured budget.

Explanation
Writer supplied no usable citation. Closest passage [1]
rays that convert sunlight into electrical energy, which is stored in six large batteries. The batteries allow the observatory to operate during the shadowed portions of Hubble’s orbit when Earth blocks the satellite’s view of the Sun. [pdf] data/raw/hst_overview_fact_sheet.pdf | p. 2 NASA Facts Finally, Hubble’s observations are predictably consistent. The

Search + read 7.472s · writer round trip 4.637s · process 13.218s
$ /workspace/local-catalogue/tasks/forja-agentic-rag/.venv/bin/python -m src.rag draft 'Compare squid fishing in the Java Sea and Bakken oil drilling at night.' --k 1 --evidence-chars 6000 --max-tokens 96
  plan · check both parts
  retrieve · catalog
  read · one new passage
  retrieve · missing evidence
  read · one new passage
  answer · local writer
Writer · 1387 in · 96 out · length · generate 14.504s
[1] Read p. 37-39 · data/raw/earth_at_night_508.pdf
[2] Read p. 165-167 · data/raw/earth_at_night_508.pdf

Explanation
Writer supplied no usable citation. Closest passage [1]
. Many of these vessels are likely fishing boats using bright lights to attract squid and other sea life. According to one estimate based on satellite observations, there were over 500 fishing boats in the area on a single night in September 2014. The same study pointed out that two of the brighter points of light in the area are gas flares emanating from of
Writer stopped at its length limit.

Search + read 5.855s · writer round trip 14.559s · process 21.886s
$ /workspace/local-catalogue/tasks/forja-agentic-rag/.venv/bin/python -m src.rag chat --session smoke --k 1 --evidence-chars 3000 --max-tokens 96
stdin 'Which waters north of Surabaya are dotted with lights?\n/quit\n'
Session · smoke
catalog · /sessions /new /open N /thread /help /quit
› Working …
  plan · look up sources
  retrieve · catalog
  read · one new passage
  answer · local writer
Writer · 955 in · 69 out · stop · generate 9.725s
[1] Read p. 38-40 · data/raw/earth_at_night_508.pdf

Explanation
Writer supplied no usable citation. Closest passage [1]
ing southeastward over the Gulf of Mexico. Moonlight reflects diffusely off the waters of the Gulf, making the largest illuminated area in the image. The sharp edges of light patterns from coastal cities trace the long curve of the shoreline from February 11, 2015 moonglint Houston Austin San Antonio shale fracking lights Corpus Christi Waco New Orleans [pdf
›
Search + read 6.065s · writer round trip 9.808s · process 17.149s
$ /workspace/local-catalogue/tasks/forja-agentic-rag/.venv/bin/python -m src.rag chat --session smoke --k 1 --evidence-chars 3000 --max-tokens 96
stdin '/thread\nWhat were those boats trying to lure with the lights?\n/quit\n'
Session · smoke
catalog · /sessions /new /open N /thread /help /quit
› Earlier:
Question: Which waters north of Surabaya are dotted with lights?
Answer: Writer supplied no usable citation. Closest passage [1]
ing southeastward over the Gulf of Mexico. Moonlight reflects diffusely off the waters of the Gulf, making the largest illuminated area in the image. The sharp edges of light patterns from coastal cities trace the long curve of the shoreline from February 11, 2015 moonglint Houston Austin San Antonio shale fracking lights Corpus Christi Waco New Orleans [pdf
Cited: d3a526fd236ea5ecf111
› Working …
  plan · look up sources
  retrieve · catalog
  read · one new passage
  answer · local writer
Writer · 1082 in · 17 out · stop · generate 4.839s
[1] Read p. 38-40 · data/raw/earth_at_night_508.pdf

Explanation
Writer supplied no usable citation. Closest passage [1]
photo, taken on October 20, 2014, captured light from roads and cities, fishing boats, lightning, airglow, and even a few gas flares. North of the city of Surabaya, the capital of East Java province, large numbers of boat lights dot the darkened Java Sea. Many of these vessels are likely fishing boats using bright lights to attract squid and other sea life.
›
Search + read 6.024s · writer round trip 4.872s · process 11.843s
Writer stopped.
```

## Apple Silicon one-shot

Run `bash scripts/mac_smoke.sh` at the repository root on the Mac with uv installed, the NASA files in `data/raw/` and the local writer port free. Stop any existing writer and notebook first. The script builds temporary client and MLX environments, copies just these PDFs and indexes them separately. It starts the pinned Gemma writer on loopback, waits for the loaded model ID, runs the same timed processes plus an image question, then stops its child and removes its temporary directory. A text-only fallback fails the image check. The first run needs model downloads and may require existing Hub access. The caches persist.

**This Mac run has not been executed.** Linux checks passed for bash syntax, ShellCheck, refusal on Linux and a simulated readiness loop. The first uv cross-platform dry run used its default macOS 13 target and could not find a compatible MLX wheel. The explicit macOS 26 ARM target below resolved `mlx-vlm==0.8.4`. This checks package resolution alone.

```bash
bash -n scripts/mac_smoke.sh
UV_CACHE_DIR=/tmp/forja-uv-cache UV_TOOL_DIR=/tmp/forja-uv-tools UV_TOOL_BIN_DIR=/tmp/forja-uv-bin uvx --from shellcheck-py shellcheck -x scripts/mac_smoke.sh
bash scripts/mac_smoke.sh  # Linux guard exits with status 1
source scripts/mac_writer.env
MACOSX_DEPLOYMENT_TARGET=26.0 UV_CACHE_DIR=/tmp/forja-uv-cache uv pip install --dry-run --python .venv/bin/python --python-platform aarch64-apple-darwin "$MLX_PACKAGE"
.venv/bin/python - <<'PY'
from pathlib import Path
from io import BytesIO
from unittest.mock import patch
import json, os, sys
code=Path("scripts/mac_smoke.sh").read_text().split("<<'PY'\n")[-1].split("\nPY\n")[0]
def reply(name, loaded):
    return BytesIO(json.dumps({"data":[{"id":name,"loaded":loaded}]}).encode())
with (patch("urllib.request.urlopen", side_effect=[OSError(), reply("test",False), reply("other", True),reply("test",True)]) as requests,
      patch("time.sleep"), patch("sys.argv",["-",str(os.getpid())]), patch.dict(os.environ,RAG_LLM_MODEL="test")):
    exec(code)
    assert requests.call_count==4
    print("readiness passed")
PY
```

### Figure preflight on Linux

A vague question about the Persian Gulf Moon sequence selected the contents page. The Mac smoke uses a more specific dev question about transitions between lunar phases and checks that the client actually offered the facing picture on PDF page 69 without a text fallback. These commands exercised the local index only. They cannot demonstrate that the Mac server interpreted the pixels.

```bash
.venv/bin/python - <<'PY'
from src.rag.agent import gather
from src.rag.draft import fit_prompt
from src.rag.images import page_images
from src.rag.options import Options
from src.rag import engine
import tempfile
from pathlib import Path
with tempfile.TemporaryDirectory() as tmp:
    engine.INDEX_DIR = Path(tmp)
    for q in ["Why do ships and cities stand out more while terrain fades in the later Persian Gulf frames?", "In the Persian Gulf Moon photographs, what changes between the full Moon and new Moon?"]:
        events = []
        opts = Options(k=1, evidence_chars=6000 if q.startswith("Compare") else 3000, max_tokens=96)
        evidence = gather(q, opts, events.append)
        selected = fit_prompt(q,evidence.readings,None,[],opts)
        print([s.stage for s in events], [r.span for r in selected.readings], [i.page for i in page_images(evidence.anchors, 1)])
PY
```
