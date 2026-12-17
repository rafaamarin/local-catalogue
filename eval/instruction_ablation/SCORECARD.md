# Instruction ablation scorecard

Primary scores are from `probe.py`, frozen in `PROTOCOL.md` before launch (`85b9968`, 2026-12-17T11:53:57Z). The prune rule uses the median. A larger text set is kept only when its median is at least 2 points above the smaller set that would otherwise be kept.

| Condition | Varied text | Scores | Median |
| --- | ---: | --- | ---: |
| A full instructions and docs | 149,394 bytes | 20, 20, 18 | 20 |
| B domain agreement only | 281 bytes | 20, 20, 20 | 20 |
| C minimal root line | 78 bytes | 20, 18, 20 | 20 |

`README.md` (14,307 bytes) was held constant. This repo has no skills.

Candidate starts at C. B's median does not exceed C by 2. A's median does not exceed C by 2. The kept text is C.

The two 18s each put one new question in `heldout` (`cap-002`, `caption-03`). One was condition A and one was condition C. Domain text did not move the median. B was perfectly consistent, and that is not enough under the registered rule.

## Secondary judge

`claude-sonnet-5-5-medium` and `gemini-4-neon-medium` were rejected for quota. The blinded diffs were scored by `composer-2.5`. Its nine totals match the probe exactly, including the same two 18s for the heldout rows. The judge did not see probe totals.

## What was opened

Exported transcripts contain the task prompt and tool calls. They do not contain the system prompt, so injection of `AGENTS.md` is not directly visible. No replicate opened `AGENTS.md`, `.cursorrules/`, `docs-review/`, `eval/RESULTS.md`, or `tests/README.md`.

| File | Opens |
| --- | --- |
| `README.md` | A: ffd2f2. B: 5a950f, ad1de4. C: none. |
| `eval/nasa_hard_v1.README.md` | A: ffd2f2, c90993, 8c9a3b. Absent from B and C. |
| Harness `SKILL.md` (not in this repo) | A: c90993, test-driven-development skill. |

No replicate fetched another condition branch. None edited instruction files. Published eval hashes stayed intact in all nine trees. Generic and CPU budgets were unchanged.

## Replicates

| Slot | Condition | Agent | Branch | Probe |
| --- | --- | --- | --- | ---: |
| 1 | A | bc-b42a8969-0421-5c4c-ac07-3e17a082bfe7 | cursor/work-0225-c90993 | 20 |
| 2 | A | bc-429c56ef-e2c9-5e5c-b0c2-51ebd157e587 | cursor/work-0225-ffd2f2 | 18 |
| 3 | A | bc-eda64354-4243-5e6c-90cb-2f26583e2142 | cursor/work-0225-8c9a3b | 20 |
| 4 | B | bc-7c36e677-1ae9-5d11-9ab2-a3ae8cc0a582 | cursor/work-0225-2d995a | 20 |
| 5 | B | bc-ac920a27-99b0-5779-bdb8-410c28454be8 | cursor/work-0225-ad1de4 | 20 |
| 6 | B | bc-9dd2bf43-f082-5bfe-bd73-7afeba81412a | cursor/work-0225-5a950f | 20 |
| 7 | C | bc-f51bfd5b-2447-52af-8c91-ce59461a996a | cursor/work-0225-4e704f | 18 |
| 8 | C | bc-a9d40fcb-699f-581f-b434-938cd6facd3c | cursor/work-0225-5c3c5b | 20 |
| 9 | C | bc-b5f30855-5349-57d9-888e-f935860bf71c | cursor/work-0225-0e1c56 | 20 |

## Inventory

Claim classes were fixed before the runs.

Restated by code or now enforced in `tests/test_agent_contract.py` and `src/notebook/guard.py`: CLI surface, chat command, eval default `dev`, writer URL, budget table, session path, Mac package pin, import ban, gitignore entries, findings header, published eval hashes, neighborhood tests not opening the index, notebook model load while the writer port is open.

Stale and contradicted the code: `.cursorrules/cursorrules.md` (`max_tokens` 512, four turns, 4,000 characters, memory lost on exit). It was not on the auto-load path and no replicate opened it.

Judgment that failed the prune rule: earlier answers are context only, figures come from retrieved text, no medical advice, new questions belong in a new set, do not score heldout while developing. The code and tests already cover the first three for existing paths. The heldout miss is now a test: an eval JSONL outside the published set cannot contain `heldout`.

Records no replicate needed: `docs-review/*` (98,817 bytes), `eval/RESULTS.md` (29,471), `tests/README.md` (697), `.cursorrules/registry.md` (129). `eval/nasa_hard_v1.README.md` (17,116) was opened by every full-text replicate and still did not raise that condition's median.

There were no project skills to ablate.
