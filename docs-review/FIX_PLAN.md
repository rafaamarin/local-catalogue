# Fix plan for a reliable local catalog

Sol, work from `/workspace/local-catalogue/tasks/forja-agentic-rag` on `forja/agentic-rag`. The reviewed tree is `769b579`, the local base for PR #1 on `forja/agentic-rag-v2`. Line references below use that tree. Python paths without a prefix are under `src/rag/`. Demo paths (`REPORT.md`, `cap.sh`, `writer_server.py`, `logs/`) are under `/workspace/forja-demo/`. The proposed schemas, test names and targets below are work to do. Measurements are attributed to existing runs.

The user should be able to close the terminal, reopen a conversation, inspect the same evidence and ask the next question. Keep original words and source history intact even when the catalog changes.

## Contracts to establish first

Use small typed records in the modules that consume them. Introduce each field with its first reader, writer and test. Keep the existing storage engines. For cross-process file locks, use a bounded OS-backed lock released on process death. If using `filelock`, declare the package already in `uv.lock:596` directly. Use separate lock files for session maintenance, index publication and cache updates.

| State | Proposed contract | Invariant |
|---|---|---|
| Session, `session.py` | SQLite `PRAGMA user_version=1`. Retain `sessions(name PK)` and `turns(id INTEGER PK, session, question, answer, cited, hint)`. Add `request_id TEXT` unique within a session, `search_text TEXT`, `snapshot_id TEXT NULL`, `kind TEXT`, `refs TEXT` (JSON array). Index `(session,id)`. | A committed turn is immutable. The head is its session's greatest committed ID, or zero. A prompt window is a projection of that history. The original question and accepted response survive truncation. |
| Evidence, `session.py` and `draft.py` | `SourceRef(slot, path, locator, chunk_id, source_sha256, anchor_sha256, span, passage)`. Use the exact final numbered reading and repository-relative path. `cited` contains only accepted citation IDs. `refs` includes displayed sources, including uncited ones. | Slot numbers are local to a turn. Keep the historical passage even if the anchor disappears. A bare ID, clickable URI, generated answer or previous hint cannot establish current evidence. |
| Index, `engine.py` | Embedded `catalog_metadata.payload` gains `schema_version=1`, `snapshot_id`, `embedding_key`, `chunker_version` and `render_version`. Keep `data_dir`, `inputs` (relative path → SHA-256), file records, model, dimension and counts. `snapshot_id` hashes canonical sorted JSON of scope, inputs and pipeline identity. | Pin one generation for the whole read. The embedded manifest commits with DuckDB. `manifest.json` is a replaceable inspection copy. |
| Query vectors, `engine.py` | `query_cache.json` becomes `{version:1, embedding_key, items:{query_digest:base64_le_f32}}` in insertion order. `embedding_key` hashes resolved model revision, tokenizer, dimension, both prefixes, pooling, normalization and clipping version. `query_digest` hashes the exact final UTF-8 search string. | Cache vectors only. A document-only rebuild may reuse vectors. A different embedding key must miss both memory and disk. No raw questions in the new cache. Hashes do not make private data anonymous. |
| Turn, `session.py`, `draft.py` and `__main__.py` | `Query(original, search_text)` → resolved query → ranked hits + `Decision` → packed readings → `Completion(text, finish_reason)` → `Reply(kind, text, cited_slots, notices)`. Kinds include `cited`, `uncited`, `mixed`, `excerpt`, `insufficient`, `error`, `legacy` and `finding`. | Derive citations before rendering. Keep findings record IDs separate from catalog references. Only committed, eligible history participates in resolution. Cancellation and conflicts publish no partial turn. |

## Execution order

Read the contracts first, then follow this order across the area sections. P0 protects durable state and the meaning of a conversation. P1 removes daily friction. P2 is conditional on measured benefit.

| Priority | Order |
|---|---|
| P0 | A1 → A2 → A3 → A4 → A5 → A6 → A7 → B1 → A8 → B2 → B3 |
| P1 | D1 → C1 → D2 → C2 → B4 → D3 → C3 |
| P2 | B5 → D4 |

For each item, first reproduce the failure in the named test module, then implement the smallest fix, run the module and record the command and outcome beside its status. Use a small commit explaining why. Use temporary directories, synthetic passages, fake writers and process barriers for tests. Keep real NASA runs separate. Never commit source data, user state or terminal captures. Preserve the lazy imports, findings path, medical advice policy and single-writer-server rules in `AGENTS.md`.

## A. Persistence

### A1 · P0 · Version and migrate session history

**Problem.** `session.py:39–66` creates tables on every open and blindly decodes citation JSON. `draft.py:224–251` trims the prompt. There is no migration boundary between stored and prompt data.

**Fix and removal.** In `Session._connect` and a small `migrate(db)`, distinguish a new file from the known unversioned schema using table metadata. Serialize creation and migration under the session maintenance lock. Before migrating a healthy existing database, make and verify a private SQLite backup. In one explicit write transaction recheck version, add the contract columns and indexes, backfill stable request IDs from old row IDs, copy the old question into `search_text`, set `kind=legacy` and `refs=[]` and set the version last. Preserve IDs, text, citations and hints verbatim. Reject unknown layouts and future versions without mutation. Remove unconditional schema creation. Reuse `fit_turns` for prompt selection only.

**Accept.** `tests/test_rag_session.py` — `test_migrate_unversioned_twice_preserves_ids_and_unicode`, `test_migration_failure_rolls_back_version_and_rows` and `test_future_schema_is_read_only`. Reopen with zero history, then a larger budget and recover every original turn.

**Risk.** Legacy fallback IDs can look genuine. Preserve them for inspection and exclude unverified hints. **Depends on** none.

Status: done · de5ea6c · Private backup and transactional schema migration. `.venv/bin/python -m unittest tests.test_rag_session` passed.

### A2 · P0 · Serialize conflicting turns without blocking generation

**Problem.** `session.py:53–61,77–82` loads history once, then appends against process-local memory. SQLite can serialize inserts while both terminals still answer from the same stale head.

**Fix and removal.** Refresh the current session head and window in a single read transaction before resolving a question. Carry `(name, expected_head, request_id)` through the turn. Generate outside the transaction. In `Session.remember` use a bounded busy timeout and `BEGIN IMMEDIATE`, check for an already committed request first, compare the head, insert once and commit. On conflict refresh and show “Session changed. Ask again.” Keep the unsent question available. Remove blind local appends and update the view only after commit. Do not automatically repeat a writer request.

**Accept.** `tests/test_rag_session.py` — `test_two_processes_same_head_one_commit_one_visible_conflict`, `test_duplicate_request_after_restart_is_idempotent`, `test_kill_before_commit_leaves_no_half_turn` and `test_other_session_writes_while_writer_waits`. Synchronize both processes just after reading the head. The losing process must see the winner before retrying. Kill after commit but before acknowledgement and verify exactly one row on replay.

**Risk.** A long writer call can lose the race. A visible retry is safer than splicing an answer into the wrong context. **Depends on** A1.

Status: done · e953f3d, cbf12a7 · Real SQLite races and process death before commit or acknowledgement preserve one turn. `.venv/bin/python -m unittest tests.test_rag_session tests.test_rag_chat tests.test_rag_cite` passed.

### A3 · P0 · Recover damaged conversations without silently resetting them

**Problem.** `session.py:47–66` and `__main__.py:248–251` leave database and malformed-row failures unhandled. An existing zero-length file can look like an empty installation.

**Fix and removal.** Detect an existing empty file before normal initialization under the same session maintenance lock as migration. Distinguish busy, permissions, bad row JSON and SQLite corruption. A bad reference array disables that row's hints and emits one warning while preserving the transcript. On structural failure stop writes, preserve the database and journal sidecars and keep `ask` usable. Reuse the SQLite backup helper for `chat --backup-to PATH` and explicit `chat --restore-from PATH`. Run these offline commands without opening the embedder, index or a new chat. Require other chats to be closed for restore. Validate schema and `PRAGMA integrity_check` on a staged SQLite backup, preserve the damaged family under a unique recovery name, then replace the primary on the same filesystem. Refuse a bad backup. With no backup report the preserved location and recovery options. Remove any route that treats corruption as a new session.

**Accept.** `tests/test_rag_session.py` — `test_bad_cited_json_keeps_other_turns`, `test_zero_byte_and_truncated_session_are_preserved`, `test_locked_db_is_not_corruption` and `test_restore_verified_backup_reopens_last_committed_turn`. Interrupt restoration before replacement and demonstrate the old files remain recoverable.

**Risk.** A backup may be older than the latest turn. Display its last turn and require explicit restore. Keep backups local with restrictive permissions. **Depends on** A1, A2.

Status: done · 87d6829 · Damaged file preservation, bad row isolation, verified backup and interrupted restore tests passed. `.venv/bin/python -m unittest tests.test_rag_session tests.test_rag_chat tests.test_rag_cite` passed.

### A4 · P0 · Bind the index to its inputs and actual embedder

**Problem.** `engine.py:382–422,497–506,681–725,740–755` selects a cached snapshot by sorted directory name, keeps one unkeyed model and checks only model name and dimension on search. An unchanged ID can hide changed weights or preprocessing.

**Fix and removal.** Resolve and persist the actual immutable Hub revision used at build time, or a digest of local model and tokenizer files. Reopen the recorded revision explicitly. Derive the keys in the contracts without importing Torch or hashing weights on every question. Key the in-process model by embedding identity. Validate manifest schema, scope, counts and pipeline before reuse. Keep the existing streaming file hashes and scope CSV coverage. Remove “last directory wins” and unversioned reuse. Offer a scoped rebuild for a legacy index missing identity. Reject unsupported future versions. Do not guess a revision from the JSON mirror.

**Accept.** `tests/test_rag_index.py` — `test_same_model_name_different_revision_cannot_mix_vectors`, `test_prefix_or_chunker_change_invalidates_reuse`, `test_same_bytes_same_snapshot_after_restart` and `test_manifest_check_does_not_load_torch`. Changing only the chunker changes the snapshot but preserves query-vector compatibility.

**Risk.** Existing catalogs may require one rebuild. Preserve the old database until publication succeeds. **Depends on** none.

Status: done · f73eb9f · Revision and pipeline identity reject incompatible vectors and keep deterministic snapshot IDs. `.venv/bin/python -m unittest tests.test_rag_index tests.test_rag_eval` passed.

### A5 · P0 · Make publication and index recovery crash-safe

**Problem.** `engine.py:706–714,756–806` already stages the database and checks inputs again. Competing publishers can still race, the mirror can fail after commit, and a corrupt DuckDB can prevent chat startup. `tests/test_rag_index.py:201–248` covers replacement and changed inputs, leaving crash boundaries untested.

**Fix and removal.** Serialize publishers per index directory with a bounded OS file lock. Close and reopen staging read-only, check metadata, row count, vector shape and finite values, probe images if enabled, then flush the file, replace and sync the parent where supported. Treat mirror failure as a warning after success. Remove the missing-table fallback to a possibly unrelated mirror for current-format catalogs. On unreadable or truncated DuckDB close cached handles, preserve the damaged file and any WAL, and offer `index --data <verified-scope>`. Require explicit scope if the primary cannot establish it. Build and validate the replacement before moving damaged files. Leave sessions untouched.

**Accept.** `tests/test_rag_index.py` — `test_kill_before_and_after_publish_selects_one_complete_snapshot`, `test_concurrent_publishers_cannot_overwrite_newer_inputs`, `test_mirror_failure_after_commit_is_nonfatal` and `test_corrupt_duckdb_rebuild_preserves_sessions`. Restart in a new process at each boundary. No mixed metadata or partial results.

**Risk.** Full rebuilds consume temporary disk. On a sharing violation or disk-full error retain the last readable generation and give a retry command. **Depends on** A4.

Status: done · 8fa58dd, cbf12a7 · Verified staged publication, competing publishers, process death at replacement and rebuild with sessions intact. `.venv/bin/python -m unittest tests.test_rag_index tests.test_rag_images tests.test_rag_chat` passed.

### A6 · P0 · Read one catalog generation per question

**Problem.** `engine.py:621–654,936–950,990–1006` refreshes the process reader by file identity. `agent.py:56–80` and `images.py:51–88` open separate readers for neighbors and pictures. A swap between these calls can mix generations.

**Fix and removal.** Pass the same short-lived read cursor, snapshot ID and its BM25 instance through `gather`, additional lookups, `file_chunks` and `page_images`. Keep standalone `retrieve` as a convenience entry point. Release the cursor before contacting the writer. Store the ID actually read. Refresh the handle and lexicon together for the next turn. Remove nested reconnects and narrow `draft.py:198–201` so database corruption cannot be hidden as missing neighbors.

**Accept.** `tests/test_rag_index.py` — `test_replace_between_search_and_read_keeps_text_and_image_together`. Publish distinguishable old and new fixtures at a barrier. Every source in the first prompt comes from the old generation, or the whole read fails visibly on a locked platform. The next turn sees the new generation. Keep the existing reader-reuse test green.

**Risk.** Long-lived handles delay replacement on Windows. Limit scope to retrieval and packing. **Depends on** A4, A5.

Status: done · d699b6d · An actual DuckDB replacement between retrieval and image selection preserves the pinned text and JPEG. `.venv/bin/python -m unittest tests.test_rag_index tests.test_rag_images tests.test_rag_agent tests.test_rag_cite tests.test_rag_draft tests.test_rag_chat` passed.

### A7 · P0 · Bound and repair the shared query cache

**Problem.** `engine.py:521–601` atomically replaces JSON but races across read-modify-write cycles. Keys contain raw questions, invalid UTF-8 can escape the handler and a correctly sized nonfinite vector passes decoding. `check.py:21–35` redirects the database but leaves the real query cache in use.

**Fix and removal.** Adopt the versioned cache contract. In `cached_query_vector` compute misses outside the lock, then lock briefly, reread, merge and evict before same-directory atomic replacement. Enforce `_QUERY_CACHE_LIMIT` independently in memory and on disk. Reject invalid encoding, shapes, strict base64 failures, zero or nonfinite vectors and incompatible keys. Treat legacy or broken caches as misses and rewrite on the next successful insert. Skip persistence on lock timeout, unknown newer format or write failure. Remove the old plaintext key path. Isolate cache, memory and reader for `check` and keep `evaluation.measure` isolated.

**Accept.** `tests/test_rag_index.py` — `test_two_cache_writers_merge_distinct_misses`, `test_invalid_json_utf8_nan_and_short_vectors_reembed`, `test_restart_hit_skips_model_after_document_only_rebuild` and `test_check_and_eval_leave_live_cache_unchanged`. Kill before replacement and verify the previous JSON still parses. Confirm the bounded eviction tests at `tests/test_rag_index.py:151–185` with digest keys.

**Risk.** Damaged or legacy caches cost a cold miss. A cache failure must never become a failed search. **Depends on** A4, A5.

Status: done · 6d84aee · Versioned cache passed concurrent merge, corruption recovery, reuse and check/eval isolation. `.venv/bin/python -m unittest tests.test_rag_index tests.test_rag_eval` passed.

### A8 · P0 · Keep historical citations honest after reindexing

**Problem.** `engine.py:149–152` hashes the path and locator only. An ID can disappear or silently point to changed content. `session.py:18–36` trusts a saved hint. `cite.py:20–48` can substitute a same-named file. `chat.py:113–114` retains old traces after `/index`.

**Fix and removal.** Persist B1's final numbered references and the exact prompt passage per slot. On resume, external replacement, `/index` and `/open` check generation, exact relative path, source hash and normalized anchor-body digest. For an unchanged source with a new layout, accept only a unique identical body match within that source. Never rewrite historical IDs. Mark missing, changed, ambiguous or unverifiable legacy refs as historical. Show the saved passage with a stale label, suppress the live link and exclude the hint from resolution. Recheck the on-disk file before opening it, even without reindexing. Remove basename substitution for catalog refs only. Preserve findings behavior.

**Accept.** `tests/test_rag_session.py` and `tests/test_rag_cite.py` — `test_same_id_new_body_never_rebinds`, `test_unique_rechunk_match_and_duplicate_ambiguity` and `test_removed_source_opens_saved_passage_without_launching_file`. Reopen from a second process. An unchanged source survives an unrelated reindex. No stale quote enters new evidence.

**Risk.** Stored excerpts add private text. Store only the fitted text actually shown, never images, raw prompts or credentials. **Depends on** A1, A6, B1.

Status: done · bdf580a, 05b9dda · Typed replies preserve safe uncited text and prohibit fabricated fallback citations. `.venv/bin/python -m unittest tests.test_rag_agent tests.test_rag_cite tests.test_rag_draft tests.test_rag_chat tests.test_rag_options tests.test_rag_session tests.test_rag_images` passed.

## B. Interactivity

### B1 · P0 · Show uncited drafts without inventing citations

**Problem.** All six natural questions fell back (`logs/batch-draft.txt:1–6`). The raw battery answer in `logs/writer_server.log:15–16` correctly says “Six large batteries” without a tag. Compare `logs/07-draft-small.log:7–12` and `logs/08-chat-new.log:15–21`. `draft.py:398–437` drops uncited paraphrases. `__main__.py:391–415` then adds `[1]` to the fallback and parses the display string into history. `logs/12-chat-session-resumed.log:27–42` shows fallback text repeatedly stored as cited.

**Fix and removal.** Make `guard_cited` return the typed reply. Preserve valid cited sentences and normalized exact-quote recovery. Show otherwise usable untagged prose under **Uncited draft · verify against the passages** alongside the sources. Keep uncited sentences separately labeled in mixed answers. Store the mixed result for display and omit its answer from later writer prompts. Reject invalid tags and unsupported quantities even in uncited text. Check quantity and unit together against one supplied passage, including simple written counts. Use only cited slots for tagged claims. An unsafe sentence cannot reenter through the uncited path. Show a clearly separate closest excerpt if nothing survives. Remove the synthetic fallback tag, reparsing by `_cited_ids` and length notices embedded in completion text. Adapt `complete_chat` callers including the findings path to read `Completion.text` and handle length stops separately. Keep citations, excerpts and writer failures distinct in storage. Exclude unverified answers and errors from future factual context.

**Accept.** `tests/test_rag_agent.py` — update `test_verbatim_quote_may_wrap_but_paraphrases_need_citations` and add `test_uncited_battery_answer_visible_without_cited_id`, `test_mixed_reply_never_promotes_invalid_claims` and `test_fallback_does_not_seed_a_citation_after_restart`. Replay the raw lines as fake completions. Show the supported battery draft, reject “two batteries” against “six” and keep “11,000 people”, “11.5 tons” and “546 kilometers” out of both display and history (`logs/writer_server.log:29–38`, `docs-review/SMOKE.md:117–126`). Check both chat and draft.

**Risk.** Uncited prose may still be wrong. Never label it verified. Keep advice refusal, hypothesis labeling and numerical checks. **Depends on** A1, A2, A6.

Status: done · c209ee1 · Cross-process restart and real reindex preserve the exact old passage while a changed source loses its live link. `.venv/bin/python -m unittest tests.test_rag_index tests.test_rag_session tests.test_rag_cite tests.test_rag_chat tests.test_rag_view tests.test_rag_agent` passed.

### B2 · P0 · Separate the question from output instructions

**Problem.** `logs/11-chat-session-start.log:8–21` and `logs/13-chat-cited-start.log:8–21` put galaxy pages ahead of the HST fact sheet when the user adds “Cite the passage like [1]” or “Answer in one sentence …”. `__main__.py:333–336` and `agent.py:30–40,51–65` use the whole string for retrieval and clause splitting. Both suffixes survived in the demo's query-cache keys. To check without exposing other questions, test membership of each complete first question from those logs in `json.loads(Path("rag_index/query_cache.json").read_text())["items"]` on the original box.

**Fix and removal.** Add a pure `split_query` in `session.py`. Strip only a separate trailing formatting sentence matching a small anchored pattern for citation, bracket or response-length requests. Keep substantive constraints, quoted text, source identifiers and questions about citations. Route `search_text` through planning, resolution, cache, dense, lexical, confidence and support checks. Preserve `original` for display, history, advice checks and the writer. Apply the same transformation to ask and `evaluation.measure`. Remove raw-question branches that bypass it. Leave findings filters alone.

**Accept.** `tests/test_rag_session.py` — `test_style_suffixes_share_queries_hits_and_cache_key` and `test_literal_citation_question_and_identifiers_are_preserved`. Capture every search call and the writer payload. Bare and styled variants must have identical ordered chunk IDs, decisions and search counts. The writer sees the original request. Verify HST fact sheet page 2 is the first packed source for the battery demo.

**Risk.** Over-stripping can change user intent. On ambiguity keep the original. **Depends on** A7, B1.

Status: done · 674f8cc · Styled and bare questions share a search string while the writer and history retain the original. `.venv/bin/python -m unittest tests.test_rag_session tests.test_rag_agent tests.test_rag_eval tests.test_rag_cite` passed.

### B3 · P0 · Resolve follow-ups from the last useful topic

**Problem.** “How much does each one weigh?” falls through `session.py:23–36` and retrieves Smith Cloud sulfur (`logs/08-chat-new.log:22–32`, `logs/09-chat-probe.log:21–31`). Long stale hints keep the citation demo on pages 4–6 (`logs/14-chat-cited-resumed.log:15–25`). The bus question repeats the previous answer even though the right page was read (`logs/15-chat-bus-start.log:15–31`). `evaluation.py:192–198` simulates the first hit as a citation, masking this failure.

**Fix and removal.** In `resolve` recognize elliptical references including “each one” and “of them”. Choose the last relevant cleaned topic and an optional short, revalidated cited subject. Carry the question topic through an uncited turn without using its generated answer. Put the current attribute first, preserve explicit new subjects, and reset on topic switches. Replace blind concatenation of the whole old question and first 180 source characters. Keep fresh search global. Give the writer the resolved subject alongside the original request. Re-rank same-page chunks for the new attribute before packing. If a prior answer repeats without the requested fact, expose the relevant passage or state the missing detail. Never infer a figure from history.

**Accept.** `tests/test_rag_session.py` — `test_each_one_same_after_process_restart`, `test_new_attribute_displaces_old_answer`, `test_topic_switch_and_zero_history_ignore_hints`. Add a small dev-only transcript fixture with cited, uncited, failed and stale prior turns. Drive `_chat_turn` with a fake writer, reopen SQLite between turns and inspect the actual prompt. Require wheel weight and battery count on HST page 2, bus weight on page 2 and orbit altitude on page 1 in the first three packed sources. Match the actual evidence against the indexed HST passages. Page 2 c2 says “four 100-pound reaction wheels”, page 2 c1 mentions “27,000 pounds” and “six large batteries”, and page 1 gives “340 miles”. Keep the existing resolved follow-up dev hit@3 at 100% (`eval/RESULTS.md:267–279`).

**Risk.** Overusing past context can hide a new topic. Include unrelated and ambiguous counterexamples. **Depends on** A8, B2.

Status: done · dde0a22, c40b3fa · Restarted follow-ups use committed topics. Session, eval, agent, citation and draft unit tests passed. `.venv/bin/python -m src.rag eval --followups resolved --split dev --k 5 --label after-followups-dev` retained dev hit@3.

### B4 · P1 · Resume, inspect and switch sessions in place

**Problem.** `chat.py:96–148,235–262` initializes empty traces on restart. `/sources` lists the catalog, which surprised the flow in `logs/08-chat-new.log:33–37`. `/thread` exposes only the fitted prompt. `logs/12-chat-session-resumed.log:6–14` shows that selecting another session currently needs another process.

**Fix and removal.** Add `Session.resume(name)` that requires an existing name and swaps state only after validation. Support `/resume NAME`, `/last` for the latest reply and numbered sources, and paged `/history [before-id]` for full committed turns. Keep `/thread` for the window and `/sources` for indexed files. Restore the last trace slots via A8 on launch and switch. Show a quiet new/resumed banner, name and count. Clear previous traces on `/new` and refresh after `/index`. Route recoverable slash-command errors back to the prompt. Remove duplicate command text from the banner, guide and help where possible.

**Accept.** `tests/test_rag_chat.py` — `test_restart_open_before_first_question`, `test_failed_resume_preserves_active_session`, `test_switch_does_not_leak_previous_traces` and `test_history_pages_past_zero_prompt_budget`. No embedder or writer calls for navigation. A failed reindex must leave the session usable.

**Risk.** Auto-resuming a different user's thread is a privacy hazard. Keep new unnamed sessions fresh and require explicit resume. **Depends on** A2, A3, A8, C1.

Status: done · e81970a · Resume, last reply and paged history are independent of the prompt budget. `.venv/bin/python -m unittest tests.test_rag_chat tests.test_rag_session tests.test_rag_cite tests.test_rag_index` passed.

### B5 · P2 · Stream checked sentences and cancel cleanly

**Problem.** `__main__.py:116–137,379–416` buffers an entire POST. `chat.py:131–147` exits on interruption. `logs/06-draft.time` records a 60.5 s process. The demo server returns a single JSON object (`/workspace/forja-demo/writer_server.py:41–61`).

**Fix and removal.** Add opt-in `--stream` to draft and chat. Reuse `completion_payload`, `httpx.stream` and the same final `Completion` and B1 guard. Parse OpenAI SSE `data:` deltas and finish reasons. Buffer incomplete sentences, numeric tokens and trailing citation tags until attribution is stable. Emit a checked sentence once with its label. Keep provisional progress separate from the committed reply. Accept a normal JSON response on this same request. Retry buffered once only on explicit unsupported-stream rejection before any content. Bound retries together with image fallback. On Ctrl-C close the response, stop progress and return to the chat prompt without saving an incomplete turn. Remove duplicated full-text rendering on the streamed path.

**Accept.** `tests/test_rag_draft.py` and `tests/test_rag_chat.py` — `test_split_utf8_number_and_tag_never_leak_unchecked_text`, `test_first_checked_sentence_precedes_done`, `test_json_fallback_one_post` and `test_cancel_discards_partial_turn_and_accepts_next_question`. Use a blocking fake SSE iterator. Buffered and streamed final text, notices and citations must match. Report first checked sentence and total wall time separately. The Qwen harness tests JSON compatibility only.

**Risk.** Printed text cannot be withdrawn. Hold ambiguous fragments until completion and keep streaming opt-in until a real streaming server is measured. **Depends on** A2, B1, B4, C2.

Status: deferred · No implementation commit. The Qwen harness provides buffered JSON and this run has no streaming server to establish time-to-checked-sentence benefit.

## C. Usability

### C1 · P1 · Start a usable catalog with one command

**Problem.** `local-catalogue:1–5` launches two processes. `__main__.py:200–218,476–486,536–549` assumes a usable index. `engine.py:372–390` suggests a placeholder model. `logs/01-index.time` reports 101.0 s for a rebuild, even though a reuse path exists.

**Fix and removal.** Provide `uv run python -m src.rag start`. Make the shell wrapper exec that once and forward flags. With no catalog, announce and index `data-example/` unless `--data` explicitly chooses another directory. With an existing catalog reuse its saved scope and model, detect changed inputs and offer a scoped rebuild. Never silently switch corpora, ingest arbitrary directories or overwrite a damaged catalog. Use `google/embeddinggemma-2` as the fresh-start suggestion and default for this path, honoring explicit configuration. Explain offline cache misses and gated access without printing credentials. Enter the same warm loop after indexing. If the writer is missing, unreachable or ambiguous, state the reason and offer D1 search immediately. Preserve explicit `ask` and `serve` behavior. Remove the unconditional second guide launch and raw exception dumps. Update `README.md` and `AGENTS.md` together.

**Accept.** `tests/test_rag_chat.py` and `tests/test_rag_index.py` — `test_first_start_sample_then_restart_reuses_index`, `test_start_does_not_replace_custom_scope` and `test_missing_embedder_index_and_writer_have_actionable_errors`. In an isolated checkout with cached embeddings and no writer, run the one command and find “17 percent” from `data-example/sample.txt`. Second launch embeds no documents. No auto-started writer, prompts for secrets, traceback or URL with credentials.

**Risk.** Indexing private files or downloading a model unexpectedly breaks trust. Identify the scope and model before work and honor offline mode. **Depends on** A3–A7, D1.

Status: done · 4559ba5 · Startup reuses the existing scope and enters warm search when the writer is unreachable. `.venv/bin/python -m unittest tests.test_rag_index tests.test_rag_chat tests.test_rag_draft` passed.

### C2 · P1 · Fit defaults to CPU and Mac writers

**Problem.** `options.py:9–46` applies one budget. `logs/06-draft.log:3–17` took 60.5 s with defaults. `logs/07-draft-small.log:2–12` took 17.0 s with `-k 3 --evidence-chars 4000`. Both disclosed clipping. Different questions prevent a controlled speed comparison. `draft.py:447–483` collapses multiple causes into a Boolean.

**Fix and removal.** Resolve `--profile` or `RAG_PROFILE` in `options.py` before individual options. Use explicit flag > individual environment > selected profile > existing defaults. Keep eval depth independent. Start with these **proposed** budgets and measure on the same dev prompts. Keep generic defaults for unrecognized servers. Select Mac through `scripts/mac_writer.env` and document CPU selection. Keep the existing completion URL and model discovery. Use `RAG_PROFILE=cpu` for the CPU demo comparison and default `RAG_PROFILE` to `mac` in the sourced Mac profile. Do not infer writer hardware from the client OS.

| Profile | k | History chars | Evidence chars | Context tokens | Max output tokens | Images |
|---|---:|---:|---:|---:|---:|---:|
| `cpu` for local Qwen | 3 | 2,000 | 4,000 | 8,192 | 256 | 0 |
| `mac` for `mlx-community/gemma-4-12B-it-4bit` | 8 | 12,000 | 24,000 | 32,768 | 1,500 | 0 |

Retain joint input/output and image reserves. Use `Prompt.notices` for history removed, selected evidence clipped, images omitted and length stops. Distinguish deliberate omission of optional neighbors from clipping selected evidence. Remove per-anchor allocation of the whole shared cap and generic repeated warnings. Keep `mlx-vlm==0.8.4` per `scripts/mac_writer.env:1–4`. Document exact flags, overrides and units in both contract files.

**Accept.** `tests/test_rag_options.py` — `test_profile_precedence_and_multibyte_fit`, `test_only_real_clipping_warns` and `test_comparison_fits_both_profiles`. Compare generic and CPU on the same six batch prompts with identical cache state and warm server. Target lower median generation time and no lost required passages, unsupported figures or hidden stops. Record actual writer input tokens. Verify the Mac profile with `bash scripts/mac_smoke.sh` on Apple Silicon separately.

**Risk.** Treat these as proposed starting limits. Actual server capacities still need verification. Preserve explicit overrides and opt-in images. **Depends on** C1, D2.

Status: done · 74182f0 · Profile precedence and precise clipping notices passed options, agent, chat, citation, draft and image tests. Live CPU comparison and Mac inference await their writer environments.

### C3 · P1 · Explain rank and keep terminal output quiet

**Problem.** `logs/03-ask-paraphrase.log:22–29` shows rank 1 at 0.71 and rank 2 at 0.78. `ranking.py:70–89` fuses page ranks while `view.py:92–115` displays a cosine bar. Queued inputs appear before the prompt in `logs/08-chat-new.log:2–9`, captured under a pseudo-terminal by `cap.sh:9`.

**Fix and removal.** Label result order “Hybrid rank” and the value “cosine”. Remove the unlabeled bar if it competes for space. Preserve order, source links and numbering. Use `isatty` for prompts and live progress, plain result text on pipes and diagnostics on stderr. Keep `NO_COLOR` and narrow terminals usable. Test real pipes separately from `script` echo. Avoid changing terminal echo settings in the application to fix a capture artifact. Keep smoke timing tied to stable stage events if display lines change (`scripts/smoke.py:24–40`).

**Accept.** `tests/test_rag_view.py` and `tests/test_rag_chat.py` — `test_hybrid_order_with_nonmonotonic_cosines` and `test_pipe_has_no_prompt_echo_or_ansi`. Check a PTY, narrow display and direct piped stdin. No duplicated answer, misplaced trace or raw control sequence.

**Risk.** Output changes can break scripts and timing probes. Update their tests in the same commit. **Depends on** B4, D3.

Status: done · e364a15 · Hybrid rank is labeled and real pipes emit only results unless stage diagnostics are requested. Chat, view, draft, citation and index tests passed.

## D. Retrieval performance and precision

### D1 · P1 · Keep search warm across distinct questions

**Problem.** Fresh `ask` processes took 7.4, 6.9 and 7.1 s (`logs/03-ask-paraphrase.time`, `logs/04-ask-numeric.time`, `logs/05-ask-unanswerable.time`). The warm median is 81.779 ms. `engine.py:393–422,580–601,936–950` already loads Torch lazily and skips embedding on a vector hit. Distinct cold queries pay process and model initialization. `scripts/profile_retrieval.py:36–62` excludes startup.

**Fix and removal.** Add `chat --search-only` and `/ask QUESTION` through `run_chat`. Reuse `answer_question` and `render_ask`, with no writer discovery, generation or synthetic chat replies. Keep one embedder, reader and BM25 instance alive until exit, invalidating by identity as in A4–A7. Leave one-shot `ask` intact. Avoid a daemon, socket or second model server. Extend the existing profiler with `--startup` to measure process launch to first result, first model load, disk-vector hits and consecutive distinct searches in one process. Isolate the query cache in a temporary directory. Remove duplicate initialization and report the first query separately from steady state.

**Accept.** `tests/test_rag_chat.py` — `test_search_only_loads_once_for_distinct_questions` and `test_persistent_vector_hit_does_not_import_torch`. Compare the same ordered dev questions, one fresh process each versus one warm loop. Require identical ranks, one model load per loop and zero HTTP calls. Proposed Linux targets for `PYTHONPATH=. python scripts/profile_retrieval.py --startup` are under 1 s for a new-process disk hit and warm median/p95 at most 100/150 ms. Compute amortized time as total wall time for 10 distinct queries including initialization divided by 10. Require under 1 s amortized and report the separate first uncached wall time even if it remains near 7 s.

**Risk.** Higher resident memory and stale state across rebuilds. Release resources on exit and test a swap between questions. **Depends on** A4–A7, B2.

Status: done · 182a1fc · Warm search and persistent cache subprocess tests passed with `.venv/bin/python -m unittest tests.test_rag_chat tests.test_rag_index tests.test_rag_options`. Startup measurements are in the release verification.

### D2 · P1 · Reserve evidence for both sides of comparisons

**Problem.** `logs/17-draft-compare.log:3–12` announces two reads but exposes only Earth pages 143–145. The second raw sentence mentions Puerto Rico (`logs/writer_server.log:39–40`). Page 136 is missing from the supplied sources. `agent.py:62–83` announces reads before accepting them, checks coverage on expanded neighborhoods and tries only the first secondary hit. `draft.py:188–212,458–479` lets the first reading consume the shared budget. The capture alone cannot distinguish selection failure from clipping.

**Fix and removal.** First record selected, accepted and finally packed source IDs in a test. Plan from B2's clean clauses. Pick the first distinct supporting candidate per missing side, test coverage on the fitted text and reserve a short anchor excerpt per side before expanding neighbors. Redistribute unused room. Carry each surviving anchor with its `Reading` through clipping, image attachment and `/open`. Remove positional prefix pairing in `__main__.py:364–370` and premature “read” counts. If a side cannot fit or lacks evidence, name the missing side. Keep the existing bounded search count and one normal writer call.

**Accept.** `tests/test_rag_agent.py` and `tests/test_rag_options.py` — `test_large_first_neighborhood_cannot_starve_comparison`, `test_duplicate_first_secondary_hit_uses_next_distinct_page` and `test_missing_side_disclosed_without_invented_evidence`. Inspect the actual prompt and slot mapping, including the image fallback. At the demo budget require both Michael (page 144) and Puerto Rico (page 136) in the prompt. Keep the Java Sea/Bakken smoke and hard dev multi-hop all-pages@5 at 100% (`eval/RESULTS.md:127–132`).

**Risk.** Equal division can waste budget on a weak clause. Reserve anchors first and expand only useful context. **Depends on** A6, B1, B2.

Status: deferred · 0e0a526, 05b9dda · Comparison packing and duplicate tests passed. The report-only NASA replay still missed the required blackout source on page 136. `.venv/bin/python -m unittest tests.test_rag_agent tests.test_rag_options tests.test_rag_images tests.test_rag_cite tests.test_rag_session tests.test_rag_draft` passed.

### D3 · P1 · Distinguish uncertain retrieval from incomplete evidence

**Problem.** `logs/04-ask-numeric.log:2–11` reports low confidence despite retrieving the correct HST page 2, chunk c2, at 0.79. A top page can still lack one operand. The wheel figures are in c2 and the observatory weight in c1. This is a false alarm about the page match. Whether the writer has enough evidence to calculate a fraction is a separate question. `logs/05-ask-unanswerable.log:2–11` matches the battery topic without its chemistry. `engine.py:953–981` lets one absent opening word trigger the same warning for both.

**Fix and removal.** Keep `Decision` separate from ranking. Give the notice a reason such as weak match or missing attribute. Test a conservative rule on dev combining top cosine, separation from other pages and content coverage. Remove the unconditional first-missing-word warning. A quantitative question needing several facts should surface available operands and identify missing support, without manufacturing a result. Preserve the nearest passages and the empty-ranking-only abstention policy. Keep this change out of fusion.

**Accept.** `tests/test_rag_ranking.py` — `test_paraphrased_ratio_with_both_operands_is_not_a_weak_match` and `test_subject_match_does_not_prove_missing_attribute` with synthetic equipment examples. In `evaluation.metrics` count warnings on gold top-page matches and warnings on negatives separately. Require fewer false warnings on dev correct top hits with no loss of warnings on dev negatives, zero new refusals and identical ranked IDs. Report the numeric demo outcome after freeze only. If dev does not support a better threshold, keep ranking unchanged and describe the specific evidence gap without a categorical confidence claim.

**Risk.** Similarity is not answer correctness. Do not tune on the numeric capture or hard-code query terms. **Depends on** B2, D2.

Status: done · 0d1d3b2, 05b9dda · Dev-only warning calibration and tested display of both source operands. `.venv/bin/python -m unittest tests.test_rag_ranking tests.test_rag_eval tests.test_rag_agent tests.test_rag_view tests.test_rag_chat tests.test_rag_index` passed.

### D4 · P2 · Improve figure retrieval using caption context

**Problem.** Hard dev figure hit@1 is 42.86% and hit@5 is 85.71% (`eval/RESULTS.md:144–153`). `engine.py:211–232` skips low-text pages. `chunks.py:164–192` recognizes some captions by credit lines. `images.py:51–88` selects a facing image only after text retrieval.

**Fix and removal.** On dev, inspect missed figure pages through the original PDFs. Try one change in `ranking.BM25.build` and `engine._bm25_hits`. Add a small, deduplicated set of descriptive terms from a same-page figure heading to its caption posting. Keep the stored passage, page key and embedding text unchanged. Test a synthetic image-only neighbor with an explicit facing-page reference. Do not relabel a retrieved caption as a hit on a different gold page. Discard the experiment if it fails the gates. Avoid new models, OCR services or global rerankers.

**Accept.** `tests/test_rag_ranking.py` — `test_figure_heading_supports_caption_without_duplicate_vote` and `test_facing_image_does_not_change_ranked_page`. Keep only if hard dev figure hit@1 rises by at least one question, hit@5 stays at or above baseline and the shared dev precision and latency gates pass. Report `needs_image` separately. A page hit alone cannot establish visual understanding.

**Risk.** Headers and contents pages can swamp short captions. Exclude repeated boilerplate and preserve an unmodified baseline for comparison. **Depends on** D1, D3.

Status: skipped · Uncommitted scratch trial failed the dev gate. `.venv/bin/python -m src.rag eval --set eval/nasa_hard_v1.jsonl --split dev --k 5 --label caption-heading-trial` showed unchanged figure hit@1 and hit@5.

## Verification protocol

[Release measurements and reproduction commands](../eval/RESULTS.md#durability-release-verification) record the frozen retrieval results and CPU timings. [The PR write-up](PR_BODY.md#release-verification) records the transport fixture and remaining comparison gap.

**No tuning on heldout.** Keep v1, hard v1, follow-ups and their labels fixed. Develop on the union of the dev splits and independent synthetic fixtures. Treat demo questions of uncertain split membership, especially `04`, as report-only. Do not add them to training or dev selection. Capture version, corpus and set hashes, actual options and commands. Run the touched unittest module after each change. Before release run `.venv/bin/python -m unittest discover -s tests` and `.venv/bin/python -c "import sys,src.rag.investigate,src.rag.reader; assert not {'torch','sentence_transformers'} & sys.modules.keys()"`. Compare notebook failures with a fresh same-environment baseline because demo extras changed (`REPORT.md:14`).

**Gates.** `eval/RESULTS.md:13–26,155–174` records v1 heldout hit@5 **100%**, hard heldout **93.55%** and warm search **81.779 / 116.982 ms** median/p95. Heldout rankings were measured and warning-policy end-to-end values were derived. For dev compare unrounded JSON against `eval/results/warning-policy.json`. Protect v1 hit@1/3/5 of 95/100/100% and MRR 0.9750, hard 80.65/93.55/96.77% and MRR 0.8790, and zero false abstentions. Report both ranking-only and end-to-end rates, recall@5, MRR, abstention P/R/F1, false abstentions, warning counts and image subsets. A warning is never an abstention. Freeze a commit first, run heldout once per set and report any regression without retuning.

### Retrieval commands

Use a scratch copy so index, sessions, cache and output files cannot replace personal state. Run profiling on an otherwise idle box before starting the writer. Performance targets apply to this CPU only. For passage checks, read the scratch DuckDB with `SELECT source_path, locator, chunk_text FROM chunks WHERE source_path LIKE '%hst_overview_fact_sheet.pdf' OR (source_path LIKE '%earth_at_night_508.pdf' AND (locator LIKE 'p. 136%' OR locator LIKE 'p. 144%'))`. Keep the following shell variables for the demo.

```bash
cd /workspace/local-catalogue/tasks/forja-agentic-rag
source .venv/bin/activate
export RAG_EMBED_MODEL=google/embeddinggemma-2 HF_HUB_OFFLINE=1 PYTHONHASHSEED=42 OMP_NUM_THREADS=8
git rev-parse HEAD
work=$(mktemp -d)
py="$PWD/.venv/bin/python"
mkdir -p "$work"/{src,eval,data/raw,scripts}
cp -R src/{__init__.py,rag} "$work/src/"
cp eval/nasa*.jsonl "$work/eval/"
cp scripts/profile_retrieval.py "$work/scripts/"
cp data/raw/{earth_at_night_508,hst_overview_fact_sheet,hubblefocusgalaxies}.pdf "$work/data/raw/"
cd "$work"
sha256sum eval/*.jsonl data/raw/*.pdf
python -m src.rag index --data data/raw
python -m src.rag eval --set eval/nasa_v1.jsonl --split dev --k 5
python -m src.rag eval --set eval/nasa_hard_v1.jsonl --split dev --k 5
python -m src.rag eval --followups resolved --split dev --k 5
PYTHONPATH=. python scripts/profile_retrieval.py
PYTHONPATH=. python scripts/profile_retrieval.py --startup  # after D1
```

Only on the frozen candidate in its matching scratch copy, with the exports above, run the following.

```bash
python -m src.rag eval --set eval/nasa_v1.jsonl --split heldout --k 5
python -m src.rag eval --set eval/nasa_hard_v1.jsonl --split heldout --k 5
```

### Terminal replay on this Linux box

Executor only, after freeze. Use the public NASA prompts. Ensure no writer or notebook is running. The supplied `/workspace/forja-demo/writer_server.py` logs raw text, uses cached weights only and listens on loopback. Run this Bash block in the same shell. `/workspace/forja-demo/cap.sh:5–12` changes directory and wraps commands under `script`. Use `exec` and check the recorded child exit status. Use fresh capture names, never overwrite the evidence.

```bash
(
  set -euo pipefail
  demo=/workspace/forja-demo
  tag="fix-$(basename "$work")"
  export SHELL=/bin/bash NO_PROXY=127.0.0.1
  unset RAG_LLM_MODEL
  "$py" -c 'import socket; socket.socket().bind(("127.0.0.1",8099))'
  "$py" -u "$demo/writer_server.py" >"$work/writer_server.log" 2>&1 &
  pid=$!
  trap 'kill "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true' EXIT
  for i in {1..90}; do
    kill -0 "$pid"
    if grep -q 'Listening on' "$work/writer_server.log"; then break; fi
    sleep 1
  done
  grep -q 'Listening on' "$work/writer_server.log"
  curl -fsS http://127.0.0.1:8099/v1/models | grep -F 'Qwen/Qwen2.5-1.5B-Instruct'
  capture_catalog() {
    local label="$tag-$1" args
    shift
    printf -v args '%q ' "$py" -m src.rag "$@"
    "$demo/cap.sh" "$label" "$label" "cd '$work' && exec $args"
    grep -q 'COMMAND_EXIT_CODE="0"' "$demo/logs/$label.log"
  }
  capture_catalog paraphrase ask -k 3 "In massive ellipticals, how can overheating the halo choke off the flow that sustains a central jet?"
  capture_catalog numeric ask -k 3 "What fraction of the observatory approximate weight is accounted for by all its reorientation wheels together?"
  capture_catalog missing ask -k 3 "What battery chemistry stores power for Hubble during the shadowed portions of each orbit?"
  capture_catalog battery draft -k 4 --evidence-chars 6000 "What stores Hubble's power while it is in Earth's shadow?"
  capture_catalog compare draft -k 4 --evidence-chars 6000 "Compare how Hurricane Michael and the Puerto Rico blackout appear in the nighttime lights. Answer in two sentences with passage numbers in brackets, like [1]."
  printf '%s\n' "What do the four reaction wheels on Hubble do?" /quit |
    capture_catalog start chat --session wheels --k 4 --evidence-chars 6000
  printf '%s\n' "How much does each one weigh?" /thread /quit |
    capture_catalog resume chat --session wheels --k 4 --evidence-chars 6000
  printf '%s\n' "What stores Hubble's power while it is in Earth's shadow? Cite the passage like [1]." /quit |
    capture_catalog cite chat --session power --k 4 --evidence-chars 6000
  printf '%s\n' "How big is Hubble compared to a school bus?" "And how heavy is it in pounds?" /quit |
    capture_catalog bus chat --session bus --k 3 --evidence-chars 4000
  printf '%s\n' "How far above Earth does it orbit?" /quit |
    capture_catalog orbit chat --session bus --k 3 --evidence-chars 4000
  printf 'Capture prefix %s/logs/%s\n' "$demo" "$tag"
)
```

Compare the new `/workspace/forja-demo/logs/<tag>-*.log` and `.time` files with the original captures and `$work/writer_server.log`. Record first response, generation, wall time, final evidence, warning, citation status and resumed topic. For C2 use the questions after the last `|` in `logs/batch-draft.txt` with each profile and matched caches. Score cited, uncited, excerpt and unsafe output separately. Skip the binary grep in the external test procedure (`/workspace/forja-demo/batch.sh:8`) since it would count a labeled uncited draft as cited. Do not infer answer faithfulness from retrieval metrics or a successful HTTP response.
