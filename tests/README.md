# Tests

These tests ship a fictional catalog. They do not open `data/`.

## Use your own table

1. Copy [fixtures/findings.csv](fixtures/findings.csv), or point a test at another CSV.
2. Keep the header: `record_id,study_label,outcome,group,timepoint,statistic,reported_value,unit_text,definition_used,page_or_table,exact_quote,notes`.
3. Put your own rows in. `exact_quote` must contain `reported_value`, or the row is rejected.
4. Lines starting with `#` are ignored.

```bash
.venv/bin/python -m unittest tests.test_investigate
```

After editing another test module, run that module the same way, for example `tests.test_rag_cite`.

Do not commit `data/`, `notes/`, `notebooks/`, or `docs/`.
