# Baseline extraction correction

Overwrite only `scripts/run_baseline.py` with this archive. The original baseline ZIP remains a rollback copy. All advanced recovery modules, PDF parsing, chunk boundaries, evidence checks, official writer and validators are unchanged.

Run from the project root:

```sh
unzip -o ~/Downloads/cortex_baseline_v2.zip -d .
uv run python scripts/run_baseline.py
```

The extractor uses normal Pydantic AI text output with a compact JSON array, not whole-response structured-output retries. The existing fact schemas and PDF evidence checks still validate each individual candidate. Table type is supplied by Python because a table request already defines the type; all six cell coordinates must be explicit. No numerical values are inferred. New raw responses and malformed JSON diagnostics are persisted separately from v1 caches. Clean v1 chunks are reused; partial v1 chunks are attempted again and valid historical facts are retained. Old invalid candidates remain visible. A new prompt produces a new cache identity. V2 cached responses are reused on restart; malformed responses are retried on restart. Remaining coverage deficiencies require review. The output cap is up to 8192 tokens (subject to model context).

Tests: syntax, JSON parsing, table format adapter, cache preservation/reuse, malformed JSON logging, and independent validation with a stub. No live model or actual DuckLake test was possible here. This does not establish live extraction improvement or scientific completeness.
