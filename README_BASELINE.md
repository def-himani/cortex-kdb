# Minimal end-to-end baseline

This archive adds only `scripts/run_baseline.py`. It does not replace or delete any existing extraction, recovery, ontology, writer, query, submission or cache files. The older extraction and repair paths are bypassed when this script is run. The existing Docling layout adapter, PDF evidence locator, Pydantic fact models, official row writer and validators remain in use.

From the project root (stop any running ingestion first):

```sh
unzip -o ~/Downloads/cortex_baseline.zip -d .
uv run python scripts/run_baseline.py
```

Uses the current capped OpenRouter profile and assigned 30-paper library, missing papers first. It excludes the held-out paper. For each paper, it reads local PDF pages and selected Docling/reconstructed table grids, sends straightforward prose and table-block prompts, saves raw responses, validates candidates independently and writes grounded facts through the existing writer. Missing optional conditions are deferred; no invented data or bypass of grounding. On interruption, rerun the same command; saved baseline responses are reused and written rows are upserted by existing typed actions. The previous extraction caches remain intact; they are not treated as proof of baseline coverage, so the first baseline pass will make new requests even for previously cached pages. New grounded facts are also stored in the existing chunk-cache format for later recovery.

`lake/baseline-raw/` contains raw extraction candidates and rejection reasons, `lake/chunk-cache/` contains validated facts, and `lake/baseline-report.json` contains paper and chunk status, writer skips and validation exit codes. A nonzero exit and `review_required` are expected if evidence or conditions remain unresolved. This is not a scientific-completeness or final submission guarantee. The existing QA and submission commands are unchanged.

Checks performed: syntax, synthetic text/table splitting, cell selection, unsupported-condition omission, independent candidate rejection and actual ChunkCache round-trip with a fake model and stub evidence checks. The real course dependencies, OpenRouter and user's lake were not available for integration testing.
