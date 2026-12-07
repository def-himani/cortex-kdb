# Scientific context recovery for cortex-kdb

Base: `fix/library-scientific-coverage` at `55ffbf01e1d8700289beccde7bffd17c581fcebe`.

This is a new implementation of the unfinished Codex context-recovery stage, not a copy of the lost cloud working tree. It is additive: copy `kdbagent/context_resolution.py` into the existing project's `kdbagent/` folder. No existing source file needs replacing. It depends on the committed `reprocess.py`, `writer.py`, `rt2_ontology.py` and existing installed dependencies.

## First run: offline recovery

From the project root, with ingestion stopped:

```bash
uv run --offline --no-sync python -m kdbagent.context_resolution
```

This is a real write operation, not an audit. It reads historical cached facts, applies grounded RT-2 ontology extensions and explicitly cited context, recovers eligible training-stage labels, and submits supported facts through the existing typed writer. It excludes the held-out paper. No model API calls are made. The original PDFs, old cache files and ingestion checkpoints are not rewritten. The action log, lake, ontology and annotated copies are updated for accepted claims. Keep the existing lake intact; make a backup/export before applying changes if you need a rollback point.

The command prints live counts before and after and runs the required structural validation and grounding checks. A zero-result outcome is reported as failure. The detailed report is saved under `lake/reprocessing/context-*/report.json`.

## Optional targeted inference (only when you have a permitted model budget)

```bash
uv run --offline --no-sync python -m kdbagent.context_resolution --model-calls --new-terms --max-requests 10
```

This explicitly permits up to 10 new targeted inference requests using the existing `models/openrouter.toml` profile and a positive non-resetting OpenRouter key limit of at most $1. `uv --offline` only disables dependency network access; `--model-calls` enables the configured model's API. No account top-up is performed. The agent receives original cached facts, missing field names, ontology labels and selected source PDF pages; it is instructed not to change the original measurement or primary evidence. The application checks every returned quotation, resolves supported existing ontology terms or seeds explicitly named terms through `SeedOntology`, and submits grounded records through the existing writer. Model responses are stored separately in `lake/context-repair-cache/`; the exact matching prompt cache can be reused by later model-enabled runs. Inference errors stop further requests in the current invocation. To focus on a specific paper, append `--paper 2307.15818` (repeatable).

This stage cannot reconstruct measurements that were never extracted or prove that every quotation semantically supports its claim; the course's manual grounding requirement still applies. It does not ingest the unprocessed papers or finalize the submissions. Do not treat a valid schema or zero structural validation errors as proof of full coverage. The implementation has not been runtime-tested against your Mac lake; no regression tests or model requests were run in producing this archive. Existing code and caches are intentionally preserved.
