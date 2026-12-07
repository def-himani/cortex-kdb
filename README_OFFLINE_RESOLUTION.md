# Offline ontology and dataset identity recovery

Install by extracting this archive at the existing project root. It adds one module; it does not replace the semantic compiler or other project source files. Requires the earlier `context_resolution` module, the Docling integration, the existing lake, registered PDFs, and the saved chunk cache.

Run the following from the project root. It processes RoboVLMs first if selected; omit `--paper` to process all registered initial-library papers.

```sh
CORTEX_PDF_PARSER=docling uv run --offline --no-sync python -m kdbagent.offline_resolution --paper 2412.14058
```

No model construction, API calls, new parser invocation, key prompt, database reset, cache deletion, or checkpoint status changes. It reads cached facts and independently re-grounds them, checks the assigned PDF hash, creates only explicitly named and verified action-task ontology terms through the existing typed SeedOntology helper, resolves uniquely matching dataset separator/spelling variants against existing rows, and replays through the existing grounded writer and official checks. It records actual before/after counts, rejected facts, new terms, and remaining unresolved conditions in `lake/reprocessing/offline-resolution-*/report.json`.

This is intentionally conservative: it will not invent benchmark, suite, embodiment, dataset collection method, or unnamed task labels. It cannot restore cells missing from the extraction cache, and may not recover a particular task if the evidence does not contain a uniquely locatable explicit label. It does not mark papers complete. This is a recovery pass for existing caches, not a replacement for future ingestion logic. Syntax was checked; the live project/lake was not available here, so the number of new valid rows is unknown until the command runs.
