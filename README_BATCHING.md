# Docling batching v2

Apply after the previously installed Docling and bounded retry patches. This groups consecutive table rows up to 32 candidate measurements (rather than 12) or 24 rows, and respects the existing prompt budget. An individual wide row is kept intact. It retains row indices and evidence validation; it does not change table geometry or scientific context resolution. Legacy parser mode retains its original batching. Identical historical prompts can reuse validated old parser cache entries. Changed groups need new requests; all old caches remain on disk.

Run `uv run --offline --no-sync python apply_docling_batching.py` from the repository root, then `uv run --offline --no-sync python preview_docling_batches.py --paper 2412.14058`. Preview uses the existing layout and assumes the 32768-token configuration. No agent or database writer is created. The default cell cap is a heuristic; override with `CORTEX_TABLE_CELL_LIMIT=48` if necessary, but higher limits may exceed model output capacity. Do not resume paid ingestion unless the plan is reasonable. Keep the same cell cap for preview and ingestion. Do not commit backups.

The patch was syntax checked, not run against the user's Mac or the actual RoboVLMs layout. No regression tests were run. Reduced chunk count does not guarantee improved extraction, and document-level condition resolution is still outstanding.
