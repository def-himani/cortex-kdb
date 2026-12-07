# Local Docling table integration

For the cortex-kdb `fix/library-scientific-coverage` implementation at 55ffbf0, including the earlier bounded retry patch. This is an additive parser adapter, not a replacement agent. It uses local Docling layout/table models, native PDF text and the original `kdb_tools.locate` evidence checks. Pydantic AI remains the scientific extraction agent and writes through your existing typed actions. Do not delete any existing cache, PDF, checkpoint, or lake file.

## Apply from project root

```bash
unzip -o ~/Downloads/cortex_docling_integration.zip -d .
uv run --offline --no-sync python apply_bounded_ingestion.py
uv run --offline --no-sync python apply_docling_integration.py
uv venv --python 3.11 lake/docling-venv
uv pip install --python lake/docling-venv/bin/python 'docling>=2,<3'
```

The bounded-ingestion installer is included in case not already installed; it is idempotent. Apply it first. Both source installers refuse unexpected source blocks. The separate Docling environment avoids replacing your existing dependencies/lockfile. If Python 3.11 is absent, uv may download it. The first local conversion downloads pretrained layout/table weights. No document is uploaded by the parser; remote inference is disabled. Installation and model weight downloads require network access and disk space.

## Parse one PDF locally

```bash
uv run --offline --no-sync python -m kdbagent.docling_layout --paper 2412.14058
```

The first conversion may take time. The cached layout is saved under `lake/docling-layout/<PDF SHA256>.json`. This command doesn't change lake rows or call OpenRouter. The parser reports candidate tables, not accepted results.

## Continue ingestion using the new parser

Only after local parsing succeeds and you choose to spend the remaining key budget:

```bash
CORTEX_PDF_PARSER=docling CORTEX_CHUNK_REQUEST_LIMIT=3 \
  uv run python scripts/openrouter.py ingest-library --paper 2412.14058 --pages-per-chunk 1
```

It uses the new parser's candidate grids and retains previously recognized grouped geometry tables. The original parser's indices stay fixed for old cached facts; new grids have appended indices. The original PDF supplies the cell text; exact quote/value and bounding box checks still apply. New Docling prompts have their own cache identity, so **some previously extracted chunks may need new model calls**. All historical files remain on disk; old parser mode retains its original cache fingerprint. Keep layout JSON sidecars for later offline replay of Docling table facts. Do not run the held-out paper before Submission 1 is exported. The per-chunk limit bounds agent-loop requests, not overall spending or transport retries. OpenRouter's existing credit cap remains authoritative.

## Limitations

Condition recovery is restricted to field-bound evidence in a result's own table or adjacent-page context. A missing condition can be resolved only when a unique ontology term is present in that result's cited evidence, or when a cited suite has a unique ontology parent; the writer does not borrow conditions from other experiments. Unknown labels and ambiguous identities still require explicit review. Local Docling may miss or misinterpret tables, especially complex grouped headers and figures. The adapter rejects uncertain coordinates and uses native PDF cell text, so some candidate grids may not be usable. Docling mode deliberately avoids arbitrary legacy text-aligned table candidates, trading some recall for fewer false table prompts. All existing official grounding checks remain. No regression suite or end-to-end Docling execution has been performed in the target Mac environment; initial integration and exact cell geometry need verification by actual use. Do not commit `.before-docling` or `.before-bounded` backups, the separate environment, API keys, or lake/cache files. Commit the Python source and documentation when ready.
