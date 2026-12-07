# Scientific table compiler

This changes the extraction architecture, not just retry and batch sizes.

- Local Docling parses table geometry. The existing PDF adapter reads the actual cell text from the original paper.
- A separate Pydantic AI agent emits shared protocols, physical row/column mappings, and evidence-backed model attributions. It does not emit measurement values. Recoverable legacy plan shapes are normalized locally before evidence validation, avoiding a second model request for schema repair.
- Python constructs `TableResultFact` records using the original grid, validates each field-bound source and measurement through the existing locators, and reports unclassified numeric cells or empty plans as partial/review-required rather than success. Numeric-looking model names are not treated as omitted measurements.
- Table groups receive a bounded excerpt from adjacent PDF pages, with those source pages explicitly allowed for exact citations. This supplements same-page captions and already grounded prose; it does not borrow conditions from other experiments.
- The compiler validates each protocol condition against its own table caption or header before generating result facts. Task axes are split into separate protocols and regions. When extracted header text is clipped, the full task phrase must be present in the PDF and geometrically overlap the selected header cell; broad fuzzy matching is not used.
- RoboVLMs' four SIMPLER task labels and Google Robot setup are now source-cited ontology terms. The writer applies the existing required-condition and ontology-resolution checks; ambiguous identities and other unknown terms remain fail-closed.
- The semantic plan has its own versioned cache key. Earlier prose caches and original table caches remain untouched; incompatible semantic plans are not silently reused. The existing original parser is still available.
- Groups cover a physical table unless its source exceeds the existing input budget. New table requests have a one-request limit and a default 3,072-token generation cap. Newly requested prose also has a generation cap. These are per-group limits, not a guaranteed monetary budget; provider compliance and transport retries are outside the agent's control.

## Installation

Stop all ingestion processes first. From the project root:

```bash
unzip -o ~/Downloads/cortex_semantic_compiler.zip -d .
uv run --offline --no-sync python install_semantic_compiler.py
```

Requires the preceding Docling and batching integrations already installed. Installation does not run Docling, call a model, delete cache files, or modify the lake. Do not commit `.before-semantic-compiler` backup files.

## Actual ingestion (only when ready to spend existing model budget)

```bash
CORTEX_PDF_PARSER=docling CORTEX_CHUNK_REQUEST_LIMIT=1 \
uv run python scripts/openrouter.py ingest-library --paper 2412.14058 --pages-per-chunk 1
```

The original strict OpenRouter key limit remains mandatory. The model output can still be incomplete or scientifically incorrect; semantic evidence is not proven by coordinate validation alone. No live execution against the Mac project or regression suite was performed. This is a new compiler stage, not a guarantee of paper-wide coverage. Unknown ontology terms still require source-grounded review; they are not added automatically. The held-out paper is still protected by the existing initial-library CLI.
