# Cortex kDB

Cortex compiles VLA research papers into a local DuckLake knowledge database. Its Pydantic AI agent extracts claims, resolves names against the ontology, locates the supporting PDF text or table cells, and writes highlights and typed actions. The QA agent reads lake rows and returns citations that can be opened as images.

This checkout includes the 31 versioned source PDFs, ontology pages and ten seed annotations. The working lake, extraction cache and question history live under `lake/` on your machine. A completed library build produces two exports for submission.

## Run the paid OpenRouter build

Run from the existing project directory on your Mac. The PDFs, lake, checkpoints and annotations stay there. OpenRouter handles model inference. The tracked model profile uses `google/gemma-4-26b-a4b-it`. Graders can supply their own compatible model configuration.

Set a non-resetting credit limit on your OpenRouter **key** before use. The launcher defaults to a $1 spending ceiling. It checks the key's remaining budget and prompts for the key privately when `OPENROUTER_API_KEY` is unset. It only passes the secret in memory. OpenRouter can impose a separate minimum when you buy account credits.

If an ingest is running, press Ctrl+C in its terminal and wait for the shell prompt before starting another writer. Keep the `lake/` directory and the existing `[lake]` settings. For a resumed installation:

```sh
uv sync --locked
caffeinate -i uv run python scripts/openrouter.py ingest-library
```

The batch verifies completed paper hashes, versions and recorded rows before skipping them, including checkpoints made with Ollama. The first unfinished paper is extracted using the paid model. Existing model-specific chunk files stay on disk. New successful chunks can be reused on subsequent runs with the same configuration. The launcher groups up to two pages per request within the context budget. Use `--limit 1` to time a single paper. `caffeinate` is optional on macOS.

Check progress in a separate terminal without opening the active lake:

```sh
uv run kdb coverage
uv run kdb coverage --paper 2304.13705
```

The counts are the rows touched in the original paper run. Review skipped training links, missing result conditions and partial pages against the PDFs. To re-extract flagged pages of an already completed paper with their chunk context, after the main run finishes:

```sh
uv run python scripts/openrouter.py ingest-library --paper 2304.13705 --review-skips
```

The review writes supported rows through the normal actions, preserves the initial report and records a separate report in `lake/reviews/`. Review remaining omissions before packaging Submission 1.

## Build the initial 30 papers

To apply facts already saved in an existing extraction cache, run this from the repository.

```sh
uv run --offline kdb reprocess-cached
```

This command uses the existing lake and registered PDFs. It reads cache payloads across
historical prompt versions, checks their digests, revalidates quotations and table cells,
and replays captured semantic table plans from failed diagnostics through the current
compiler and writer. Recovered plans are checked against the source PDF's current table
cells and evidence locators; unresolved conditions remain rejected. It makes zero model
requests and preserves cache files and ingestion checkpoints. Reports under `lake/reprocessing/` include
before/after row and training-link counts, rejected facts, missing complete cache pages,
validation and grounding errors, plus per-paper semantic-plan replay counts and rejections.
Partial cache entries and recovered plans supply independently validated facts and remain
marked partial. Facts absent from the saved cache and failed diagnostics require further
extraction.
The held-out paper is replayed only if it is already registered in the lake.
Use `--cache-dir PATH` when your cache is stored elsewhere. Reruns merge supported rows
and preserve earlier evidence. A nonzero exit status indicates unavailable papers or
validation errors, with details saved in the report.

On a fresh installation only, initialize the lake and seed the ontology before the first batch:

```sh
uv run kdb lake init --team hm3686
uv run okf-seed kdb
uv run python scripts/openrouter.py ingest-library
```

For an existing Submission 1 lake, run the same launcher with `ingest-library --refresh` to
re-extract all 30 initial papers using the scientific coverage pipeline. It resumes through
`lake/coverage-checkpoint.json`. The original checkpoint and extraction cache stay on disk.
The revised requests have their own cache keys. Existing rows and evidence are merged through
typed actions, so prior evidence indices remain valid. Use `uv run kdb coverage --refresh`
to inspect the resulting batch report.

Rerun the same batch command after an interruption. Per-paper reports, skipped facts, potential conflicts and token counts are in `lake/ingestion-checkpoint.json`. A cached chunk is revalidated before reuse. Review the reports and spot-check the highlighted claims. To exercise a 29-to-30 paper update, start with `uv run kdb ingest-library --limit 29`, commit the generated bundle and note the snapshot, then run the batch again. The reserved LIBERO-Plus paper is excluded from both commands.

Commit the reviewed bundle on the same branch and package it before starting the held-out paper. Use an output folder with enough room for the export and a temporary restore.

```sh
git add kdb
git commit -m "Record the initial 30-paper kDB"
uv run kdb submission 1 ../cortex-submissions
```

## Apply LIBERO-Plus and package the final state

```sh
uv run python scripts/openrouter.py ingest kdb/papers/2510.13626.pdf --report lake/libero-plus.json
```

Inspect the new rows, warnings and candidate disputes in that report. If the two source passages establish a contradiction under comparable conditions, record both evidence references before taking the final snapshot.

```sh
uv run kdb contest '<claim-row-IRI>#evidence/0' '<disputing-row-IRI>#evidence/0' --confirm
```

```sh
git add kdb
git commit -m "Record the LIBERO-Plus incremental update"
uv run kdb submission 2 ../cortex-submissions
```

Each `submission-N` directory contains the course-compatible `<team>-<snapshot>/` export, its hash manifest, a receipt identifying the Git commit, and verification results. Packaging restores the export into a temporary directory and runs the official validator and grounding tools against the restored lake and committed bundle. Submission 1 checks every instance evidence digest against the initial library. Submission 2 compares the two Git revisions and lake snapshots, and writes `changes.json` with row/page edits, logged actions, reviewed disputes and candidates. Review the generated `findings.md` against the source passages and add any interpretation of superseded claims before submitting the two-page report. The underlying `kdb export <folder>` command is also available for intermediate snapshots.

## Ask, inspect and evaluate

```sh
uv run python scripts/openrouter.py ask --show --save "Using the Octo and OpenVLA papers, give one supported training claim from each and cite both."
uv run python scripts/openrouter.py ask "What serial number is engraved on the robot in my kitchen today?"
uv run okf-validate kdb
uv run okf-ground kdb
uv run kdb history --paper 2406.09246
uv run kdb history --id 1 --json
```

`--show` prints PNG paths and displays the crops inline in iTerm2. `--save` stores an analyses row after citation checks and changes the lake snapshot. Run demo writes after both exports or before committing the state they belong to. History retains the model conversation, claim-level citations, Git revision, snapshot and token counts.

The evaluation script asks the multi-paper and unanswerable questions in `scripts/qa_cases.json`. It records answers and citations, compares answerability and required paper coverage, and sums model-reported tokens in `lake/qa-evaluation.json`. Inspect the quoted evidence to score factual correctness. Use `--cases` for additional questions or the same question set used by a baseline.

To store an arithmetic comparison, review the result IRIs and their experimental protocols, then run `uv run kdb compute difference '<first-result-IRI>' '<second-result-IRI>'` or `uv run kdb compute mean <result-IRIs...>`. A difference subtracts the second value from the first. The computation row includes the executable Python, ordered inputs and source evidence.

For an offline CLI and storage check, run `uv run pytest -q`. The suite uses scripted models and temporary lakes. To check the assigned PDFs and prompt sizes without inference, run `uv run python scripts/preflight_library.py`.

## Final hand-in

Record one uncut screen capture showing the multi-paper answer and its highlighted citations, an unsupported question and refusal, saving a grounded answer, both official checks on the saved state, and question history. Inspect the displayed evidence for each claim. The course compares the final kDB against PaperQA2 on the same model and token budget. The local QA script records citations and usage for review.

Put both verified exports in the shared Drive folder and the finished findings report with Submission 2. Replace these placeholders with staff-accessible links before submitting the GitHub URL.

- Submission 1 export: pending
- Submission 2 export and findings report (two pages maximum): pending
- Uncut demo video: pending
