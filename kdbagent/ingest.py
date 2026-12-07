"""Ingest a research paper and add its knowledge to the lake.

The ingestion pipeline:
1. Prepare context-aware PDF chunks.
2. Register the original PDF.
3. Extract structured facts using Pydantic AI.
4. Validate extracted evidence against the original PDF.
5. Convert extracted facts into database rows.
6. Validate the written rows and their evidence.

All database modifications must use typed actions.
"""

from __future__ import annotations

import json
import os
import re
from hashlib import sha256
from importlib.metadata import version
from time import perf_counter

from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Literal

from kdb_tools import guard
from kdb_tools.actions import Context
from kdb_tools.actions.objects import RegisterMedia
from kdb_tools.agent import Chunk, Quote, evidence, extraction_agent, problems_with
from kdb_tools.media import sha256_of
from kdb_tools.tools import Checked, KdbTools
from pydantic import BaseModel, Field, FiniteFloat
from pydantic_ai import Agent, ModelRetry, RunContext, capture_run_messages
from pydantic_ai.messages import ModelMessagesTypeAdapter, RetryPromptPart

from .request_budget import RequestBudget
from .retrieval import Retrieval
from .library import PAPERS, paper_origin
from .chunking import ChunkingFailure, GroupedChunk, calculate_prompt_budget, iter_pdf_chunks
from .chunk_cache import ChunkCache, USAGE_KEYS
from .writer import write_extracted_rows, trial_quote, attributed_model

from .tables import (
    TableResultFact,
    TableEvidenceError,
    locate_table_result,
)


# --------------------------------------------------
# Structured extraction schemas
# --------------------------------------------------


class EvidenceFact(Quote):
    """Base class for facts supported by PDF evidence."""

    entity: str = Field(
        min_length=1,
        description="Name of the entity exactly as identified in the paper",
    )

    sentence: str = Field(
        min_length=1,
        description="One factual statement supported by the quoted evidence",
    )


class Fact(EvidenceFact):
    """Descriptive knowledge about a model, dataset or benchmark."""

    kind: Literal["model", "dataset", "benchmark"]

    aliases: list[str] = Field(default_factory=list)

    model_class: str | None = None

    collection: list[str] = Field(default_factory=list)

    embodiments: list[str] = Field(default_factory=list)

    tasks: list[str] = Field(default_factory=list)

    modalities: list[str] = Field(default_factory=list)


class TrainingFact(EvidenceFact):
    """A reported relationship between a model and a training dataset."""

    kind: Literal["training"]

    dataset: str = Field(
        min_length=1,
        description="Name of the dataset used to train the model",
    )

    role: str | None = Field(
        default=None,
        description="Reported dataset role, such as pretraining or fine-tuning",
    )


class ResultFact(EvidenceFact):
    """A quantitative experimental result reported in the paper."""

    kind: Literal["result"]

    value: FiniteFloat = Field(
        description="The reported numerical result without conversion",
    )

    metric: str = Field(
        min_length=1,
        description="Reported metric, including its unit when available",
    )

    task: str | None = None
    benchmark: str | None = None
    suite: str | None = None
    embodiment: str | None = None
    perturbation: str | None = None

    trials_evidence: Quote | None = None
    trials: int | None = Field(
        default=None,
        gt=0,
        description="Number of trials if explicitly reported",
    )


ExtractedFact = Annotated[
    Fact | TrainingFact | ResultFact | TableResultFact,
    Field(discriminator="kind"),
]


class ChunkFacts(BaseModel):
    """Collection of structured facts extracted from a PDF chunk."""

    facts: list[ExtractedFact] = Field(default_factory=list)


# --------------------------------------------------
# Extraction instructions
# --------------------------------------------------


INSTRUCTIONS = """
EXTRACTION SCOPE — MANDATORY:

Extract only information relevant to the knowledge database.

1. A model is a learned algorithm, policy, or neural network.
   A simulator, environment, robot, sensor, benchmark, or
   hardware component is NOT a model.

2. A dataset is a collection of training or evaluation data.
   An environment by itself is NOT a dataset.

3. A result is a measured experimental performance outcome.
   Hardware specifications, image dimensions, observation
   spaces, action dimensions, and configuration parameters
   are NOT experimental results.

4. Use table_result ONLY for experimental performance tables
   containing measured numerical outcomes attributed to models.

   Do NOT extract table_result facts from tables describing:
   - Camera resolutions
   - Sensor specifications
   - Observation spaces
   - Action spaces
   - Hardware configurations
   - Architecture dimensions

5. Every table_result must contain:
   kind, entity, sentence, page, table, row, column,
   header, cell_text, value, and metric.

   The value must be a single numerical measurement.
   Expressions such as 200x200x3 are not numerical results.

6. Prioritize distinct, useful, well-supported facts.
   Do not generate a fact for every sentence.
   Avoid redundant descriptions of the same entity.
   Cover every evidenced model-dataset training link and each distinct
   supported experimental result in the supplied pages. Use lookup_name
   for canonical terms. Collect the task, benchmark, suite and robot
   from the caption or surrounding text when explicitly established.
   For training datasets also extract their supported collection methods.
   For a reported trial count, supply trials_evidence with the exact
   quote and its page. Omit an unknown count. Never infer a trial count
   from a percentage, dataset size or number of tasks.

7. Copy quotations directly from the supplied text.
   Never reconstruct, paraphrase, or complete a quotation.

8. Return {"facts": []} when no relevant supported facts exist.
   An empty valid response is better than an invented fact.

Before returning, verify that the JSON is complete and that
every opening bracket and brace is correctly closed.

MANDATORY OUTPUT FORMAT:

Return one JSON object containing a "facts" array. Each item in
"facts" must be a flat JSON object with a "kind" field. Never wrap a
fact in a nested object named "model", "dataset", "benchmark",
"training", "result", or "table_result".

For every textual fact, put kind, entity, sentence, quote and page
at the same level. Use the exact field names from the schema:
- entity, not name or model
- sentence, not description
- quote, not evidence
- collection (a list), not collection_method
- role, not training_role
- value (a JSON number), not result_value

These are formatting examples only. Do not copy the placeholder
entities, statements, quotations, page numbers or numerical values.
The actual output must contain only facts supported by the supplied pages.

Model:
{"kind":"model","entity":"ExampleModel","sentence":"Supported model description.","quote":"Exact source quotation.","page":1}

Dataset:
{"kind":"dataset","entity":"ExampleDataset","sentence":"Supported dataset description.","quote":"Exact source quotation.","page":1,"collection":["Teleoperation"]}

Training:
{"kind":"training","entity":"ExampleModel","sentence":"Supported training relationship.","quote":"Exact source quotation.","page":1,"dataset":"ExampleDataset","role":"Fine-tuning"}

Result:
{"kind":"result","entity":"ExampleModel","sentence":"Supported experimental result.","quote":"Exact source quotation.","page":1,"value":53.9,"metric":"success rate (%)"}

For table_result, use the supplied table-result schema with the exact
required table and cell coordinates. All fields must be flat, too.
For benchmark, use the same flat textual format as model, with
"kind":"benchmark".

Use actual PDF page numbers. Copy quotations verbatim, not paraphrases.
Preserve the reported number and unit separately (e.g. 53.9% means
"value":53.9 and "metric":"success rate (%)"). Never invent evidence
or missing conditions. Omit unsupported facts. If no relevant facts
are supported, return {"facts":[]}.

Before returning, check every fact for the correct kind, flat structure,
required fields and exact field names. Return the complete facts array.

You extract structured knowledge from research papers about
vision-language-action models and robotics.

Extract the following types of facts:

1. model:
   Descriptions of models and their characteristics.

2. dataset:
   Descriptions of datasets and their characteristics.

3. benchmark:
   Descriptions of benchmarks and evaluation protocols.

4. training:
   Explicit relationships between models and training datasets.
   Use entity for the model name.

5. result:
   Reported quantitative experimental results supported by prose.
   Use entity for the evaluated model name.

6. table_result:
   Reported quantitative experimental results from structured tables.
   Use entity for the evaluated model name as written in the model cell.

Evidence requirements:

- Every fact must have supporting evidence from the supplied pages.
- For textual facts, copy the quote verbatim from the paper.
- For table_result facts, provide the exact cell contents and indices.
- Page numbers are PDF page numbers starting from 1.
- Do not invent facts, names, values or evidence.
- Ensure the evidence supports the extracted statement.
- Extract only facts relevant to the knowledge database.

Entity classification requirements:

- Record aliases only when the paper explicitly identifies them
  as alternative names for the same entity.
- Never treat different model variants as aliases.
- For model facts, record model_class when explicitly supported.
- Use Vision-language-action model for a model explicitly
  identified as belonging to that category.

Dataset requirements:

- For dataset facts, record how the dataset was collected.
- Collection methods may include:
  Human-collected, Programmatically generated, Simulated,
  Pooled from existing datasets, Teleoperation, Scripted policy,
  Simulated teleoperation, and Cross-embodiment pooling.
- Prefer the most specific supported collection method.
- Record explicitly supported embodiments, tasks and modalities.
- Use empty lists for unknown list-valued properties.
- Never infer the collection method merely from a dataset's name.

Training relationship requirements:

- Record the reported training role, such as Pretraining,
  Fine-tuning, Co-training, Cross-embodiment pretraining,
  LoRA fine-tuning, or Co-fine-tuning with web data.
- Extract separate dataset facts when the paper describes
  how the training datasets were collected.
- Do not assume a training role when it is not stated.

Result conditions:

- Look for task, benchmark, suite and embodiment in the supplied
  text before extracting an experimental result.
- Do not invent missing conditions to complete a result.
- A missing trial count must not be replaced with an estimate.

Experimental result requirements:

- Preserve the numerical value as reported.
- Preserve the metric and its unit when available.
- Record the task, benchmark, suite, embodiment and perturbation
  when explicitly supported by the supplied evidence.
- Record the number of trials only when explicitly reported.
- Use null for unknown optional fields.
- Do not assume missing experimental conditions.
- Do not confuse results from different models or configurations.
- Resolve references such as "ours" only when the model identity
  is established by the supplied pages.

Table extraction requirements:

- Use table_result for numerical results in structured tables.
- Table, row and column indices start from 1.
- Use the explicit table numbers and R/C indices provided.
- Copy cell_text exactly from the numerical cell.
- Copy entity exactly from the corresponding model cell. For an anonymous
  Ours row, supply attributed_model and attribution_evidence only when a
  quoted sentence explicitly identifies that model as the authors' method.
- Copy header exactly from the corresponding column header.
- Identify the model_column and header_row accurately.
- Preserve the reported numerical scale and metric unit.
- Do not guess the meaning of missing or ambiguous cells.
- Use textual result facts for results supported by prose.
- Extract a table result only when its attribution is clear.
- Do not extract the same result twice from the table and prose
  unless they provide distinct supporting evidence.

If the supplied pages contain no relevant supported facts,
return an empty facts list.
"""


# --------------------------------------------------
# Paper and ingestion data structures
# --------------------------------------------------


@dataclass
class Paper:
    """The paper being ingested, as registered in the lake."""

    pdf: Path
    sha256: str
    version: str | None = None

    @property
    def arxiv_id(self) -> str:
        """Return the unversioned arXiv identifier."""

        return self.pdf.stem


@dataclass
class Ingested:
    """Result of a paper ingestion operation."""

    paper: Paper
    facts: list[ExtractedFact]
    rows: list[str]
    checked: Checked = field(default_factory=Checked)
    chunks: list[dict] = field(default_factory=list)
    skipped: list[dict] = field(default_factory=list)
    candidates: list[dict] = field(default_factory=list)
    field_warnings: list[dict] = field(default_factory=list)
    touched_rows: list[str] = field(default_factory=list)
    elapsed_seconds: float = 0.0

    @property
    def usage(self) -> dict[str, int]:
        """Reported model usage, summed across completed chunk runs."""
        keys = ("input_tokens", "output_tokens", "requests", "tool_calls", "cache_read_tokens")
        return {
            key: sum(chunk["usage"].get(key, 0) for chunk in self.chunks)
            for key in keys
        }

    def report(self) -> dict:
        """Machine-readable report for CLI and batch checkpoints."""
        intentionally_unwritten = sum(
            item.get("kind") == "benchmark"
            and item.get("reason") == "Benchmark facts are ontology-only in the current schema"
            for item in self.skipped
        )
        failed_chunks = sum(bool(chunk.get("failure")) for chunk in self.chunks)
        partial_chunks = sum(bool(chunk.get("recovery")) for chunk in self.chunks)
        return {
            "arxiv_id": self.paper.arxiv_id,
            "sha256": self.paper.sha256,
            "version": self.paper.version,
            "facts": len(self.facts),
            "prepared_facts": max(0, len(self.facts) - len(self.skipped)),
            "rejected_facts": max(0, len(self.skipped) - intentionally_unwritten),
            "non_row_facts": intentionally_unwritten,
            "partial_chunks": partial_chunks,
            "failed_chunks": failed_chunks,
            "requires_review": bool(failed_chunks or partial_chunks),
            "rows": list(self.rows),
            "touched_rows": self.touched_rows,
            "skipped": self.skipped,
            "candidates": self.candidates,
            "field_warnings": self.field_warnings,
            "chunks": self.chunks,
            "usage": self.usage,
            "elapsed_seconds": round(self.elapsed_seconds, 3),
            "errors": [str(p) for p in self.checked.errors],
            "warnings": [str(p) for p in self.checked.warnings],
        }


# --------------------------------------------------
# Extraction agent
# --------------------------------------------------


def grouped_scope_errors(chunk: Chunk, facts) -> list[str]:
    """Do not accept facts outside the rows supplied to a grouped-table call."""
    if not isinstance(chunk, GroupedChunk):
        return []
    errors = []
    for fact in facts:
        if not isinstance(fact, TableResultFact):
            if chunk.table_only:
                errors.append("Return only table_result facts from the supplied rows")
            continue
        if fact.table not in chunk.table_rows:
            errors.append(f"Table {fact.table} is not in this extraction group")
        else:
            rows = chunk.table_rows[fact.table]
            if rows is not None and fact.row not in rows:
                errors.append(f"Row {fact.row} is not in this extraction group")
    return errors


def normalize_grouped_indices(chunk: Chunk, output: ChunkFacts) -> ChunkFacts:
    """Normalize indices and explicit suite context only against the supplied grid.

    Never alter a value, header, row, column, or model. A suite is copied only
    from the reconstructed table's explicit context label, and that duplicated
    label is removed from task when the model put it in the wrong field.
    """
    if not isinstance(chunk, GroupedChunk) or not chunk.table_only or len(chunk.table_rows) != 1:
        return output
    number, rows = next(iter(chunk.table_rows.items()))
    if rows is None:
        return output
    facts = []
    for fact in output.facts:
        if (isinstance(fact, TableResultFact) and fact.table != number
                and fact.page in chunk.pages and fact.row in rows):
            candidate = fact.model_copy(update={"table": number})
            try:
                locate_table_result(chunk.document, candidate)
            except TableEvidenceError:
                pass
            else:
                fact = candidate
        facts.append(fact)
    normalized = output.model_copy(update={"facts": facts})

    if len(chunk.pages) != 1:
            return normalized
    import pdfplumber
    from .tables import detect_tables
    from .table_geometry import GeometryTable

    with pdfplumber.open(chunk.document) as pdf:
            page = pdf.pages[chunk.pages[0] - 1]
            tables = detect_tables(page)
    if not 1 <= number <= len(tables) or not isinstance(tables[number - 1], GeometryTable):
            return normalized
    contexts = tables[number - 1].context
    if len(contexts) != 1 or not contexts[0].text.strip():
            return normalized

    suite = contexts[0].text.strip()
    suite_key = " ".join(suite.split()).casefold()
    facts = []
    for fact in normalized.facts:
            if not isinstance(fact, TableResultFact) or fact.table != number or fact.page not in chunk.pages:
                facts.append(fact)
                continue
            updates = {}
            if not fact.suite:
                updates["suite"] = suite
            if fact.task and " ".join(fact.task.split()).casefold() == suite_key:
                updates["task"] = None
            facts.append(fact.model_copy(update=updates) if updates else fact)
    return normalized.model_copy(update={"facts": facts})


def recover_complete_group(chunk: Chunk, prompt: str, cache: ChunkCache, path: Path):
    """Replay a saved response only when every supplied numerical cell is valid.

    This is not partial recovery. The original failed diagnostic remains on disk.
    No new facts are synthesized and no model request is made.
    """
    from .recovery import response_payloads, observed_usage
    from .tables import detect_tables, parse_numeric_cell
    from .table_geometry import GeometryTable
    import pdfplumber

    if not isinstance(chunk, GroupedChunk) or not chunk.table_only or len(chunk.table_rows) != 1:
        return None
    number, rows = next(iter(chunk.table_rows.items()))
    if not rows or len(chunk.pages) != 1:
        return None
    failure = path.with_suffix(".failed.json")
    if not failure.is_file():
        return None
    report = json.loads(failure.read_text(encoding="utf-8"))
    if report.get("error_type") != "UnexpectedModelBehavior" or report.get("pages") != list(chunk.pages):
        return None
    messages = report.get("messages")
    if not isinstance(messages, list) or not messages:
        return None
    prompts = [part.get("content") for part in messages[0].get("parts", [])
               if part.get("part_kind") == "user-prompt"]
    if prompts != [prompt]:
        return None

    with pdfplumber.open(chunk.document) as pdf:
        page = pdf.pages[chunk.pages[0] - 1]
        tables = detect_tables(page)
        if not 1 <= number <= len(tables) or not isinstance(tables[number - 1], GeometryTable):
            return None
        table = tables[number - 1].extract()
        expected = set()
        for row in rows:
            for col, value in enumerate(table[row - 1], 1):
                if col == 1:
                    continue
                try:
                    parse_numeric_cell(value)
                except TableEvidenceError:
                    continue
                expected.add((chunk.pages[0], number, row, col))

    if not expected:
        return None
    for _, raw in reversed(list(response_payloads(messages))):
        try:
            original = ChunkFacts.model_validate({"facts": raw})
            output = normalize_grouped_indices(chunk, original)
            # Normalize only coordinates and conditions explicitly supplied by the table.
            if output == original or grouped_scope_errors(chunk, output.facts):
                continue
            seen = {(f.page, f.table, f.row, f.column) for f in output.facts}
            if seen != expected or len(output.facts) != len(expected):
                continue
            if problems_with(chunk, list(evidence(output))):
                continue
            for fact in output.facts:
                trial_quote(fact)
                attributed_model(fact)
                locate_table_result(chunk.document, fact)
        except (ValueError, TableEvidenceError):
            continue
        usage = observed_usage(messages)
        cache.save(path, output.model_dump(mode="json"), usage)
        print(f"Recovered complete table group ({len(output.facts)} facts) from {failure.name}; no new model request", flush=True)
        return ChunkRun(output, {key: 0 for key in USAGE_KEYS}, True, usage)
    return None


def make_agent(
    model,
    root: Path | None = None,
    settings: dict | None = None,
    lake_context: Context | None = None,
) -> Agent[Chunk, ChunkFacts]:
    """Create an extraction agent with quote and table validation."""

    agent = extraction_agent(
        model,
        ChunkFacts,
        INSTRUCTIONS,
        root=root,
        settings=settings,
    )

    if lake_context is not None:
        vocabulary = Retrieval(lake_context)

        @agent.tool_plain(sequential=True)
        def lookup_name(name: str, kind: Literal["models", "datasets", "terms"]) -> list[dict]:
            """Look up canonical names and aliases for a label in the paper. These labels are not evidence."""
            if not name.strip():
                return []
            if kind == "terms":
                return vocabulary.terms.search(name)[:5]
            return vocabulary.search_entities(name, kind, limit=5)["rows"]

    @agent.output_validator
    def validate_table_results(
        ctx: RunContext[Chunk],
        output: ChunkFacts,
    ) -> ChunkFacts:
        """Verify numerical results against their actual table cells."""

        output = normalize_grouped_indices(ctx.deps, output)
        problems = grouped_scope_errors(ctx.deps, output.facts)

        for fact in output.facts:

            if isinstance(fact, (TableResultFact, ResultFact)):
                try:
                    trial_quote(fact)
                    attributed_model(fact)
                except ValueError as error:
                    problems.append(str(error))
            if not isinstance(fact, TableResultFact):
                continue

            # Evidence must belong to the current PDF chunk.
            if fact.page not in ctx.deps.pages:
                problems.append(
                    f"Page {fact.page} is outside the supplied chunk"
                )
                continue

            # Verify the numerical value, model label and column header.
            try:
                locate_table_result(
                    ctx.deps.document,
                    fact,
                )

            except TableEvidenceError as error:
                problems.append(str(error))

        # Ask the model to correct or remove unsupported facts.
        if problems:
            raise ModelRetry(
                "Correct or remove these unsupported table results "
                "and return the complete output again:\n"
                + "\n".join(dict.fromkeys(problems))
            )

        return output

    return agent


def extract(
    agent: Agent[Chunk, ChunkFacts],
    pdf: Path,
    pages: list[int],
    prompt: str,
) -> ChunkFacts:
    """Extract and validate structured facts from a PDF chunk."""

    return agent.run_sync(
        prompt,
        deps=Chunk(pdf, pages),
    ).output


@dataclass
class ChunkRun:
    output: ChunkFacts
    usage: dict[str, int]
    cached: bool = False
    original_usage: dict[str, int] | None = None
    recovery: dict | None = None
    failure: dict | None = None


def output_validation_retries_exhausted(report: dict) -> bool:
    """Recognize retry exhaustion from structured-output validation, not provider failures."""
    retries = report.get("validation_retries")
    return (
        report.get("error_type") == "UnexpectedModelBehavior"
        and "exceeded maximum output retries" in str(report.get("error", "")).casefold()
        and isinstance(retries, list)
        and bool(retries)
    )


def tool_retries_exhausted(report: dict) -> bool:
    """Recognize exhausted agent-tool retries without swallowing provider failures."""
    return (
        report.get("error_type") == "UnexpectedModelBehavior"
        and re.search(
            r"\btool\s+['\"][^'\"]+['\"]\s+exceeded max retries count of \d+",
            str(report.get("error", "")),
            re.IGNORECASE,
        ) is not None
    )


def chunk_local_extraction_failure(report: dict) -> bool:
    return (
        report.get("error_type") == "PromptTooLong"
        or output_validation_retries_exhausted(report)
        or tool_retries_exhausted(report)
    )


def failed_chunk_record(report: dict, diagnostic: Path | None) -> dict:
    return {
        "error_type": report.get("error_type", "UnknownError"),
        "reason": report.get("error", "Chunk extraction failed"),
        "validation_retries": report.get("validation_retries", []),
        "diagnostic": str(diagnostic) if diagnostic is not None else None,
        "recovered_facts": 0,
    }


def make_chunk_cache(root: Path, agent, model_name: str, context: int) -> ChunkCache:
    """Bind cached facts to the model, configuration, schema and prompt contract."""
    root = Path(root).resolve()
    config_path = root.parent / "kdb.toml"
    identity = {
        "cache_version": 1,
        "model": model_name,
        "endpoint": str(getattr(getattr(agent, "model", None), "base_url", "") or ""),
        "context": context,
        "model_settings": getattr(agent, "model_settings", None),
        "config_sha256": sha256(config_path.read_bytes()).hexdigest() if config_path.is_file() else None,
        "instructions": INSTRUCTIONS,
        "schema": ChunkFacts.model_json_schema(),
        "kdb_tools_version": version("kdb-tools"),
        "pydantic_ai_version": version("pydantic-ai-slim"),
        "table_validator_sha256": sha256(Path(__file__).with_name("tables.py").read_bytes()).hexdigest(),
        "table_geometry_sha256": sha256(Path(__file__).with_name("table_geometry.py").read_bytes()).hexdigest(),
    }
    return ChunkCache(root.parent / "lake" / "chunk-cache", identity)


def load_validated_chunk(chunk: Chunk, prompt: str, *, pdf_sha256: str,
                         cache: ChunkCache, allow_partial: bool = False) -> ChunkRun | None:
    """Read and revalidate a matching cache entry; never run a model or write files."""
    path = cache.path(pdf_sha256, list(chunk.pages), prompt)
    entry = cache.load(path)

    # Trusted prior validator versions. Keep all other identity fields exact,
    # and run the normal current grounding checks before accepting any cache.
    legacy_hashes = (
        "3fb22c04fb46f0cf6b08d325ac1eea8065ed5d0837c9ab52f3e3b65bad033055",
        "b100b30a7906b18dcad58e341f2753d5b2fbf2408df0f9a7510258943ece85dd",
        *os.environ.get("CORTEX_LEGACY_TABLES_SHA256", "").split(","),
    )
    if entry is None and "table_validator_sha256" in cache.identity:
        for legacy_hash in dict.fromkeys(legacy_hashes):
            if not re.fullmatch(r"[0-9a-f]{64}", legacy_hash):
                continue
            legacy_identity = dict(cache.identity)
            legacy_identity.pop("table_geometry_sha256", None)
            legacy_identity["table_validator_sha256"] = legacy_hash
            legacy_cache = ChunkCache(cache.directory, legacy_identity)
            legacy_path = legacy_cache.path(pdf_sha256, list(chunk.pages), prompt)
            if legacy_path != path:
                entry = legacy_cache.load(legacy_path)
                if entry is not None:
                    break

    if entry is None:
        return None
    if entry.get("recovery") and not allow_partial:
        raise ValueError("Partial recovery cache requires explicit opt-in")
    output = ChunkFacts.model_validate(entry["output"])
    scope_errors = grouped_scope_errors(chunk, output.facts)
    if scope_errors:
        raise ValueError("; ".join(scope_errors))
    # A cached fact still needs to pass the original grounding checks.
    problems = problems_with(chunk, list(evidence(output)))
    if problems:
        raise ValueError("; ".join(problems))
    for fact in output.facts:
        if isinstance(fact, (ResultFact, TableResultFact)):
            trial_quote(fact)
            attributed_model(fact)
        if isinstance(fact, TableResultFact):
            if fact.page not in chunk.pages:
                raise ValueError("Cached table fact is outside the chunk")
            locate_table_result(chunk.document, fact)
    return ChunkRun(output, {key: 0 for key in USAGE_KEYS}, True,
                    entry["usage"], entry.get("recovery"))


def run_extraction_chunk(agent, chunk: Chunk, prompt: str, *,
                         pdf_sha256: str, cache: ChunkCache | None = None,
                         context: int = 32768) -> ChunkRun:
    """Reuse validated output or run the agent, persisting only successful chunks."""
    from .recovery import observed_usage, recover_saved_failure

    allow_recovery = (os.environ.get("CORTEX_RECOVER_PARTIAL") == "1"
                      and not isinstance(chunk, GroupedChunk))
    path = cache.path(pdf_sha256, list(chunk.pages), prompt) if cache is not None else None
    if cache is not None and path is not None:
        try:
            cached = load_validated_chunk(
                chunk, prompt, pdf_sha256=pdf_sha256, cache=cache, allow_partial=True,
            )
            if cached is not None:
                return cached
        except (ValueError, OSError, TableEvidenceError) as error:
            print(f"Ignoring invalid chunk cache {path}: {error}", flush=True)

    if cache is not None and path is not None and isinstance(chunk, GroupedChunk):
        recovered_group = recover_complete_group(chunk, prompt, cache, path)
        if recovered_group is not None:
            return recovered_group

    if cache is not None and path is not None:
        failure_path = path.with_suffix(".failed.json")
        if failure_path.is_file():
            saved_failure = json.loads(failure_path.read_text(encoding="utf-8"))
            if chunk_local_extraction_failure(saved_failure):
                recovered = recover_saved_failure(chunk, cache, path, report=saved_failure)
                if recovered is not None:
                    output, historical_usage, metadata = recovered
                    print(f"Recovered {len(output.facts)} facts from saved failure; review required", flush=True)
                    return ChunkRun(
                        output, {key: 0 for key in USAGE_KEYS}, True, historical_usage, metadata,
                    )
                print(f"No independently valid facts recovered from {failure_path}; continuing with review required",
                      flush=True)
                return ChunkRun(
                    ChunkFacts(facts=[]), {key: 0 for key in USAGE_KEYS}, True,
                    observed_usage(saved_failure.get("messages", [])),
                    failure=failed_chunk_record(saved_failure, failure_path),
                )

    if cache is None:
        result = agent.run_sync(prompt, deps=chunk, capabilities=[RequestBudget(context)])
    else:
        with capture_run_messages() as messages:
            try:
                result = agent.run_sync(prompt, deps=chunk, capabilities=[RequestBudget(context)])
            except (Exception, KeyboardInterrupt) as error:
                # No external telemetry: the diagnostic remains in the ignored lake directory.
                retries = [part.content for message in messages for part in message.parts
                           if isinstance(part, RetryPromptPart)]
                payload = {"pages": list(chunk.pages), "error_type": type(error).__name__,
                           "error": str(error), "validation_retries": retries}
                try:
                    payload["messages"] = json.loads(ModelMessagesTypeAdapter.dump_json(messages))
                    destination = cache.failure(path, payload) if cache is not None else None
                    if destination is not None:
                        print(f"Chunk failure diagnostic: {destination}", flush=True)
                except Exception as log_error:
                    print(f"Could not save chunk failure diagnostic: {log_error}", flush=True)
                    if cache is not None:
                        raise error from log_error
                else:
                    if (cache is not None and path is not None and isinstance(chunk, GroupedChunk)
                            and type(error).__name__ == "UnexpectedModelBehavior"):
                        recovered_group = recover_complete_group(chunk, prompt, cache, path)
                        if recovered_group is not None:
                            # The failed requests were made in this invocation.
                            return ChunkRun(recovered_group.output, recovered_group.original_usage or {})
                    chunk_local_failure = chunk_local_extraction_failure(payload)
                    if chunk_local_failure or (allow_recovery and type(error).__name__ == "UnexpectedModelBehavior"):
                        recovered = recover_saved_failure(chunk, cache, path, report=payload)
                        if recovered is not None:
                            output, observed_usage, metadata = recovered
                            print(f"Recovered {len(output.facts)} facts after failed retries; review required", flush=True)
                            return ChunkRun(output, observed_usage, recovery=metadata)
                    if chunk_local_failure:
                        print("No independently valid facts recovered; recording chunk failure and continuing",
                              flush=True)
                        return ChunkRun(
                            ChunkFacts(facts=[]), observed_usage(payload),
                            failure=failed_chunk_record(payload, destination),
                        )
                raise

    usage = {key: int(getattr(result.usage, key, 0) or 0) for key in USAGE_KEYS}
    if cache is not None and path is not None:
        cache.save(path, result.output.model_dump(mode="json"), usage)
    return ChunkRun(result.output, usage)


# --------------------------------------------------
# Context management
# --------------------------------------------------


def get_prompt_budget(context: int) -> int:
    """Calculate the estimated token budget available for PDF text."""

    output_schema = json.dumps(
        ChunkFacts.model_json_schema()
    )

    return calculate_prompt_budget(
        context=context,
        instructions=INSTRUCTIONS,
        output_schema=output_schema,
    )


# --------------------------------------------------
# Media registration
# --------------------------------------------------


def register(
    ctx: Context,
    pdf: Path,
    origin: str | None = None,
) -> Paper:
    """Register the original PDF in the lake's media table."""

    pdf = Path(pdf).absolute()

    digest = sha256_of(pdf.read_bytes())
    entry = PAPERS.get(pdf.stem)
    if entry and entry["sha256"] == digest and origin is None:
        origin = paper_origin(pdf.stem)

    RegisterMedia().submit(
        ctx,
        {
            "path": str(pdf),
            "origin": origin or f"https://arxiv.org/abs/{pdf.stem}",
        },
    )

    version = None

    if origin:
        match = re.search(
            rf"{re.escape(pdf.stem)}(v\d+)(?:\.pdf)?(?:$|[?#])",
            origin,
        )

        if match:
            version = match.group(1)

    return Paper(
        pdf=pdf,
        sha256=digest,
        version=version,
    )


# --------------------------------------------------
# Ingestion pipeline
# --------------------------------------------------


def ingest(
    ctx: Context,
    pdf: Path,
    agent: Agent[Chunk, ChunkFacts],
    context: int,
    pages_per_chunk: int = 1,
    origin: str | None = None,
    review_concerns: dict[int, list[str]] | None = None,
) -> Ingested:
    """Extract knowledge from a paper and write it to the lake."""

    started = perf_counter()
    pdf = Path(pdf).absolute()

    # Calculate the available context budget for PDF text.
    prompt_budget = get_prompt_budget(context)

    # Prepare all chunks before registration or inference. Isolate page-local
    # prompt-budget failures so other chunks can still be processed.
    chunks = list(
        iter_pdf_chunks(
            pdf=pdf,
            token_budget=prompt_budget,
            pages_per_chunk=pages_per_chunk,
            continue_on_prompt_too_long=True,
        )
    )

    if review_concerns is not None:
        reviewed = []
        for chunk, prompt in chunks:
            selected = [page for page in chunk.pages if page in review_concerns]
            if selected:
                reasons = {page: review_concerns[page][:8] for page in selected}
                note = ("Coverage review. Re-examine training links and result conditions on these pages. "
                        "Earlier review notes are leads only. Use the PDF as evidence and omit unsupported "
                        "claims. Review notes: " + json.dumps(reasons, ensure_ascii=False)[:1600])
                reviewed.append((chunk, note + "\n" + prompt))
        chunks = reviewed
        if not chunks:
            raise ValueError("None of the selected pages are in the PDF")
    # Register the original PDF after successful preflight.
    paper = register(ctx, pdf, origin)

    facts: list[ExtractedFact] = []
    diagnostics = []
    # Opt in explicitly for real ingestion. Scripted tests and normal callers retain
    # their previous behavior unless the cache is requested.
    cache = (make_chunk_cache(ctx.root, agent, str(ctx.model), context)
             if os.environ.get("CORTEX_CHUNK_CACHE") == "1" else None)

    for index, (chunk, prompt) in enumerate(chunks, start=1):
        if isinstance(chunk, ChunkingFailure):
            failure = {
                "error_type": "PromptTooLong",
                "reason": chunk.error,
                "validation_retries": [],
                "diagnostic": None,
                "recovered_facts": 0,
            }
            diagnostics.append({
                "pages": list(chunk.pages), "estimated_pdf_tokens": 0,
                "possible_truncation": False, "facts": 0,
                "usage": dict.fromkeys(USAGE_KEYS, 0), "cached": False,
                "original_usage": None, "recovery": None, "failure": failure,
                "elapsed_seconds": 0,
            })
            print(f"FAILED chunk {index}/{len(chunks)} | Pages: {chunk.pages} | "
                  f"PromptTooLong: {chunk.error}; continuing", flush=True)
            continue

        print(
            f"Processing chunk {index}/{len(chunks)} | "
            f"Pages: {chunk.pages} | "
            f"Estimated PDF tokens: {guard.estimate(prompt):,}",
            flush=True,
        )

        chunk_started = perf_counter()
        try:
            guard.check(prompt, context)
        except guard.PromptTooLong as error:
            failure = {
                "error_type": "PromptTooLong",
                "reason": str(error),
                "validation_retries": [],
                "diagnostic": None,
                "recovered_facts": 0,
            }
            diagnostics.append({
                "pages": list(chunk.pages), "estimated_pdf_tokens": guard.estimate(prompt),
                "possible_truncation": False, "facts": 0,
                "usage": dict.fromkeys(USAGE_KEYS, 0), "cached": False,
                "original_usage": None, "recovery": None, "failure": failure,
                "elapsed_seconds": round(perf_counter() - chunk_started, 3),
            })
            print(f"FAILED chunk {index}/{len(chunks)} | Pages: {chunk.pages} | "
                  f"PromptTooLong: {error}; continuing", flush=True)
            continue

        try:
            result = run_extraction_chunk(
                agent, chunk, prompt, pdf_sha256=paper.sha256, cache=cache, context=context,
            )
        except guard.PromptTooLong as error:
            result = ChunkRun(
                ChunkFacts(facts=[]),
                dict.fromkeys(USAGE_KEYS, 0),
                failure={
                    "error_type": "PromptTooLong",
                    "reason": str(error),
                    "validation_retries": [],
                    "diagnostic": None,
                    "recovered_facts": 0,
                },
            )
        usage = result.usage
        facts.extend(result.output.facts)

        observed = (result.original_usage if result.cached else usage) or {}
        estimated = guard.estimate(prompt)
        short_prompt = (observed.get("requests") == 1 and 0 < observed.get("input_tokens", 0) < estimated * 0.6)
        if short_prompt:
            print("Reported input usage is substantially below the PDF text estimate. Check server truncation.", flush=True)

        diagnostics.append({
            "pages": list(chunk.pages),
            "estimated_pdf_tokens": estimated,
            "possible_truncation": short_prompt,
            "facts": len(result.output.facts),
            "usage": usage,
            "cached": result.cached,
            "original_usage": result.original_usage,
            "recovery": result.recovery,
            "failure": result.failure,
            "elapsed_seconds": round(perf_counter() - chunk_started, 3),
        })

        status = "Failed; review required" if result.failure else ("Reused" if result.cached else "Completed")
        if result.recovery:
            status += " (partial recovery; review required)"
        print(
            f"{status} chunk {index}/{len(chunks)} | "
            f"Facts: {len(result.output.facts)} | "
            f"Input tokens: {usage['input_tokens']:,} | "
            f"Output tokens: {usage['output_tokens']:,} | "
            f"Elapsed: {perf_counter() - chunk_started:.1f}s",
            flush=True,
        )

    # Preserve the starter's write_rows hook and its list return contract.
    rows = write_rows(ctx, paper, facts)
    touched = list(getattr(rows, "touched", rows))

    return Ingested(
        paper=paper,
        facts=facts,
        rows=list(rows),
        checked=check(ctx, touched),
        chunks=diagnostics,
        skipped=list(getattr(rows, "skipped", [])),
        candidates=list(getattr(rows, "candidates", [])),
        field_warnings=list(getattr(rows, "field_warnings", [])),
        touched_rows=touched,
        elapsed_seconds=perf_counter() - started,
    )


# --------------------------------------------------
# Database validation
# --------------------------------------------------


def check(
    ctx: Context,
    rows: list[str],
) -> Checked:
    """Validate the structure and grounding of written rows."""

    if not rows:
        return Checked()

    return KdbTools(
        ctx.root,
        ctx=ctx,
    ).check_pages(rows)


# --------------------------------------------------
# Database row generation
# --------------------------------------------------


def write_rows(
    ctx: Context,
    paper: Paper,
    facts: list[ExtractedFact],
) -> list[str]:
    """Convert extracted facts into grounded database rows."""

    return write_extracted_rows(
        ctx,
        paper,
        facts,
    )
