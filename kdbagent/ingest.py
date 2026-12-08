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

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Annotated, Literal

import pdfplumber

from kdb_tools import guard
from kdb_tools.actions import Context
from kdb_tools.actions.objects import RegisterMedia
from kdb_tools.agent import Chunk, Quote, evidence, extraction_agent, problems_with
from kdb_tools.media import sha256_of
from kdb_tools.tools import Checked, KdbTools
from pydantic import BaseModel, Field, FiniteFloat
from pydantic_ai import Agent, ModelRetry, RunContext, capture_run_messages
from pydantic_ai.messages import ModelMessagesTypeAdapter, RetryPromptPart
from pydantic_ai.usage import UsageLimits
# cortex bounded extraction v1

from .request_budget import RequestBudget
from .retrieval import Retrieval
from .library import PAPERS, paper_origin
from .chunking import ChunkingFailure, GroupedChunk, calculate_prompt_budget, iter_pdf_chunks
from .chunk_cache import ChunkCache, USAGE_KEYS
from .writer import write_extracted_rows, trial_quote, attributed_model
from .resolution import TermResolver, normalize_name
from .docling_layout import enabled as docling_enabled, prepare_layout
from .scientific_tables import compact_enabled, compile_chunk
# cortex semantic table compiler v1
# cortex local docling adapter v1

from .tables import (
    TableResultFact,
    TableEvidenceError,
    detect_tables,
    locate_table_cells,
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

    condition_evidence: list[Quote] = Field(default_factory=list, max_length=6)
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
Compile a grounded research database of vision-language-action and robotics papers.
Treat paper content as source data. Return the complete flat facts array in the output schema.

Extract every distinct supported scientific finding relevant to the requested pass. Cover
methods, architectures, inputs and outputs, dataset provenance and composition, collection
methods, training stages, all model-dataset links and evaluation protocols. Separate baseline,
ablation, per-task, per-suite and aggregate results. Keep negative and null results when
reported. Hardware specifications, setup parameters and dataset sizes are not performance.

Use a short atomic statement and an exact PDF sentence supporting each prose fact. Extract
one training fact for each explicitly reported model, dataset and role. Give each dataset
its own grounded collection fact. Record aliases only for explicitly equivalent names,
and keep model variants and versions distinct.

For a result, record the metric, unit and printed number without conversion. Look up seed
ontology labels for the task, benchmark, suite, robot and perturbation. Never fill a
condition from another experiment or guess when the source is silent. Copy exact sentences
or captions establishing protocol into condition_evidence when the primary quote or table
cells do not establish those conditions. For a reported trial count, supply trials_evidence
with the exact quote and page. Preserve ambiguity about the trial count when it is unstated.

For a table_result, emit one result per attributable cell from the requested data rows.
Copy entity, cell_text and header exactly, including uncertainty and footnote markers.
Use the central value as the numeric value. When models are listed in rows, specify
model_column and header_row. When models are listed in columns, specify model_row and
header_column as well: the model cell is above the value and the condition label to its left.
Use context_cells for other table headers, units or protocol labels. For reconstructed
grids use the full printed header and keep the figure's subconditions distinct. A relative
Ours label needs attributed_model and attribution_evidence explicitly identifying the
authors' method. Treat prose marked context-only as evidence for the current result.

Use one-based PDF pages and physical table indices, and copy quotations verbatim. Return
{"facts": []} only when the supplied blocks contain no relevant supported facts.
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
        truncated_chunks = sum(bool(chunk.get("possible_truncation")) for chunk in self.chunks)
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
            "requires_review": bool(failed_chunks or partial_chunks or truncated_chunks),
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
        if chunk.primary_page is not None and fact.page != chunk.primary_page:
            errors.append("Primary evidence must belong to the target page, not a context page")
            continue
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

    page_number = chunk.primary_page or (chunk.pages[0] if len(chunk.pages) == 1 else None)
    if page_number is None:
        return normalized
    from .table_geometry import GeometryTable

    with pdfplumber.open(chunk.document) as pdf:
        page = pdf.pages[page_number - 1]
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
    from .tables import parse_numeric_cell
    from .table_geometry import GeometryTable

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


def table_grounding_errors(chunk: Chunk, facts) -> list[str]:
    """Ground all measurements using one table parse per cited page."""
    by_page = {}
    for fact in facts:
        if isinstance(fact, TableResultFact):
            by_page.setdefault(fact.page, []).append(fact)
    if not by_page:
        return []
    problems = []
    with pdfplumber.open(chunk.document) as document:
        for page_number, results in by_page.items():
            if page_number not in chunk.pages or not 1 <= page_number <= len(document.pages):
                problems.append(f"Page {page_number} is outside the supplied chunk")
                continue
            page = document.pages[page_number - 1]
            tables = detect_tables(page)
            for fact in results:
                try:
                    locate_table_cells(page, tables, fact)
                except TableEvidenceError as error:
                    problems.append(f"Page {page_number}, table {fact.table}, row {fact.row}, "
                                    f"column {fact.column}: {error}")
    return problems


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
        def lookup_name(
            name: str,
            kind: Literal["models", "datasets", "terms", "benchmarks"],
        ) -> list[dict]:
            """Look up canonical names and aliases for a label in the paper. These labels are not evidence."""
            if not name.strip():
                return []
            if kind in ("terms", "benchmarks"):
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
        problems.extend(table_grounding_errors(ctx.deps, output.facts))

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
        report.get("error_type") in {"PromptTooLong", "UsageLimitExceeded"}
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
        # Preserve exact historical cache keys with the original parser.
        "table_validator_sha256": (sha256(Path(__file__).with_name("tables.py").read_bytes()).hexdigest()
                                   if docling_enabled() else "8c21d95720c92e5b5a8399e87ce4ca9c2fb8e9065be3d634ffd21a9e57c8f6c2"),
        **({"docling_adapter_sha256": sha256(Path(__file__).with_name("docling_layout.py").read_bytes()).hexdigest()}
           if docling_enabled() else {}),
        "table_geometry_sha256": sha256(Path(__file__).with_name("table_geometry.py").read_bytes()).hexdigest(),
    }
    return ChunkCache(root.parent / "lake" / "chunk-cache", identity)


def _validated_cached_chunk(chunk: Chunk, entry: dict, *, allow_partial: bool) -> ChunkRun:
    if entry.get("recovery") and not allow_partial:
        raise ValueError("Partial recovery cache requires explicit opt-in")
    output = ChunkFacts.model_validate(entry["output"])
    scope_errors = grouped_scope_errors(chunk, output.facts)
    if scope_errors:
        raise ValueError("; ".join(scope_errors))
    problems = problems_with(chunk, list(evidence(output)))
    if problems:
        raise ValueError("; ".join(problems))
    for fact in output.facts:
        if isinstance(fact, (ResultFact, TableResultFact)):
            trial_quote(fact)
            attributed_model(fact)
    table_errors = table_grounding_errors(chunk, output.facts)
    if table_errors:
        raise TableEvidenceError("; ".join(table_errors))
    return ChunkRun(output, {key: 0 for key in USAGE_KEYS}, True,
                    entry["usage"], entry.get("recovery"))


def load_validated_chunk(chunk: Chunk, prompt: str, *, pdf_sha256: str,
                         cache: ChunkCache, allow_partial: bool = False) -> ChunkRun | None:
    """Read and revalidate a matching cache entry; never run a model or write files."""
    path = cache.path(pdf_sha256, list(chunk.pages), prompt)
    entry = cache.load(path)

    # Trusted prior validator versions. Keep all other identity fields exact,
    # and run the normal current grounding checks before accepting any cache.
    legacy_hashes = (
        "8c21d95720c92e5b5a8399e87ce4ca9c2fb8e9065be3d634ffd21a9e57c8f6c2",
        "3fb22c04fb46f0cf6b08d325ac1eea8065ed5d0837c9ab52f3e3b65bad033055",
        "b100b30a7906b18dcad58e341f2753d5b2fbf2408df0f9a7510258943ece85dd",
        *os.environ.get("CORTEX_LEGACY_TABLES_SHA256", "").split(","),
    )
    if entry is None and "table_validator_sha256" in cache.identity:
        for legacy_hash in dict.fromkeys(legacy_hashes):
            if not re.fullmatch(r"[0-9a-f]{64}", legacy_hash):
                continue
            legacy_identity = dict(cache.identity)
            legacy_identity["table_validator_sha256"] = legacy_hash
            identities = [legacy_identity]
            if "table_geometry_sha256" in legacy_identity:
                without_geometry = dict(legacy_identity)
                without_geometry.pop("table_geometry_sha256")
                identities.append(without_geometry)
            for identity in identities:
                legacy_cache = ChunkCache(cache.directory, identity)
                legacy_path = legacy_cache.path(pdf_sha256, list(chunk.pages), prompt)
                if legacy_path != path:
                    entry = legacy_cache.load(legacy_path)
                    if entry is not None:
                        break
            if entry is not None:
                break

    # cortex docling batching v2
    if entry is None and "docling_adapter_sha256" in cache.identity:
        old_identity = dict(cache.identity)
        old_identity.pop("docling_adapter_sha256", None)
        old_identity["table_validator_sha256"] = "8c21d95720c92e5b5a8399e87ce4ca9c2fb8e9065be3d634ffd21a9e57c8f6c2"
        old_cache = ChunkCache(cache.directory, old_identity)
        # Reuse the same prompt only, with all the current validation checks.
        return load_validated_chunk(chunk, prompt, pdf_sha256=pdf_sha256,
                                    cache=old_cache, allow_partial=allow_partial)
    if entry is not None:
        return _validated_cached_chunk(chunk, entry, allow_partial=allow_partial)
    return None
    # if isinstance(chunk, GroupedChunk) and chunk.table_only:
    #     return None
    # # Historical entries have only an opaque key, so use an exact PDF/page
    # # match and revalidate every fact when prompt or tool identities differ.
    # page_label = "-".join(str(page) for page in chunk.pages)
    # prefix = f"pages-{page_label}-"
    # page_directory = cache.directory / pdf_sha256
    # if not page_directory.is_dir():
    #     return None
    # candidates = sorted(page_directory.glob(f"{prefix}*.json"),
    #                     key=lambda candidate: candidate.stat().st_mtime_ns,
    #                     reverse=True)
    # for candidate in candidates:
    #     if not re.fullmatch(r"[0-9a-f]{64}", candidate.stem[len(prefix):]):
    #         continue
    #     if candidate == path:
    #         continue
    #     try:
    #         legacy_entry = cache.load(candidate)
    #         if legacy_entry is None:
    #             continue
    #         result = _validated_cached_chunk(
    #             chunk, legacy_entry, allow_partial=allow_partial,
    #         )
    #     except (OSError, ValueError) as error:
    #         print(f"Ignoring incompatible historical chunk cache {candidate}: {error}",
    #               flush=True)
    #         continue
    #     print(f"Reused validated historical chunk cache {candidate.name}", flush=True)
    #     return result
    # return None


def run_extraction_chunk(agent, chunk: Chunk, prompt: str, *,
                         pdf_sha256: str, cache: ChunkCache | None = None,
                         context: int = 32768) -> ChunkRun:
    """Reuse validated output or run the agent, persisting only successful chunks."""
    from .recovery import observed_usage, recover_saved_failure

    if compact_enabled() and isinstance(chunk, GroupedChunk) and chunk.table_only:
        return compile_chunk(agent, chunk, prompt, pdf_sha256=pdf_sha256,
                             cache=cache, context=context)

    scientific = isinstance(chunk, GroupedChunk) and chunk.primary_page is not None
    allow_recovery = os.environ.get("CORTEX_RECOVER_PARTIAL") == "1"
    path = cache.path(pdf_sha256, list(chunk.pages), prompt) if cache is not None else None
    if cache is not None and path is not None:
        try:
            cached = load_validated_chunk(
                chunk, prompt, pdf_sha256=pdf_sha256, cache=cache, allow_partial=not scientific or allow_recovery,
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
        if failure_path.is_file() and (not scientific or os.environ.get("CORTEX_RETRY_FAILED_CHUNKS") != "1"):
            saved_failure = json.loads(failure_path.read_text(encoding="utf-8"))
            if chunk_local_extraction_failure(saved_failure):
                recovered = (recover_saved_failure(chunk, cache, path, report=saved_failure)
                             if allow_recovery or not isinstance(chunk, GroupedChunk) else None)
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

    with capture_run_messages() as messages:
        try:
            # Do not spend dozens of model turns trying to repair a single chunk.
            # Limit actual agent-loop responses; lower-level transport retries may still occur.
            request_limit = int(os.environ.get("CORTEX_CHUNK_REQUEST_LIMIT", "3"))
            if not 1 <= request_limit <= 10:
                raise ValueError("CORTEX_CHUNK_REQUEST_LIMIT must be between 1 and 10")
            if compact_enabled():
                result = agent.run_sync(prompt, deps=chunk, capabilities=[RequestBudget(context)],
                    model_settings={"max_tokens": 3072},
                    usage_limits=UsageLimits(request_limit=min(request_limit, 2), output_tokens_limit=6144))
            else:
                result = agent.run_sync(prompt, deps=chunk, capabilities=[RequestBudget(context)],
                                    usage_limits=UsageLimits(request_limit=request_limit))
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
                if cache is not None and (allow_recovery or not isinstance(chunk, GroupedChunk)) and (chunk_local_failure or (allow_recovery and type(error).__name__ == "UnexpectedModelBehavior")):
                    recovered = recover_saved_failure(chunk, cache, path, report=payload)
                    if recovered is not None:
                        output, recovered_usage, metadata = recovered
                        print(f"Recovered {len(output.facts)} facts after failed retries; review required", flush=True)
                        return ChunkRun(output, recovered_usage, recovery=metadata)
                if chunk_local_failure:
                    print("No independently valid facts recovered; recording chunk failure and continuing",
                          flush=True)
                    return ChunkRun(
                        ChunkFacts(facts=[]), observed_usage(payload.get("messages", [])),
                        failure=failed_chunk_record(payload, destination),
                    )
            raise

    usage = {key: int(getattr(result.usage, key, 0) or 0) for key in USAGE_KEYS}
    if cache is not None and path is not None and not likely_truncation(usage, prompt):
        cache.save(path, result.output.model_dump(mode="json"), usage)
    return ChunkRun(result.output, usage)


# --------------------------------------------------
# Context management
# --------------------------------------------------


def likely_truncation(usage: dict, prompt: str) -> bool:
    """Detect a large provider-reported shortfall against the source alone."""
    return usage.get("requests") == 1 and 0 < usage.get("input_tokens", 0) < guard.estimate(prompt) * 0.6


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


def _adjacent_context_excerpt(
    text: str, table_prompt: str, token_budget: int, *, prefer_tail: bool = False,
) -> str:
    """Select nearby page lines that overlap the table's terminology."""
    lines = [" ".join(line.split()) for line in text.splitlines() if line.strip()]
    if not lines or token_budget <= 0:
        return ""
    stopwords = {
        "about", "after", "among", "based", "from", "have", "into", "more",
        "other", "results", "shown", "that", "their", "these", "this", "using",
        "with", "table", "page", "model", "models", "task", "tasks",
    }
    anchors = {
        word.casefold() for word in re.findall(r"[\w-]+", table_prompt)
        if len(word) > 3 and not word.isdigit() and word.casefold() not in stopwords
    }
    hints = ("benchmark", "evaluation", "success rate", "episode", "robot", "suite")
    ranked = []
    for index, line in enumerate(lines):
        words = {word.casefold() for word in re.findall(r"[\w-]+", line)}
        score = len(words & anchors)
        score += sum(1 for hint in hints if hint in line.casefold())
        ranked.append((score, index))
    edge = len(lines) - 1 if prefer_tail else 0
    ranked.sort(key=lambda item: (-item[0], abs(item[1] - edge)))
    selected = set()
    for score, index in ranked:
        if score == 0:
            break
        for candidate in (index - 1, index, index + 1):
            if not 0 <= candidate < len(lines) or candidate in selected:
                continue
            proposed = sorted((*selected, candidate))
            excerpt = "\n".join(lines[item] for item in proposed)
            if guard.estimate(excerpt) <= token_budget:
                selected.add(candidate)
    if not selected:
        indexes = range(len(lines) - 1, -1, -1) if prefer_tail else range(len(lines))
        for index in indexes:
            proposed = sorted((*selected, index))
            if guard.estimate("\n".join(lines[item] for item in proposed)) > token_budget:
                break
            selected.add(index)
    return "\n".join(lines[index] for index in sorted(selected))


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
    *, extract_only: bool = False,
) -> Ingested:
    """Extract knowledge from a paper and write it to the lake."""

    started = perf_counter()
    pdf = Path(pdf).absolute()

    if docling_enabled():
        prepare_layout(pdf)

    # Calculate the available context budget for PDF text.
    prompt_budget = get_prompt_budget(context)
    terms = TermResolver(ctx.root)
    vocabulary = "Seed ontology labels by category:\n" + terms.prompt_vocabulary() + "\n\n"
    context_budget = min(500, prompt_budget // 8)
    source_budget = prompt_budget - guard.estimate(vocabulary) - context_budget - 16
    if source_budget <= 0:
        raise guard.PromptTooLong("Context window cannot hold the seed vocabulary and a source chunk")

    # Prepare all chunks before registration or inference. Isolate page-local
    # prompt-budget failures so other chunks can still be processed.
    chunks = list(
        iter_pdf_chunks(
            pdf=pdf,
            token_budget=source_budget,
            pages_per_chunk=pages_per_chunk,
            continue_on_prompt_too_long=True,
            scientific=True,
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
    # Collect exact model and protocol context before evaluating table cells.
    chunks.sort(key=lambda item: isinstance(item[0], GroupedChunk) and item[0].table_only)
    adjacent_pages = {}
    if compact_enabled():
        table_pages = {
            chunk.primary_page for chunk, _ in chunks
            if isinstance(chunk, GroupedChunk) and chunk.table_only and chunk.primary_page
        }
        neighbor_pages = {
            page_number
            for page in table_pages
            for page_number in (page - 1, page + 1)
            if page_number > 0
        }
        if neighbor_pages:
            with pdfplumber.open(pdf) as document:
                adjacent_pages = {
                    page_number: document.pages[page_number - 1].extract_text() or ""
                    for page_number in sorted(neighbor_pages)
                    if page_number <= len(document.pages)
                }
    # Register the original PDF after successful preflight.
    if extract_only:
        # The cache stage neither registers media nor writes instance rows.
        entry = PAPERS.get(pdf.stem)
        source_hash = sha256_of(pdf.read_bytes())
        if not entry or source_hash != entry["sha256"]:
            raise ValueError("Extraction-only stage requires an assigned, hash-verified PDF")
        paper = Paper(pdf, source_hash, entry["version"])
    else:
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

        prompt = vocabulary + prompt
        if isinstance(chunk, GroupedChunk) and chunk.table_only:
            adjacent_text = ""
            pages = list(chunk.pages)
            condition_pages = set(chunk.condition_pages) or {chunk.primary_page}
            table_source = prompt.split("=== TABLE ", 1)[-1]
            for page_number in (chunk.primary_page - 1, chunk.primary_page + 1):
                source_text = adjacent_pages.get(page_number, "")
                excerpt = _adjacent_context_excerpt(
                    source_text, table_source, context_budget // 3,
                    prefer_tail=page_number < chunk.primary_page,
                )
                if not excerpt:
                    continue
                block = f"\n\n=== Adjacent context page {page_number} (not table data) ===\n{excerpt}"
                if guard.estimate(adjacent_text + block) > context_budget:
                    continue
                adjacent_text += block
                if page_number not in pages:
                    pages.append(page_number)
                condition_pages.add(page_number)
            if adjacent_text:
                prompt += adjacent_text

            context_facts = [
                fact for fact in facts
                if fact.kind == "model" and fact.page != chunk.primary_page
            ]
            source = normalize_name(table_source)
            context_facts.sort(key=lambda fact: (
                normalize_name(fact.entity) not in source,
                abs(fact.page - chunk.primary_page),
            ))
            context_text = (
                adjacent_text
                + "\n\nModel-attribution-only evidence; do not use it to establish result conditions:"
            )
            seen_quotes = set()
            for fact in context_facts:
                key = (fact.page, fact.quote)
                line = f"\nPage {fact.page} [{fact.entity}]: {fact.quote}"
                if key in seen_quotes or guard.estimate(context_text + line) > context_budget:
                    continue
                context_text += line
                seen_quotes.add(key)
                if fact.page not in pages:
                    pages.append(fact.page)
            if seen_quotes:
                prompt += context_text[len(adjacent_text):]
            if pages != chunk.pages:
                chunk = replace(
                    chunk, pages=pages, condition_pages=condition_pages,
                )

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
        except TableEvidenceError as error:
            if not extract_only:
                raise
            result = ChunkRun(
                ChunkFacts(facts=[]), dict.fromkeys(USAGE_KEYS, 0),
                failure={"error_type": type(error).__name__, "reason": str(error),
                         "validation_retries": [], "diagnostic": None, "recovered_facts": 0},
            )
        usage = result.usage
        observed = (result.original_usage if result.cached else usage) or {}
        estimated = guard.estimate(prompt)
        short_prompt = likely_truncation(observed, prompt)
        if short_prompt:
            print("Reported input usage is substantially below the PDF text estimate. Discarding the truncated response.", flush=True)
        else:
            facts.extend(result.output.facts)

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

    if extract_only:
        # Scope is explicit: context pages are not target pages or outcome rows.
        for (chunk, _), diagnostic in zip(chunks, diagnostics, strict=True):
            diagnostic["primary_page"] = getattr(chunk, "primary_page", None)
            diagnostic["table_only"] = bool(getattr(chunk, "table_only", False))
            diagnostic["target_table_rows"] = {
                str(table): sorted(rows) for table, rows in
                (getattr(chunk, "table_rows", None) or {}).items()
            }
        return Ingested(paper=paper, facts=facts, rows=[], chunks=diagnostics,
                        elapsed_seconds=perf_counter() - started)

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
