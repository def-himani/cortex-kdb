"""Context-aware PDF chunking for paper extraction."""

from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from itertools import groupby
import textwrap
from typing import Literal, overload

import pdfplumber
from pdfplumber.utils import cluster_objects

from kdb_tools import guard
from kdb_tools.agent import Chunk

from .tables import data_rows, detect_tables, detect_legacy_tables, render_tables
from .docling_layout import enabled as docling_enabled, selected_tables
from .scientific_tables import compact_enabled
# cortex semantic table compiler v1
# cortex local docling adapter v1
from .table_geometry import GeometryTable


REQUEST_OVERHEAD_TOKENS = 3072


def calculate_prompt_budget(
    context: int,
    instructions: str,
    output_schema: str,
) -> int:
    """Calculate the estimated token budget available for PDF text."""

    input_budget = int(context * guard.SHARE)

    instruction_tokens = guard.estimate(instructions)
    schema_tokens = guard.estimate(output_schema)

    available = (
        input_budget
        - instruction_tokens
        - schema_tokens
        - REQUEST_OVERHEAD_TOKENS
    )

    if available <= 0:
        raise guard.PromptTooLong(
            f"Context window of {context} tokens is too small "
            "for extraction instructions, schemas and tool overhead."
        )

    return available


def format_page(page_number: int, text: str) -> str:
    """Format a PDF page with its original one-based page number."""

    return f"=== page {page_number} ===\n{text}"


def extract_page_text(page) -> str:
    """Extract text using geometric column detection."""

    words = page.extract_words(
        x_tolerance=1.5,
        y_tolerance=3,
    )

    if not words:
        return page.extract_text() or ""

    x0, top, x1, bottom = page.bbox

    midpoint = (x0 + x1) / 2

    lines = cluster_objects(
        words,
        "bottom",
        tolerance=2.5,
    )

    two_sided = 0
    separated = []

    for line in lines:

        left = [
            word for word in line
            if (word["x0"] + word["x1"]) / 2 < midpoint
        ]

        right = [
            word for word in line
            if (word["x0"] + word["x1"]) / 2 >= midpoint
        ]

        if not left or not right:
            continue

        two_sided += 1

        gap = (
            min(word["x0"] for word in right)
            - max(word["x1"] for word in left)
        )

        if gap >= 4:
            separated.append(line)

    # Detect a persistent central gutter.
    is_two_column = (
        len(separated) >= 6
        and two_sided > 0
        and len(separated) / two_sided >= 0.60
    )

    # Preserve ordinary extraction for single-column pages.
    if not is_two_column:
        return page.extract_text(x_tolerance=1.5) or ""

    # Identify the main two-column region.
    body_top = max(top, min(
        word["top"]
        for line in separated
        for word in line
    ))

    body_bottom = min(bottom, max(
        word["bottom"]
        for line in separated
        for word in line
    ))
    if body_bottom <= body_top:
        return page.extract_text(x_tolerance=1.5) or ""

    def read_region(bounds):
        region = page.crop(bounds)

        return region.extract_text(
            x_tolerance=1.5
        ) or ""

    sections = []

    # Preserve full-width text above the column region.
    if body_top > top:
        sections.append(
            read_region(
                (x0, top, x1, body_top)
            )
        )

    # Read the complete left column first.
    sections.append(
        read_region(
            (x0, body_top, midpoint, body_bottom)
        )
    )

    # Then read the complete right column.
    sections.append(
        read_region(
            (midpoint, body_top, x1, body_bottom)
        )
    )

    # Preserve full-width text below the column region.
    if body_bottom < bottom:
        sections.append(
            read_region(
                (x0, body_bottom, x1, bottom)
            )
        )

    return "\n\n".join(
        section
        for section in sections
        if section.strip()
    )


def _bounded_parts(page_number: int, text: str, tables: str, budget: int):
    """Keep page numbers and original table row labels when a whole page exceeds the budget."""
    page_header = format_page(page_number, "").rstrip()
    # The estimator uses a constant character/token ratio. Count the repeated headers too.
    max_chars = int(budget * guard.CHARS_PER_TOKEN)
    if max_chars <= len(page_header) + 1:
        raise guard.PromptTooLong(f"page {page_number}: the budget is too small for a page header")

    def pack(header, lines):
        width = max_chars - len(header) - 1
        if width < 1:
            raise guard.PromptTooLong(f"page {page_number}: the table header exceeds the budget")
        part = header
        for line in lines:
            fragments = [line]
            if len(line) > width:
                fragments = textwrap.wrap(line, width, replace_whitespace=False, break_on_hyphens=False)
            for fragment in fragments:
                if len(part) + 1 + len(fragment) > max_chars:
                    yield part
                    part = header
                part += "\n" + fragment
        if part != header:
            yield part

    yield from pack(page_header, text.splitlines())
    table_header = None
    for is_heading, group in groupby(tables.splitlines(), key=lambda line: line.startswith("=== TABLE ")):
        if is_heading:
            table_header = list(group)[-1]
            continue
        rows = list(group)
        first, *remaining = rows
        # Repeat the original column header when a table spans more than one prompt.
        header = f"{page_header}\n{table_header}\n{first}"
        if len(header) >= max_chars:
            yield from pack(f"{page_header}\n{table_header}", rows)
        elif remaining:
            yield from pack(header, remaining)
        else:
            yield header


@dataclass
class GroupedChunk(Chunk):
    """A chunk with explicitly scoped reconstructed table rows."""

    table_rows: dict[int, set[int] | None] = field(default_factory=dict)
    table_only: bool = False
    primary_page: int | None = None
    condition_pages: set[int] = field(default_factory=set)


@dataclass
class ChunkingFailure:
    """A page that could not be represented within the configured prompt budget."""

    pages: list[int]
    error: str


def grouped_parts(pdf, page, page_number, tables, budget):
    """Extract prose once and at most two reconstructed data rows per call."""
    geometry = {i: table for i, table in enumerate(tables, 1)
                if isinstance(table, GeometryTable)}
    ordinary = {i: None for i in range(1, len(tables) + 1) if i not in geometry}

    def keep(obj):
        if obj.get("object_type") != "char":
            return True
        x = (obj["x0"] + obj["x1"]) / 2
        y = (obj["top"] + obj["bottom"]) / 2
        return not any(t.bbox[0] <= x <= t.bbox[2] and t.bbox[1] <= y <= t.bbox[3]
                       for t in geometry.values())

    prose = page.filter(keep).extract_text(x_tolerance=1.5) or ""
    ordinary_text = render_tables(page, tables=tables, selections=ordinary)
    note = "Extract only prose facts and the explicitly supplied ordinary tables. Reconstructed table rows are handled separately."
    if ordinary_text:
        prose_prompt = format_page(page_number, note + "\n" + prose + "\n\n" + ordinary_text)
    else:
        prose_prompt = format_page(page_number, note + "\n" + prose)
    if guard.estimate(prose_prompt) > budget:
        raise guard.PromptTooLong(f"page {page_number}: grouped-table prose exceeds budget")
    yield GroupedChunk(pdf, [page_number], table_rows=ordinary), prose_prompt

    for number, table in geometry.items():
        for first in range(2, len(table.grid) + 1, 2):
            rows = set(range(first, min(first + 2, len(table.grid) + 1)))
            selected = {number: rows}
            grid = render_tables(page, tables=tables, selections=selected)
            note = ("Return only table_result facts for the displayed numbered data rows. "
                    "Use the prose as context, not as a separate extraction task. "
                    "Use the table and row indices as printed. "
                    "Copy the full header exactly and include it in the metric. "
                    "Do not invent missing result conditions.")
            prompt = format_page(page_number, note + "\n" + prose + "\n\n" + grid)
            if guard.estimate(prompt) > budget:
                raise guard.PromptTooLong(f"page {page_number}: grouped-table rows exceed budget")
            yield GroupedChunk(pdf, [page_number], table_rows=selected, table_only=True), prompt


def scientific_parts(pdf, page, page_number, tables, prose, budget, *, active=None):
    """Extract prose once and enumerate bounded measurements from all numeric grids."""
    targets = {number: data_rows(table) for number, table in enumerate(tables, 1)
               if active is None or number in active}
    ordinary = {number: None for number, rows in targets.items() if not rows}
    ordinary_text = render_tables(page, tables=tables, selections=ordinary)
    note = ("Extract all grounded prose facts. Numerical result tables have their own pass. "
            "Use captions for context and capture all training links and experimental protocols.")
    for part in _bounded_parts(page_number, note + "\n" + prose, ordinary_text, budget):
        yield GroupedChunk(pdf, [page_number], primary_page=page_number), part

    for number, table in enumerate(tables, 1):
        rows = targets.get(number, [])
        if not rows:
            continue
        grid = table.extract()
        header_rows = {
            n for n, cells in enumerate(grid, 1)
            if n not in rows and any(cell and cell.strip() for cell in cells)
        }
        nearby = page.crop(
            (table.bbox[0], max(page.bbox[1], table.bbox[1] - 100),
             table.bbox[2], min(page.bbox[3], table.bbox[3] + 100)),
            strict=False,
        ).extract_text(x_tolerance=1.5) or ""
        start = 0
        while start < len(rows):
            if active is not None and compact_enabled():
                end = len(rows)
            else:
                # cortex docling batching v2
                # Legacy mode keeps the exact original grouping and cache keys.
                # In Docling mode pack consecutive physical rows up to a measurement
                # budget, then let the existing source-token check shrink the batch.
                end = min(start + 2, len(rows))
                if active is not None:
                    import os
                    from .tables import parse_numeric_cell, TableEvidenceError
                    limit = int(os.environ.get("CORTEX_TABLE_CELL_LIMIT", "32"))
                    if not 12 <= limit <= 64:
                        raise ValueError("CORTEX_TABLE_CELL_LIMIT must be between 12 and 64")
                    end = start
                    total = 0
                    while end < min(start + 24, len(rows)):
                        count = 0
                        for value in grid[rows[end]-1]:
                            if not value:
                                continue
                            try:
                                parse_numeric_cell(value)
                            except TableEvidenceError:
                                continue
                            count += 1
                        if end > start and total + count > limit:
                            break
                        total += count
                        end += 1
            while True:
                target = set(rows[start:end])
                selected = {number: target | header_rows}
                lines = render_tables(page, tables=tables, selections=selected)
                note = (f"Extract only table_result facts from data rows {sorted(target)}. "
                        "Other rows are context. Return all attributable measurements in the target rows. "
                        "Use the printed indices. Preserve the metric and its scale. Cite the text or cells "
                        "establishing any conditions beyond the printed model and header.")
                prompt = format_page(page_number, note + "\n" + lines)
                if guard.estimate(prompt) <= budget:
                    break
                if end == start + 1:
                    raise guard.PromptTooLong(f"page {page_number}, table {number}: one data row and its headers exceed budget")
                end = start + max(1, (end-start)//2) if compact_enabled() else end-1
            for context in (prose, nearby):
                candidate = prompt + "\nPage text for context:\n" + context
                if guard.estimate(candidate) <= budget:
                    prompt = candidate
                    break
            yield GroupedChunk(pdf, [page_number], table_rows={number: target},
                               table_only=True, primary_page=page_number,
                               condition_pages={page_number}), prompt
            start = end


@overload
def iter_pdf_chunks(
    pdf: Path,
    token_budget: int,
    pages_per_chunk: int = 3,
    *,
    continue_on_prompt_too_long: Literal[False] = False,
    scientific: bool = False,
) -> Iterator[tuple[Chunk, str]]: ...


@overload
def iter_pdf_chunks(
    pdf: Path,
    token_budget: int,
    pages_per_chunk: int = 3,
    *,
    continue_on_prompt_too_long: Literal[True],
    scientific: bool = False,
) -> Iterator[tuple[Chunk | ChunkingFailure, str]]: ...


def iter_pdf_chunks(
    pdf: Path,
    token_budget: int,
    pages_per_chunk: int = 3,
    *,
    continue_on_prompt_too_long: bool = False,
    scientific: bool = False,
) -> Iterator[tuple[Chunk | ChunkingFailure, str]]:
    """Group consecutive PDF pages within the estimated token budget."""

    if token_budget <= 0:
        raise ValueError("token_budget must be positive")

    if pages_per_chunk <= 0:
        raise ValueError("pages_per_chunk must be positive")

    pdf = Path(pdf).absolute()

    chunk_pages = []
    chunk_texts = []

    with pdfplumber.open(pdf) as document:

        for page_number, page in enumerate(
            document.pages,
            start=1,
        ):
            # Preserve the reading order of multi-column papers.
            try:
                text = extract_page_text(page)
            except ValueError as error:
                if "not fully within parent page bounding box" not in str(error):
                    raise
                text = page.extract_text(x_tolerance=1.5) or ""

            formatted = format_page(page_number, text)

            try:
                detected = detect_tables(page) if docling_enabled() else detect_legacy_tables(page)
                tables = render_tables(page, tables=detected)
            except ValueError as error:
                if "not fully within parent page bounding box" not in str(error):
                    raise
                detected, tables = [], ""

            if scientific and (detected or docling_enabled()):
                if chunk_pages:
                    yield Chunk(pdf, chunk_pages), "\n".join(chunk_texts)
                    chunk_pages, chunk_texts = [], []
                try:
                    active = selected_tables(detected) if docling_enabled() else None
                    yield from scientific_parts(pdf, page, page_number, detected, text, token_budget, active=active)
                except guard.PromptTooLong as error:
                    if not continue_on_prompt_too_long:
                        raise
                    yield ChunkingFailure([page_number], str(error)), ""
                continue

            if any(isinstance(table, GeometryTable) for table in detected):
                if chunk_pages:
                    yield Chunk(pdf, chunk_pages), "\n".join(chunk_texts)
                    chunk_pages, chunk_texts = [], []
                try:
                    yield from grouped_parts(pdf, page, page_number, detected, token_budget)
                except guard.PromptTooLong as error:
                    if not continue_on_prompt_too_long:
                        raise
                    yield ChunkingFailure([page_number], str(error)), ""
                continue

            if tables:
                formatted += "\n\n" + tables

            page_tokens = guard.estimate(formatted)

            if page_tokens > token_budget:
                if chunk_pages:
                    yield Chunk(pdf, chunk_pages), "\n".join(chunk_texts)
                    chunk_pages, chunk_texts = [], []
                try:
                    for part in _bounded_parts(page_number, text, tables, token_budget):
                        yield Chunk(pdf, [page_number]), part
                except guard.PromptTooLong as error:
                    if not continue_on_prompt_too_long:
                        raise
                    yield ChunkingFailure([page_number], str(error)), ""
                continue

            candidate = "\n".join(
                chunk_texts + [formatted]
            )

            exceeds_budget = (
                guard.estimate(candidate) > token_budget
            )

            exceeds_page_limit = (
                len(chunk_pages) >= pages_per_chunk
            )

            if chunk_pages and (
                exceeds_budget or exceeds_page_limit
            ):
                yield (
                    Chunk(pdf, chunk_pages.copy()),
                    "\n".join(chunk_texts),
                )

                chunk_pages = []
                chunk_texts = []

            chunk_pages.append(page_number)
            chunk_texts.append(formatted)

        if chunk_pages:
            yield (
                Chunk(pdf, chunk_pages.copy()),
                "\n".join(chunk_texts),
            )