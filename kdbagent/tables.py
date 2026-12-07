"""Structured PDF table extraction and cell verification."""

from pathlib import Path
from typing import Literal

import json
import re

import pdfplumber

from kdb_tools.agent import Quote
from kdb_tools.locate import find_quote, inside
from pydantic import BaseModel, Field, FiniteFloat

from .table_geometry import GeometryTable, recover_grouped_tables


class TableEvidenceError(ValueError):
    """A reported table result could not be verified."""


class TableResultFact(BaseModel):
    """An experimental result extracted from a PDF table."""

    kind: Literal["table_result"]

    entity: str = Field(min_length=1)
    attributed_model: str | None = Field(default=None, description="Named model for an anonymous Ours row")
    attribution_evidence: Quote | None = None
    sentence: str = Field(min_length=1)

    page: int = Field(ge=1)
    table: int = Field(ge=1)
    row: int = Field(ge=1)
    column: int = Field(ge=1)

    model_column: int = Field(default=1, ge=1)
    header_row: int = Field(default=1, ge=1)

    header: str = Field(min_length=1)
    cell_text: str = Field(min_length=1)

    value: FiniteFloat
    metric: str = Field(min_length=1)

    task: str | None = None
    benchmark: str | None = None
    suite: str | None = None
    embodiment: str | None = None
    perturbation: str | None = None

    trials_evidence: Quote | None = None
    trials: int | None = Field(default=None, gt=0)


def normalize(text: str) -> str:
    """Normalize whitespace without changing the meaning."""

    return " ".join(text.split())


def detect_tables(page):
    """Detect PDF tables in a consistent order."""

    tables = page.find_tables()

    if not tables:
        tables = page.find_tables(
            table_settings={
                "vertical_strategy": "text",
                "horizontal_strategy": "lines",
            }
        )

    recovered = recover_grouped_tables(page)
    if recovered:
        # Only on recognized pages: replace overlapping malformed regions,
        # retain unrelated detected tables that contain actual numeric cells.
        def overlaps(a, b):
            return (min(a[2], b[2]) > max(a[0], b[0])
                    and min(a[3], b[3]) > max(a[1], b[1]))

        def numeric(table):
            for row in table.extract():
                for value in row:
                    if not value:
                        continue
                    try:
                        parse_numeric_cell(value)
                    except TableEvidenceError:
                        continue
                    return True
            return False

        tables = [table for table in tables if numeric(table)
                  and not any(overlaps(table.bbox, new.bbox) for new in recovered)]
        tables.extend(recovered)

    return sorted(
        tables,
        key=lambda table: (
            table.bbox[1],
            table.bbox[0],
        ),
    )


def render_tables(page, *, tables=None, selections=None) -> str:
    """Render table indices, optionally selecting rows without renumbering."""

    sections = []

    for table_number, table in enumerate(
        detect_tables(page) if tables is None else tables,
        start=1,
    ):
        if selections is not None and table_number not in selections:
            continue
        heading = f"=== TABLE {table_number} ==="
        if isinstance(table, GeometryTable):
            heading += (" Reconstructed grid: copy the complete slash-separated header;"
                        " use header_row=1, model_column=1; include the exact header in metric"
                        " to preserve the experimental condition.")
            if table.context:
                heading += " Suite (copy into suite): " + table.context[0].text
        sections.append(heading)

        for row_number, row in enumerate(
            table.extract(),
            start=1,
        ):
            if selections is not None:
                allowed = selections[table_number]
                if allowed is not None and row_number != 1 and row_number not in allowed:
                    continue
            cells = {
                f"C{column}": normalize(text)
                if text is not None
                else None
                for column, text in enumerate(
                    row,
                    start=1,
                )
            }

            sections.append(
                f"R{row_number}: "
                + json.dumps(cells, ensure_ascii=False)
            )

    return "\n".join(sections)


def parse_numeric_cell(text: str) -> float:
    """Parse a reported scalar, optionally accompanied by uncertainty."""

    cleaned = normalize(text).replace("−", "-")

    unsigned = r"(?:\d+(?:\.\d+)?|\.\d+)"
    number = rf"[+-]?{unsigned}"

    match = re.fullmatch(
        rf"({number})(?:\s*±\s*{unsigned})?\s*%?",
        cleaned,
    )

    if match is None:
        raise TableEvidenceError(
            f"Unsupported numerical cell: {text!r}"
        )

    return float(match.group(1))


def cell_evidence(
    page,
    table,
    row: int,
    column: int,
    expected: str,
    selector: str,
) -> dict:
    """Locate exact text inside a specified table cell."""

    rows = table.extract()

    if not 1 <= row <= len(rows):
        raise TableEvidenceError("Invalid table row")

    if not 1 <= column <= len(rows[row - 1]):
        raise TableEvidenceError("Invalid table column")

    actual = rows[row - 1][column - 1]

    if actual is None:
        raise TableEvidenceError("The selected cell is empty")

    if normalize(actual) != normalize(expected):
        raise TableEvidenceError(
            f"Expected {expected!r}, found {actual!r}"
        )

    raw_bbox = table.rows[row - 1].cells[column - 1]

    if raw_bbox is None:
        raise TableEvidenceError("Cell has no bounding box")

    x0, top, x1, bottom = raw_bbox

    # Convert top-origin pdfplumber coordinates to
    # bottom-origin PDF coordinates required by MediaRef.
    cell_bbox = [
        x0,
        page.height - bottom,
        x1,
        page.height - top,
    ]

    matches = [
        bbox
        for bbox in find_quote(page, actual)
        if inside(bbox, cell_bbox)
    ]

    if len(matches) != 1:
        raise TableEvidenceError(
            f"Cannot uniquely locate {actual!r} in the selected cell"
        )

    return {
        "bbox": matches[0],
        selector: normalize(actual),
    }


def geometry_evidence(page, table: GeometryTable, fact: TableResultFact) -> list[dict]:
    """Check reconstructed cells and separately ground every printed header part."""
    if fact.header_row != 1 or fact.model_column != 1 or fact.column < 2:
        raise TableEvidenceError("Use header_row=1, model_column=1 and a numerical column")
    if not 2 <= fact.row <= len(table.grid):
        raise TableEvidenceError("Invalid table row")
    if not 2 <= fact.column <= len(table.grid[fact.row - 1]):
        raise TableEvidenceError("Invalid table column")
    value = table.grid[fact.row - 1][fact.column - 1]
    model = table.grid[fact.row - 1][0]
    header = table.grid[0][fact.column - 1]
    for cell, expected in ((value, fact.cell_text), (model, fact.entity), (header, fact.header)):
        if normalize(cell.text) != normalize(expected):
            raise TableEvidenceError(f"Expected {cell.text!r}, found {expected!r}")
    if normalize(header.text).casefold() not in normalize(fact.metric).casefold():
        raise TableEvidenceError(f"Include exact grouped header {header.text!r} in metric")
    if table.context:
        if normalize(fact.suite or "").casefold() != normalize(table.context[0].text).casefold():
            raise TableEvidenceError(f"Suite must match {table.context[0].text!r}")

    def locate(part, selector):
        x0, top, x1, bottom = part.bbox
        bounds = [x0, page.height - bottom, x1, page.height - top]
        matches = [box for box in find_quote(page, part.text)
                   if inside(box, bounds, slack=0.1)]
        if len(matches) != 1:
            raise TableEvidenceError(f"Cannot uniquely ground {part.text!r} in reconstructed cell")
        return {"page": fact.page, "bbox": matches[0], selector: normalize(part.text)}

    return ([locate(part, "value") for part in value.parts]
            + [locate(part, "quote") for part in model.parts + header.parts + table.context])


def locate_table_result(
    pdf: Path,
    fact: TableResultFact,
) -> list[dict]:
    """Verify a result against its value, model and header cells."""

    with pdfplumber.open(pdf) as document:

        if not 1 <= fact.page <= len(document.pages):
            raise TableEvidenceError("Invalid PDF page")

        page = document.pages[fact.page - 1]

        tables = detect_tables(page)

        if not 1 <= fact.table <= len(tables):
            raise TableEvidenceError("Invalid table number")

        table = tables[fact.table - 1]

        if fact.header_row >= fact.row:
            raise TableEvidenceError(
                "The header must precede the result row"
            )

        if fact.model_column == fact.column:
            raise TableEvidenceError(
                "Model and result cells must be different"
            )

        if parse_numeric_cell(fact.cell_text) != fact.value:
            raise TableEvidenceError(
                "Reported value does not match the numerical cell"
            )

        if "%" in fact.cell_text and "%" not in fact.metric:
            raise TableEvidenceError(
                "The percentage unit is missing from the metric"
            )

        if isinstance(table, GeometryTable):
            return geometry_evidence(page, table, fact)

        value = cell_evidence(
            page,
            table,
            fact.row,
            fact.column,
            fact.cell_text,
            "value",
        )

        model = cell_evidence(
            page,
            table,
            fact.row,
            fact.model_column,
            fact.entity,
            "quote",
        )

        header = cell_evidence(
            page,
            table,
            fact.header_row,
            fact.column,
            fact.header,
            "quote",
        )

        return [
            {"page": fact.page, **item}
            for item in [value, model, header]
        ]