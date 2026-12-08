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


class TableContextCell(BaseModel):
    """An additional protocol or grouped header cell in the same table."""

    row: int = Field(ge=1)
    column: int = Field(ge=1)
    text: str = Field(min_length=1)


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

    model_row: int | None = Field(default=None, ge=1)
    header_column: int | None = Field(default=None, ge=1)
    context_cells: list[TableContextCell] = Field(default_factory=list, max_length=8)
    condition_evidence: list[Quote] = Field(default_factory=list, max_length=6)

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


def detect_legacy_tables(page):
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
                  and not any(tables_overlap(table.bbox, new.bbox) for new in recovered)]
        tables.extend(recovered)

    # Preserve indices of the grids already supplied to the extractor.
    tables.sort(key=lambda table: (table.bbox[1], table.bbox[0]))
    x0, top, x1, bottom = page.bbox
    middle = (x0 + x1) / 2
    halves = (
        page.crop((x0, top, middle, bottom), strict=False),
        page.crop((middle, top, x1, bottom), strict=False),
    )
    # Ruled boundaries are stronger evidence than whitespace alignment.
    # For borderless fallback, try the intact page before cropped regions
    # so a wide grid is not cut at an arbitrary page midpoint.
    for strategy, regions in (("lines", (*halves, page)), ("text", (page, *halves))):
        for region in regions:
            settings = {"vertical_strategy": "text", "horizontal_strategy": strategy,
                        "min_words_horizontal": 2}
            for candidate in region.find_tables(table_settings=settings):
                if len(data_rows(candidate)) < (1 if strategy == "lines" else 2):
                    continue
                if any(tables_overlap(candidate.bbox, table.bbox) for table in tables):
                    continue
                tables.append(candidate)
    return tables


def tables_overlap(a, b):
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def data_rows(table):
    """Find labeled measurement rows and unlabeled numeric rows after headers."""
    rows = []
    for index, row in enumerate(table.extract(), 1):
        cells = [normalize(cell).replace("−", "-") for cell in row if cell and cell.strip()]
        numbers = sum(
            _MEASUREMENT.fullmatch(cell) is not None
            or re.match(r"^\s*[-+]?(?:\d|\.\d)", cell) is not None
            for cell in cells
        )
        if numbers and (numbers < len(cells) or (index > 1 and numbers >= 2)):
            rows.append(index)
    return rows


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


_NUMBER = r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+|(?=\.\d))(?:\.\d+)?(?:[eE][+-]?\d+)?"
_MEASUREMENT = re.compile(
    rf"({_NUMBER})\s*%?(?:\s*(?:±|\+/-)\s*{_NUMBER}\s*%?)?\s*[*†‡]*"
)


def parse_numeric_cell(text: str) -> float:
    """Parse the printed central estimate without changing its scale."""
    if not isinstance(text, str) or not text.strip():
        raise TableEvidenceError("Empty or non-text numerical cell")
    match = _MEASUREMENT.fullmatch(normalize(text).replace("−", "-"))
    if match is None:
        raise TableEvidenceError(f"Unsupported numerical cell: {text!r}")
    return float(match[1].replace(",", ""))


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


def task_header_evidence(page, table, fact: TableResultFact) -> dict:
    """Ground a full task label when the extracted table cell clips its text."""
    rows = table.extract()
    row, column = fact.header_row, fact.header_column or fact.column
    if not 1 <= row <= len(rows) or not 1 <= column <= len(rows[row - 1]):
        raise TableEvidenceError("Invalid task header cell")
    actual = rows[row - 1][column - 1]
    if actual is None or normalize(actual) != normalize(fact.header):
        raise TableEvidenceError("Task header differs from the selected table cell")
    visible = normalize(actual).casefold()
    task = normalize(fact.task or "")
    if not task or not task.casefold().startswith(visible):
        raise TableEvidenceError("Task label is not an expansion of the selected header")
    raw_bbox = table.rows[row - 1].cells[column - 1]
    if raw_bbox is None:
        raise TableEvidenceError("Task header cell has no bounding box")
    x0, top, x1, bottom = raw_bbox
    matches = []
    for box in find_quote(page, task):
        qx0, by0, qx1, by1 = box
        quote_top, quote_bottom = page.height - by1, page.height - by0
        overlap_width = max(0, min(x1, qx1) - max(x0, qx0))
        overlap_height = max(0, min(bottom, quote_bottom) - max(top, quote_top))
        quote_area = max(0, qx1 - qx0) * max(0, quote_bottom - quote_top)
        if quote_area and overlap_width * overlap_height / quote_area >= 0.75:
            matches.append(box)
    if len(matches) != 1:
        raise TableEvidenceError(
            f"Cannot uniquely locate task {fact.task!r} in the selected header cell"
        )
    return {"bbox": matches[0], "quote": task}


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
    if normalize(header.text).casefold() not in normalize(fact.header).casefold():
        raise TableEvidenceError(f"Reported header does not include {header.text!r}")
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


def locate_table_result(pdf: Path, fact: TableResultFact) -> list[dict]:
    """Verify a result against the source PDF."""
    with pdfplumber.open(pdf) as document:
        if not 1 <= fact.page <= len(document.pages):
            raise TableEvidenceError("Invalid PDF page")
        page = document.pages[fact.page - 1]
        return locate_table_cells(page, detect_tables(page), fact)


def locate_table_cells(page, tables, fact: TableResultFact) -> list[dict]:
    """Verify the value, model, headers and protocol cells of one measurement."""
    if not 1 <= fact.table <= len(tables):
        raise TableEvidenceError("Invalid table number")

    table = tables[fact.table - 1]

    model_row = fact.model_row or fact.row
    header_column = fact.header_column or fact.column
    conventional = (
        model_row == fact.row and fact.model_column != fact.column
        and fact.header_row < fact.row and header_column == fact.column
    )
    transposed = (
        model_row < fact.row and fact.model_column == fact.column
        and fact.header_row == fact.row and header_column < fact.column
    )
    if not (conventional or transposed):
        raise TableEvidenceError("Model and condition cells do not align with the result")

    if parse_numeric_cell(fact.cell_text) != fact.value:
        raise TableEvidenceError(
            "Reported value does not match the numerical cell"
        )

    if "%" in fact.cell_text and "%" not in fact.metric:
        raise TableEvidenceError(
            "The percentage unit is missing from the metric"
        )

    if isinstance(table, GeometryTable):
        if not conventional or fact.context_cells:
            raise TableEvidenceError("Use the reconstructed grid's printed model and header labels")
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
        model_row,
        fact.model_column,
        fact.entity,
        "quote",
    )

    try:
        header = cell_evidence(
            page,
            table,
            fact.header_row,
            header_column,
            fact.header,
            "quote",
        )
    except TableEvidenceError:
        if not fact.task:
            raise
        header = task_header_evidence(page, table, fact)

    context = []
    for cell in fact.context_cells:
        try:
            context.append(cell_evidence(
                page, table, cell.row, cell.column, cell.text, "quote",
            ))
        except TableEvidenceError:
            if not fact.task:
                raise
            task_cell = fact.model_copy(update={
                "header_row": cell.row,
                "header_column": cell.column,
                "header": cell.text,
            })
            context.append(task_header_evidence(page, table, task_cell))
    return [{"page": fact.page, **item} for item in [value, model, header, *context]]


# cortex local docling adapter v1
def detect_tables(page):
    """Keep historical table indices; append locally parsed grids for new evidence."""
    from .docling_layout import cached_tables
    return detect_legacy_tables(page) + cached_tables(page)
