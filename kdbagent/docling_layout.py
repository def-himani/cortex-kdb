"""Local layout cache and adapter to the existing PDF evidence table interface.

Docling suggests geometry. PDF text and the official locator remain authoritative.
Old table indices are never renumbered; Docling grids occupy appended indices.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace


def enabled():
    return os.environ.get("CORTEX_PDF_PARSER", "pdfplumber") == "docling"


@lru_cache(maxsize=128)
def _hash(path, size, mtime):
    return sha256(Path(path).read_bytes()).hexdigest()


def source_hash(path):
    path = Path(path).resolve()
    stat = path.stat()
    return _hash(str(path), stat.st_size, stat.st_mtime_ns)


def layout_path(pdf):
    pdf = Path(pdf).resolve()
    # Standard course layout: <project>/kdb/papers/<id>.pdf.
    if pdf.parent.name != "papers" or not (pdf.parent.parent.parent / "kdb.toml").is_file():
        return None
    return pdf.parent.parent.parent / "lake" / "docling-layout" / (source_hash(pdf) + ".json")


@lru_cache(maxsize=32)
def _read(path, mtime, size):
    obj = json.loads(Path(path).read_text(encoding="utf-8"))
    if obj.get("format") != 1 or obj.get("source_sha256") != Path(path).stem or not isinstance(obj.get("pages"), dict):
        raise ValueError("Invalid Docling layout cache: " + str(path))
    return obj


def read_layout(path):
    stat = path.stat()
    return _read(str(path), stat.st_mtime_ns, stat.st_size)


def prepare_layout(pdf):
    """Run only the local parser, once for a source hash. Never call OpenRouter."""
    pdf = Path(pdf).resolve()
    path = layout_path(pdf)
    if path is None:
        raise ValueError("Docling requires a PDF in the project's kdb/papers directory")
    if path.is_file():
        return read_layout(path)
    project = pdf.parent.parent.parent
    python = Path(os.environ.get("CORTEX_DOCLING_PYTHON", str(project / "lake/docling-venv/bin/python")))
    if not python.is_file():
        raise ValueError("Install the isolated Docling environment first (README_DOCLING.md)")
    path.parent.mkdir(parents=True, exist_ok=True)
    # Create a separate temporary output; never replace the original PDF or old cache.
    fd, name = tempfile.mkstemp(prefix="docling-", suffix=".json", dir=path.parent)
    os.close(fd)
    temp = Path(name)
    try:
        print(f"Local Docling parsing: {pdf.name} (no OpenRouter calls)", flush=True)
        subprocess.run([str(python.absolute()), str(project / "scripts/docling_worker.py"),
                        str(pdf), str(temp)], check=True, cwd=project)
        obj = json.loads(temp.read_text(encoding="utf-8"))
        if obj.get("format") != 1 or obj.get("source_sha256") != source_hash(pdf) or not obj.get("pages"):
            raise ValueError("Docling output failed source identity checks")
        temp.replace(path)
        return read_layout(path)
    finally:
        temp.unlink(missing_ok=True)


@dataclass
class DoclingTable:
    bbox: tuple
    grid: list
    rows: list

    def extract(self):
        return self.grid


def _box(raw, page):
    if not isinstance(raw, list) or len(raw) != 4 or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in raw):
        return None
    x0, top, x1, bottom = map(float, raw)
    left, upper, right, lower = page.bbox
    x0, top = max(x0, left), max(top, upper)
    x1, bottom = min(x1, right), min(bottom, lower)
    return (x0, top, x1, bottom) if x1 > x0 and bottom > top else None


def _table(page, raw):
    from .tables import normalize, parse_numeric_cell, TableEvidenceError
    n, m = raw.get("rows"), raw.get("cols")
    if not isinstance(n, int) or not isinstance(m, int) or not 2 <= n <= 300 or not 2 <= m <= 100 or n*m > 6000:
        return None
    outer = _box(raw.get("bbox"), page)
    if outer is None:
        return None
    grid = [[None] * m for _ in range(n)]
    boxes = [[None] * m for _ in range(n)]
    for cell in raw.get("cells", []):
        try:
            r0, r1, c0, c1 = (cell[k] for k in ("r0", "r1", "c0", "c1"))
            if not all(type(v) is int for v in (r0, r1, c0, c1)) or not (0 <= r0 < r1 <= n and 0 <= c0 < c1 <= m):
                return None
            bbox = _box(cell.get("bbox"), page)
            if bbox is None:
                continue
            # Derive the string from the ORIGINAL PDF, not model-generated text.
            text = normalize(page.crop(bbox, strict=False).extract_text(x_tolerance=1.5) or "")
            if not text:
                continue
            # A numerical merged cell is not a measurement for each spanned column.
            try:
                parse_numeric_cell(text)
                if r1-r0 != 1 or c1-c0 != 1:
                    continue
            except TableEvidenceError:
                pass
            # Retain multi-column header labels in their covered positions.
            for r in range(r0, r1):
                for c in range(c0, c1):
                    if boxes[r][c] is not None and (boxes[r][c] != bbox or grid[r][c] != text):
                        return None
                    grid[r][c], boxes[r][c] = text, bbox
        except (KeyError, TypeError, ValueError):
            return None
    return DoclingTable(outer, grid, [SimpleNamespace(cells=row) for row in boxes])


def cached_tables(page):
    """Load appended tables for both new extraction and future offline grounding."""
    stream = getattr(getattr(page, "pdf", None), "stream", None)
    name = getattr(stream, "name", None)
    if not isinstance(name, (str, os.PathLike)):
        return []
    pdf = Path(name)
    if not pdf.is_file():
        return []
    path = layout_path(pdf)
    if path is None or not path.is_file():
        return []
    raw = read_layout(path)["pages"].get(str(page.page_number))
    if raw is None:
        return []
    # Refuse mismatched coordinate frames instead of guessing a transform.
    if (abs(raw["width"] - page.width) > 1 or abs(raw["height"] - page.height) > 1
            or abs(page.bbox[0]) > 0.1 or abs(page.bbox[1]) > 0.1):
        return []
    from .tables import data_rows
    tables = []
    for candidate in raw.get("tables", []):
        table = _table(page, candidate)
        if table is not None and data_rows(table):
            tables.append(table)
    return tables


def selected_tables(tables):
    """Prefer local structured grids; retain known exact reconstructed grids.

    Legacy candidates stay indexed for old evidence. No fallback to arbitrary
    text-aligned false-positive tables when Docling is selected.
    """
    from .table_geometry import GeometryTable
    from .tables import tables_overlap
    geometry = {i: t for i, t in enumerate(tables, 1) if isinstance(t, GeometryTable)}
    selected = set(geometry)
    for i, table in enumerate(tables, 1):
        if isinstance(table, DoclingTable) and not any(tables_overlap(table.bbox, g.bbox) for g in geometry.values()):
            selected.add(i)
    return selected


def main():
    parser = argparse.ArgumentParser(description="Parse one assigned PDF locally with Docling")
    parser.add_argument("--paper", required=True)
    args = parser.parse_args()
    from .lake import find_config
    from .library import PAPERS, HELD_OUT_PAPER
    if args.paper not in PAPERS or args.paper == HELD_OUT_PAPER:
        parser.error("Select one of the initial 30 assigned papers")
    pdf = find_config().parent / "kdb" / "papers" / f"{args.paper}.pdf"
    if source_hash(pdf) != PAPERS[args.paper]["sha256"]:
        raise ValueError("PDF differs from assigned version")
    obj = prepare_layout(pdf)
    print(f"Docling {obj['docling_version']}: {len(obj['pages'])} pages, "
          f"{sum(len(p['tables']) for p in obj['pages'].values())} table candidates")
    print(f"Layout cache: {layout_path(pdf)}; no model API calls, no lake writes")


if __name__ == "__main__":
    main()
