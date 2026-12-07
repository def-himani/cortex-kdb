"""Offline regression tests for the grouped layouts and legacy cache keys."""
from pathlib import Path

import pdfplumber
import pytest

from kdb_tools.agent import Chunk
from kdb_tools.media import sha256_of

from kdbagent import ingest
from kdbagent.chunk_cache import ChunkCache, USAGE_KEYS
from kdbagent.chunking import GroupedChunk, grouped_parts
from kdbagent.table_geometry import GeometryTable
from kdbagent.tables import (
    TableEvidenceError, TableResultFact, detect_tables, geometry_evidence,
    locate_table_result, parse_numeric_cell,
)


@pytest.mark.parametrize("paper,page_number,expected", [
    ("2306.03310", 7, 72),
    ("2307.15818", 23, 48),
])
def test_grouped_tables_ground_each_numeric_cell(paper, page_number, expected):
    path = Path("kdb/papers") / f"{paper}.pdf"
    with pdfplumber.open(path) as pdf:
        page = pdf.pages[page_number - 1]
        tables = detect_tables(page)
        found = 0
        first_fact = None
        for number, table in enumerate(tables, 1):
            if not isinstance(table, GeometryTable):
                continue
            grid = table.extract()
            for row in range(2, len(grid) + 1):
                for column in range(2, len(grid[row - 1]) + 1):
                    text = grid[row - 1][column - 1]
                    header = grid[0][column - 1]
                    fact = TableResultFact(
                        kind="table_result", entity=grid[row - 1][0],
                        sentence="Table result.", page=page_number, table=number,
                        row=row, column=column, header_row=1, model_column=1,
                        header=header, cell_text=text, value=parse_numeric_cell(text),
                        metric=header, suite=table.context[0].text if table.context else None,
                    )
                    refs = geometry_evidence(page, table, fact)
                    assert refs[0]["value"] == text
                    assert len(refs) >= 3
                    assert all(r["page"] == page_number for r in refs)
                    if first_fact is None:
                        first_fact = fact
                    found += 1
        assert found == expected
        assert first_fact is not None
        parts = list(grouped_parts(path, page, page_number, tables, 10000))
        assert not parts[0][0].table_only
        expected_rows = {(n, row) for n, t in enumerate(tables, 1)
                         if isinstance(t, GeometryTable)
                         for row in range(2, len(t.grid) + 1)}
        actual_rows = []
        for chunk, prompt in parts[1:]:
            assert chunk.table_only
            assert len(chunk.table_rows) == 1
            for number, rows in chunk.table_rows.items():
                assert 1 <= len(rows) <= 2
                assert f"=== TABLE {number} ===" in prompt
                actual_rows.extend((number, row) for row in rows)
        assert set(actual_rows) == expected_rows
        assert len(actual_rows) == len(expected_rows)

    assert locate_table_result(path, first_fact)
    with pytest.raises(TableEvidenceError):
        locate_table_result(path, first_fact.model_copy(update={"value": -999}))
    scoped = GroupedChunk(path, [page_number], table_rows={first_fact.table: {first_fact.row}},
                          table_only=True)
    assert not ingest.grouped_scope_errors(scoped, [first_fact])
    assert ingest.grouped_scope_errors(scoped, [first_fact.model_copy(update={"row": 999})])


@pytest.mark.parametrize("old_hash", [
    "3fb22c04fb46f0cf6b08d325ac1eea8065ed5d0837c9ab52f3e3b65bad033055",
    "b100b30a7906b18dcad58e341f2753d5b2fbf2408df0f9a7510258943ece85dd",
])
def test_exact_legacy_cache_replay(tmp_path, old_hash):
    pdf = Path("kdb/papers/2307.15818.pdf")
    chunk = Chunk(pdf, [1])
    sha = sha256_of(pdf.read_bytes())
    prompt = "unchanged prompt"
    old_identity = {"model": "test", "table_validator_sha256": old_hash}
    old = ChunkCache(tmp_path, old_identity)
    old_path = old.path(sha, [1], prompt)
    old.save(old_path, {"facts": []}, {k: 0 for k in USAGE_KEYS})
    current = ChunkCache(tmp_path, {"model": "test",
                                   "table_validator_sha256": "new",
                                   "table_geometry_sha256": "new-geometry"})
    assert ingest.load_validated_chunk(chunk, prompt, pdf_sha256=sha, cache=current).cached
    assert not current.path(sha, [1], prompt).exists()
    assert ingest.load_validated_chunk(chunk, "changed prompt", pdf_sha256=sha, cache=current) is None
    other_model = ChunkCache(tmp_path, dict(current.identity, model="different"))
    assert ingest.load_validated_chunk(chunk, prompt, pdf_sha256=sha, cache=other_model) is None



def test_complete_saved_group_replays_without_model(tmp_path):
    from types import SimpleNamespace
    import json

    pdf = Path("kdb/papers/2307.15818.pdf")
    sha = sha256_of(pdf.read_bytes())
    with pdfplumber.open(pdf) as document:
        page = document.pages[22]
        tables = detect_tables(page)
        number, table = next((i, t) for i, t in enumerate(tables, 1)
                             if isinstance(t, GeometryTable))
        chunk, prompt = next((c, p) for c, p in grouped_parts(pdf, page, 23, tables, 10000)
                             if c.table_only and c.table_rows == {number: {6, 7}})
        grid = table.extract()

    facts = []
    for row in (6, 7):
        for col in range(2, 10):
            cell = grid[row - 1][col - 1]
            header = grid[0][col - 1]
            facts.append(TableResultFact(
                kind="table_result", entity=grid[row - 1][0], sentence="Table result.",
                page=23, table=number + 3, row=row, column=col, header=header,
                cell_text=cell, value=parse_numeric_cell(cell), metric=header,
            ).model_dump(mode="json"))
    cache = ChunkCache(tmp_path, {"model": "test"})
    path = cache.path(sha, chunk.pages, prompt)

    def diagnostic(raw):
        cache.failure(path, {
            "error_type": "UnexpectedModelBehavior", "pages": [23],
            "messages": [
                {"kind": "request", "parts": [{"part_kind": "user-prompt", "content": prompt}]},
                {"kind": "response", "parts": [{"part_kind": "tool-call", "tool_name": "final_result",
                  "args": json.dumps({"facts": raw})}]},
            ],
        })

    diagnostic(facts[:-1])
    assert ingest.recover_complete_group(chunk, prompt, cache, path) is None
    assert not path.exists()
    diagnostic([dict(facts[0], value=-999), *facts[1:]])
    assert ingest.recover_complete_group(chunk, prompt, cache, path) is None
    assert not path.exists()
    diagnostic(facts)
    assert ingest.recover_complete_group(chunk, prompt + " changed", cache, path) is None
    assert not path.exists()

    def unexpected_call(*args, **kwargs):
        pytest.fail("complete recovery must not call the model")

    result = ingest.run_extraction_chunk(SimpleNamespace(run_sync=unexpected_call),
                                        chunk, prompt, pdf_sha256=sha, cache=cache)
    assert result.cached and len(result.output.facts) == 16
    assert all(f.table == number for f in result.output.facts)
    assert result.usage == {k: 0 for k in USAGE_KEYS}
    assert path.with_suffix(".failed.json").is_file()
    assert ingest.load_validated_chunk(chunk, prompt, pdf_sha256=sha, cache=cache).cached
