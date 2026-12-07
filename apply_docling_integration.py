"""Apply the local parser adapter to the existing 55ffbf0 ingestion architecture.
Run from the repository root. Source edits only; no model or lake operations.
"""
from hashlib import sha256
from pathlib import Path
import os
import tempfile

MARKER = "# cortex local docling adapter v1"


def replace_once(s, old, new, file):
    if s.count(old) != 1:
        raise SystemExit(f"{file}: expected one matching block; unsupported source version. No Docling edits applied.")
    return s.replace(old, new, 1)


def main():
    root = Path.cwd()
    paths = [root / "kdbagent" / name for name in ("tables.py", "chunking.py", "ingest.py")]
    if not all(p.is_file() for p in paths) or not (root / "scripts/docling_worker.py").is_file():
        raise SystemExit("Extract the archive directly into the cortex-kdb repository first.")
    originals = [p.read_text(encoding="utf-8") for p in paths]
    if all(MARKER in s for s in originals):
        print("Docling adapter already installed.")
        return
    if any(MARKER in s for s in originals):
        raise SystemExit("Partial Docling patch detected; inspect files before proceeding.")
    tables, chunks, ingest = originals
    old_hash = sha256(paths[0].read_bytes()).hexdigest()
    tables = replace_once(tables, 'def detect_tables(page):', 'def detect_legacy_tables(page):', paths[0])
    tables += '\n\n' + MARKER + '\ndef detect_tables(page):\n    """Keep historical table indices; append locally parsed grids for new evidence."""\n    from .docling_layout import cached_tables\n    return detect_legacy_tables(page) + cached_tables(page)\n'
    chunks = replace_once(chunks, 'from .tables import data_rows, detect_tables, render_tables',
        'from .tables import data_rows, detect_tables, detect_legacy_tables, render_tables\n'
        'from .docling_layout import enabled as docling_enabled, selected_tables\n' + MARKER, paths[1])
    chunks = replace_once(chunks, 'def scientific_parts(pdf, page, page_number, tables, prose, budget):',
        'def scientific_parts(pdf, page, page_number, tables, prose, budget, *, active=None):', paths[1])
    chunks = replace_once(chunks,
        '    targets = {number: data_rows(table) for number, table in enumerate(tables, 1)}\n    ordinary = {number: None for number, rows in targets.items() if not rows}',
        '    targets = {number: data_rows(table) for number, table in enumerate(tables, 1)\n'
        '               if active is None or number in active}\n'
        '    ordinary = {number: None for number, rows in targets.items() if not rows}', paths[1])
    chunks = replace_once(chunks, '        rows = targets[number]\n        if not rows:',
        '        rows = targets.get(number, [])\n        if not rows:', paths[1])
    chunks = replace_once(chunks, '            end = min(start + 2, len(rows))',
        '            # Group more narrow table rows, but cap the number of numeric candidates.\n'
        '            end = min(start + (4 if active is not None else 2), len(rows))\n'
        '            if active is not None:\n'
        '                from .tables import parse_numeric_cell, TableEvidenceError\n'
        '                def count_values(row):\n'
        '                    count = 0\n'
        '                    for value in grid[row-1]:\n'
        '                        if not value:\n'
        '                            continue\n'
        '                        try:\n'
        '                            parse_numeric_cell(value)\n'
        '                        except TableEvidenceError:\n'
        '                            continue\n'
        '                        count += 1\n'
        '                    return count\n'
        '                while end > start + 1 and sum(count_values(r) for r in rows[start:end]) > 12:\n'
        '                    end -= 1', paths[1])
    chunks = replace_once(chunks, '                detected = detect_tables(page)\n                tables = render_tables(page, tables=detected)',
        '                detected = detect_tables(page) if docling_enabled() else detect_legacy_tables(page)\n'
        '                tables = render_tables(page, tables=detected)', paths[1])
    chunks = replace_once(chunks, '            if scientific and detected:',
        '            if scientific and (detected or docling_enabled()):', paths[1])
    chunks = replace_once(chunks, '                    yield from scientific_parts(pdf, page, page_number, detected, text, token_budget)',
        '                    active = selected_tables(detected) if docling_enabled() else None\n'
        '                    yield from scientific_parts(pdf, page, page_number, detected, text, token_budget, active=active)', paths[1])
    ingest = replace_once(ingest, 'from .resolution import TermResolver, normalize_name',
        'from .resolution import TermResolver, normalize_name\n'
        'from .docling_layout import enabled as docling_enabled, prepare_layout\n' + MARKER, paths[2])
    ingest = replace_once(ingest,
        '        "table_validator_sha256": sha256(Path(__file__).with_name("tables.py").read_bytes()).hexdigest(),',
        '        # Preserve exact historical cache keys with the original parser.\n'
        '        "table_validator_sha256": (sha256(Path(__file__).with_name("tables.py").read_bytes()).hexdigest()\n'
        f'                                   if docling_enabled() else "{old_hash}"),\n'
        '        **({"docling_adapter_sha256": sha256(Path(__file__).with_name("docling_layout.py").read_bytes()).hexdigest()}\n'
        '           if docling_enabled() else {}),', paths[2])
    ingest = replace_once(ingest, '    # Calculate the available context budget for PDF text.\n    prompt_budget = get_prompt_budget(context)',
        '    if docling_enabled():\n        prepare_layout(pdf)\n\n'
        '    # Calculate the available context budget for PDF text.\n    prompt_budget = get_prompt_budget(context)', paths[2])
    # Check all edit anchors and source syntax before changing any original file.
    changes = [tables, chunks, ingest]
    for p, s in zip(paths, changes):
        compile(s, str(p), "exec")
    backups = [p.with_suffix(p.suffix + ".before-docling") for p in paths]
    if any(p.exists() for p in backups):
        raise SystemExit("Existing .before-docling backups found; refusing to overwrite them.")
    for p, s in zip(backups, originals):
        p.write_text(s, encoding="utf-8")
    for p, s in zip(paths, changes):
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=p.parent, delete=False) as f:
            f.write(s)
            temp = Path(f.name)
        os.replace(temp, p)
    print("Docling adapter installed. Existing database, PDFs and extraction cache unchanged.")
    print("Set CORTEX_PDF_PARSER=docling for new ingestion; omit it for original parser mode.")
    print("Original files backed up as *.before-docling (do not commit backups).")


if __name__ == "__main__":
    main()
