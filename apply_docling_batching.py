"""Pack Docling table rows into bounded larger batches, preserving evidence and caches."""
from pathlib import Path
import os
import re
import tempfile

MARKER = '# cortex docling batching v2'
root = Path.cwd()


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise SystemExit('Unexpected source version; no changes applied. Use the preceding Docling integration first.')
    return source.replace(old, new, 1)


def main():
    paths = [root / 'kdbagent/chunking.py', root / 'kdbagent/ingest.py']
    originals = [p.read_text() for p in paths]
    if all(MARKER in s for s in originals):
        print('Docling batching already installed.'); return
    if any(MARKER in s for s in originals) or not all('# cortex local docling adapter v1' in s for s in originals):
        raise SystemExit('Expected complete Docling v1 installation. No changes applied.')
    chunks, ingest = originals
    start = chunks.index('            # Group more narrow table rows, but cap the number of numeric candidates.')
    end = chunks.index('            while True:', start)
    chunks = chunks[:start] + '''            # cortex docling batching v2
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
''' + chunks[end:]
    # Reuse an older cache only for exactly matching prompts, PDF hashes,
    # model configuration and schema, and after the current grounding checks.
    m = re.search(r'if docling_enabled\(\) else "([a-f0-9]{64})"\),', ingest)
    if not m:
        raise SystemExit('Original parser cache fingerprint not found. No changes applied.')
    original_hash = m.group(1)
    anchor = '''    if entry is None:
        return None
    if entry.get("recovery") and not allow_partial:'''
    replacement = f'''    {MARKER}
    if entry is None and "docling_adapter_sha256" in cache.identity:
        old_identity = dict(cache.identity)
        old_identity.pop("docling_adapter_sha256", None)
        old_identity["table_validator_sha256"] = "{original_hash}"
        old_cache = ChunkCache(cache.directory, old_identity)
        # Reuse the same prompt only, with all the current validation checks.
        return load_validated_chunk(chunk, prompt, pdf_sha256=pdf_sha256,
                                    cache=old_cache, allow_partial=allow_partial)
    if entry is None:
        return None
    if entry.get("recovery") and not allow_partial:'''
    ingest = replace_once(ingest, anchor, replacement)
    changes = [chunks, ingest]
    for p, s in zip(paths, changes):
        compile(s, str(p), 'exec')
    backups = [p.with_suffix(p.suffix + '.before-docling-batching') for p in paths]
    if any(p.exists() for p in backups):
        raise SystemExit('Backups already exist; refusing to overwrite them.')
    for p, s in zip(backups, originals):
        p.write_text(s)
    for p, s in zip(paths, changes):
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=p.parent, delete=False) as f:
            f.write(s); tmp = Path(f.name)
        os.replace(tmp, p)
    print('Installed larger Docling table batches and exact historical cache reuse.')
    print('No model calls, database writes, or cache deletion.')

if __name__ == '__main__':
    main()
