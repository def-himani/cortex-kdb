"""Apply small integration edits without replacing the current extraction prompt."""
from pathlib import Path


def update_source(source: str) -> str:
    marker = '    recovery: dict | None = None\n'
    if marker in source:
        if 'CORTEX_RECOVER_PARTIAL' not in source:
            raise ValueError('Unexpected partially installed recovery integration')
        return source
    changes = [
        ('    original_usage: dict[str, int] | None = None\n',
         '    original_usage: dict[str, int] | None = None\n' + marker),
        ('    path = cache.path(pdf_sha256, list(chunk.pages), prompt) if cache is not None else None\n',
         '    from .recovery import recover_saved_failure\n\n'
         '    allow_recovery = os.environ.get("CORTEX_RECOVER_PARTIAL") == "1"\n'
         '    path = cache.path(pdf_sha256, list(chunk.pages), prompt) if cache is not None else None\n'),
        ('                output = ChunkFacts.model_validate(entry["output"])\n',
         '                if entry.get("recovery") and not allow_recovery:\n'
         '                    raise ValueError("Partial recovery requires CORTEX_RECOVER_PARTIAL=1")\n'
         '                output = ChunkFacts.model_validate(entry["output"])\n'),
        ('                return ChunkRun(output, {key: 0 for key in USAGE_KEYS}, True, entry["usage"])\n',
         '                return ChunkRun(output, {key: 0 for key in USAGE_KEYS}, True,\n'
         '                                entry["usage"], entry.get("recovery"))\n'),
        ('    if cache is None:\n        result = agent.run_sync(prompt, deps=chunk)\n',
         '    if allow_recovery and cache is not None and path is not None:\n'
         '        recovered = recover_saved_failure(chunk, cache, path)\n'
         '        if recovered is not None:\n'
         '            output, historical_usage, metadata = recovered\n'
         '            print(f"Recovered {len(output.facts)} facts from saved failure; review required", flush=True)\n'
         '            return ChunkRun(output, {key: 0 for key in USAGE_KEYS}, True, historical_usage, metadata)\n\n'
         '    if cache is None:\n        result = agent.run_sync(prompt, deps=chunk)\n'),
        ('                    print(f"Could not save chunk failure diagnostic: {log_error}", flush=True)\n                raise\n',
         '                    print(f"Could not save chunk failure diagnostic: {log_error}", flush=True)\n'
         '                else:\n'
         '                    if allow_recovery and type(error).__name__ == "UnexpectedModelBehavior":\n'
         '                        recovered = recover_saved_failure(chunk, cache, path)\n'
         '                        if recovered is not None:\n'
         '                            output, observed_usage, metadata = recovered\n'
         '                            print(f"Recovered {len(output.facts)} facts after failed retries; review required", flush=True)\n'
         '                            return ChunkRun(output, observed_usage, recovery=metadata)\n'
         '                raise\n'),
        ('            "original_usage": result.original_usage,\n',
         '            "original_usage": result.original_usage,\n'
         '            "recovery": result.recovery,\n'),
        ('        status = "Reused" if result.cached else "Completed"\n',
         '        status = "Reused" if result.cached else "Completed"\n'
         '        if result.recovery:\n'
         '            status += " (partial recovery; review required)"\n'),
    ]
    for old, new in changes:
        if source.count(old) != 1:
            raise ValueError(f'Expected exactly one matching integration point: {old.strip()[:120]}')
        source = source.replace(old, new, 1)
    compile(source, 'kdbagent/ingest.py', 'exec')
    return source


def main():
    target = Path('kdbagent/ingest.py')
    original = target.read_text(encoding='utf-8')
    updated = update_source(original)
    if updated == original:
        print('Recovery integration already installed')
        return
    backup = Path('lake/ingest-before-partial-recovery.py')
    backup.parent.mkdir(parents=True, exist_ok=True)
    if not backup.exists():
        backup.write_text(original, encoding='utf-8')
    temporary = target.with_suffix('.tmp')
    temporary.write_text(updated, encoding='utf-8')
    temporary.replace(target)
    print('Recovery installed; extraction instructions and existing cache keys preserved')
    print(f'Original source backup: {backup}')


if __name__ == '__main__':
    main()
