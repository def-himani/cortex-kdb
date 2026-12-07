"""Apply bounded extraction to cortex-kdb 55ffbf0 without changing cache keys.

Run from the project root. No model calls, tests, lake writes, or cache writes.
"""
from pathlib import Path
import os
import tempfile

ROOT = Path.cwd()
MARKER = '# cortex bounded extraction v1'


def replace_once(text, old, new, file):
    if text.count(old) != 1:
        raise SystemExit(f'{file}: expected one matching source block. No changes applied.')
    return text.replace(old, new, 1)


def main():
    paths = [ROOT / 'kdbagent/ingest.py', ROOT / 'kdbagent/recovery.py']
    if not all(p.is_file() for p in paths):
        raise SystemExit('Run from the cortex-kdb project directory.')
    sources = [p.read_text(encoding='utf-8') for p in paths]
    if all(MARKER in s for s in sources):
        print('Bounded extraction already installed.')
        return
    if any(MARKER in s for s in sources):
        raise SystemExit('Partial installation detected. Review the two files before applying.')
    ingest, recovery = sources
    def i(old, new):
        nonlocal ingest
        ingest = replace_once(ingest, old, new, paths[0])
    def r(old, new):
        nonlocal recovery
        recovery = replace_once(recovery, old, new, paths[1])
    i('from pydantic_ai.messages import ModelMessagesTypeAdapter, RetryPromptPart',
      'from pydantic_ai.messages import ModelMessagesTypeAdapter, RetryPromptPart\nfrom pydantic_ai.usage import UsageLimits\n' + MARKER)
    i('        report.get("error_type") == "PromptTooLong"\n        or output_validation_retries_exhausted(report)',
      '        report.get("error_type") in {"PromptTooLong", "UsageLimitExceeded"}\n        or output_validation_retries_exhausted(report)')
    i('    allow_recovery = (os.environ.get("CORTEX_RECOVER_PARTIAL") == "1"\n                      and not isinstance(chunk, GroupedChunk))',
      '    allow_recovery = os.environ.get("CORTEX_RECOVER_PARTIAL") == "1"')
    i('cache=cache, allow_partial=not scientific,',
      'cache=cache, allow_partial=not scientific or allow_recovery,')
    i('        if failure_path.is_file() and not scientific:',
      '        if failure_path.is_file() and (not scientific or os.environ.get("CORTEX_RETRY_FAILED_CHUNKS") != "1"):')
    i('        if failure_path.is_file() and (not scientific or os.environ.get("CORTEX_RETRY_FAILED_CHUNKS") != "1"):\n            saved_failure = json.loads(failure_path.read_text(encoding="utf-8"))\n            if chunk_local_extraction_failure(saved_failure):\n                recovered = recover_saved_failure(chunk, cache, path, report=saved_failure)',
      '        if failure_path.is_file() and (not scientific or os.environ.get("CORTEX_RETRY_FAILED_CHUNKS") != "1"):\n            saved_failure = json.loads(failure_path.read_text(encoding="utf-8"))\n            if chunk_local_extraction_failure(saved_failure):\n                recovered = (recover_saved_failure(chunk, cache, path, report=saved_failure)\n                             if allow_recovery or not isinstance(chunk, GroupedChunk) else None)')
    i('            result = agent.run_sync(prompt, deps=chunk, capabilities=[RequestBudget(context)])',
      '            # Do not spend dozens of model turns trying to repair a single chunk.\n            # Limit actual agent-loop responses; lower-level transport retries may still occur.\n            request_limit = int(os.environ.get("CORTEX_CHUNK_REQUEST_LIMIT", "3"))\n            if not 1 <= request_limit <= 10:\n                raise ValueError("CORTEX_CHUNK_REQUEST_LIMIT must be between 1 and 10")\n            result = agent.run_sync(prompt, deps=chunk, capabilities=[RequestBudget(context)],\n                                    usage_limits=UsageLimits(request_limit=request_limit))')
    i('                if cache is not None and (chunk_local_failure or (allow_recovery and type(error).__name__ == "UnexpectedModelBehavior")):',
      '                if cache is not None and (allow_recovery or not isinstance(chunk, GroupedChunk)) and (chunk_local_failure or (allow_recovery and type(error).__name__ == "UnexpectedModelBehavior")):')
    i('                        output, observed_usage, metadata = recovered\n                        print(f"Recovered {len(output.facts)} facts after failed retries; review required", flush=True)\n                        return ChunkRun(output, observed_usage, recovery=metadata)',
      '                        output, recovered_usage, metadata = recovered\n                        print(f"Recovered {len(output.facts)} facts after failed retries; review required", flush=True)\n                        return ChunkRun(output, recovered_usage, recovery=metadata)')
    i('ChunkFacts(facts=[]), observed_usage(payload),',
      'ChunkFacts(facts=[]), observed_usage(payload.get("messages", [])),')
    r('from .chunk_cache import USAGE_KEYS', 'from .chunk_cache import USAGE_KEYS\n' + MARKER)
    r('    if report.get("error_type") != "UnexpectedModelBehavior" or report.get("pages") != list(chunk.pages):',
      '    if report.get("error_type") not in {"UnexpectedModelBehavior", "UsageLimitExceeded"} or report.get("pages") != list(chunk.pages):')
    r('        metadata["reason"] = "output-validation retries exhausted"',
      '        metadata["reason"] = "bounded extraction ended before a complete validated response"')
    changes = [ingest, recovery]
    # Verify syntax only; this does not run the project or any tests.
    for path, source in zip(paths, changes):
        compile(source, str(path), 'exec')
    backups = [p.with_suffix(p.suffix + '.before-bounded') for p in paths]
    if any(p.exists() for p in backups):
        raise SystemExit('Existing .before-bounded backup found; refusing to overwrite it.')
    for p, src in zip(backups, sources):
        p.write_text(src, encoding='utf-8')
    for p, src in zip(paths, changes):
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=p.parent, delete=False) as f:
            f.write(src)
            temp = Path(f.name)
        os.replace(temp, p)
    print('Installed bounded extraction. No model requests made. Cache and lake unchanged.')
    print('Backups: kdbagent/ingest.py.before-bounded and kdbagent/recovery.py.before-bounded')


if __name__ == '__main__':
    main()
