"""Run the existing full ingestion and context-recovery pipeline; no per-paper approval gates."""
from __future__ import annotations

import argparse
import getpass
import json
import os
from pathlib import Path
import subprocess
import sys


def run(root, *args):
    print('\n>>> ' + ' '.join(str(x) for x in args), flush=True)
    return subprocess.run([sys.executable, *map(str, args)], cwd=root, check=False).returncode


def summarize(root):
    from kdbagent import lake
    from kdbagent.library import PAPERS, HELD_OUT_PAPER
    from kdbagent.reprocess import coverage
    from kdb_tools.actions.objects import read_row
    from kdb_tools.media import sha256_of
    from kdbagent.batch import atomic_json

    config = root / 'kdb.toml'
    ctx = lake.open_context(config, root / 'kdb')
    try:
        initial = set(PAPERS) - {HELD_OUT_PAPER}
        rows = ctx.lake.con.execute('SELECT arxiv_id, version, media FROM papers').fetchall()
        actual = {pid for pid, _, _ in rows}
        wrong = [pid for pid, version, digest in rows if pid not in PAPERS or (version, digest) != (PAPERS[pid]['version'], PAPERS[pid]['sha256'])]
        # Read stored instance evidence rather than interpreting "paper registered" as scientific coverage.
        evidence = {}
        for table in ('models', 'datasets', 'trained_on', 'results'):
            counts = ctx.lake.con.execute(f"SELECT json_extract_string(ref.value, '$.sha256'), count(DISTINCT iri) FROM {table}, json_each(evidence) ref GROUP BY 1").fetchall()
            evidence[table] = dict(counts)
        per_paper = {pid: {table: int(counts.get(PAPERS[pid]['sha256'], 0)) for table, counts in evidence.items()} for pid in sorted(initial)}
        report = {'coverage': coverage(ctx), 'snapshot': ctx.lake.snapshot(),
                  'registered_initial_papers': len(initial & actual), 'missing_papers': sorted(initial - actual),
                  'unexpected_papers': sorted(actual - initial), 'wrong_paper_versions': wrong,
                  'papers_without_instance_evidence': [pid for pid, counts in per_paper.items() if not any(counts.values())],
                  'papers_without_results': [pid for pid, counts in per_paper.items() if not counts['results']],
                  'per_paper': per_paper}
        print('\n=== LIVE SUBMISSION 1 COVERAGE ===', flush=True)
        print(json.dumps({k:v for k,v in report.items() if k != 'per_paper'}, indent=2), flush=True)
        return report
    finally:
        ctx.lake.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--context-only', action='store_true', help='Reuse all available extraction caches, without scheduling another extraction pass')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    from kdbagent import lake
    from kdbagent.library import HELD_OUT_PAPER, PAPERS
    from kdb_tools.actions.objects import read_row
    from kdbagent.batch import atomic_json
    from datetime import datetime, timezone
    from tempfile import mkdtemp
    cfg = lake.lake_config(root / 'kdb.toml')
    ctx = lake.open_context(root / 'kdb.toml', root / 'kdb')
    try:
        if read_row(ctx, 'papers', ctx.iri_base + 'papers/' + HELD_OUT_PAPER):
            raise ValueError('Held-out paper is already registered. Do not rebuild Submission 1 over Submission 2.')
    finally:
        ctx.lake.close()
    os.environ.setdefault('CORTEX_PDF_PARSER', 'docling')
    os.environ.setdefault('CORTEX_SEMANTIC_OUTPUT', 'prompted')
    os.environ.setdefault('CORTEX_CHUNK_CACHE', '1')
    os.environ.setdefault('CORTEX_RECOVER_PARTIAL', '1')
    os.environ.setdefault('CORTEX_RETRY_FAILED_CHUNKS', '1')
    os.environ.setdefault('CORTEX_CHUNK_REQUEST_LIMIT', '5')
    if not os.environ.get('OPENROUTER_API_KEY'):
        os.environ['OPENROUTER_API_KEY'] = getpass.getpass('OpenRouter key: ').strip()
    if not os.environ['OPENROUTER_API_KEY']:
        raise ValueError('OpenRouter key is required')
    base = Path(cfg.catalog).resolve().parent / 'reprocessing'
    base.mkdir(parents=True, exist_ok=True)
    destination = Path(mkdtemp(prefix='complete-library-', dir=base)) / 'report.json'
    report = {'status':'running','ingestion_exit':None,'context_exit':None,'validation':{}}
    atomic_json(destination, report)
    try:
        if not args.context_only:
            # The existing refresh checkpoint preserves the original ingestion checkpoint,
            # resumes after interruption, and revalidates existing cached facts.
            code = run(root, root / 'scripts/openrouter.py', 'ingest-library', '--refresh', '--pages-per-chunk', '1')
            report['ingestion_exit'] = code
            atomic_json(destination, report)
            if code == 130 or code < 0:
                return 130
            # If the existing runner stopped for a fatal error, don't report a successful library.
            # Still recover cached evidence from the registered papers unless the key/transport failed.
            checkpoint = Path(cfg.catalog).resolve().parent / 'coverage-checkpoint.json'
            if code and checkpoint.is_file():
                state = json.loads(checkpoint.read_text())
                fatal = [r.get('reason','') or '' for r in state.get('papers',{}).values() if r.get('status') == 'failed' and not r.get('report')]
                if any(any(token in reason.casefold() for token in ('401', '402', '403', '429', 'quota', 'credit', 'api key', 'connection', 'rate limit', 'timeout')) for reason in fatal):
                    raise RuntimeError('OpenRouter or connection failure; previous progress is retained. See the ingestion checkpoint.')
        report['context_exit'] = run(root, '-m', 'kdbagent.context_resolution', '--model-calls', '--new-terms')
        atomic_json(destination, report)
        if report['context_exit'] == 130 or report['context_exit'] < 0:
            return 130
        for cmd in ('okf-validate', 'okf-ground'):
            executable = Path(sys.executable).parent / cmd
            print('\n>>> ' + cmd + ' kdb', flush=True)
            result = subprocess.run([str(executable), 'kdb'], cwd=root, check=False)
            report['validation'][cmd] = result.returncode
        report.update(summarize(root))
        incomplete = (report['missing_papers'] or report['unexpected_papers'] or report['wrong_paper_versions'] or
                      report['papers_without_instance_evidence'] or not report['coverage']['results'] or
                      any(report['validation'].values()) or report['ingestion_exit'] or report['context_exit'])
        # A valid, complete library still needs scientific review and the demo/export.
        report['status'] = 'review_required' if incomplete else 'structural_checks_passed'
        atomic_json(destination, report)
        print('Completion report:', destination, flush=True)
        return int(bool(incomplete))
    except BaseException as exc:
        report.update(status='interrupted', reason=str(exc))
        atomic_json(destination, report)
        print('Partial completion report:', destination, flush=True)
        raise


if __name__ == '__main__':
    raise SystemExit(main())
