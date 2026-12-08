"""Process all initial-library chunks before writing scientific rows.

Default: extraction and cache only. --apply-cached: replay grounded cache facts
through the existing official writer, including newly processed papers.
"""
from __future__ import annotations
import argparse
from collections import Counter
import getpass
import json
import os
from pathlib import Path
import sys
from tempfile import mkdtemp
import traceback
from urllib.request import Request, urlopen


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--paper', action='append', help='Restrict to assigned initial-library IDs; repeatable')
    p.add_argument('--apply-cached', action='store_true', help='Replay saved facts only, without model calls')
    args = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    os.environ.setdefault('CORTEX_PDF_PARSER', 'docling')
    os.environ.setdefault('CORTEX_SEMANTIC_OUTPUT', 'prompted')
    os.environ['CORTEX_CHUNK_CACHE'] = '1'
    os.environ['CORTEX_RECOVER_PARTIAL'] = '1'
    os.environ['CORTEX_RETRY_FAILED_CHUNKS'] = '1'
    os.environ.setdefault('CORTEX_CHUNK_REQUEST_LIMIT', '5')
    from kdbagent import ingest, lake
    from kdbagent.library import PAPERS, HELD_OUT_PAPER, paper_origin
    from kdbagent.chunk_cache import atomic_json
    from kdbagent.reprocess import read_saved_facts, coverage
    from kdbagent.writer import prepare_extracted_rows
    from kdb_tools import config, ground, validate
    from kdb_tools.actions.objects import read_row
    from kdb_tools.media import sha256_of
    initial = set(PAPERS) - {HELD_OUT_PAPER}
    chosen = set(args.paper or initial)
    if not chosen <= initial:
        p.error('Only assigned Submission 1 papers are allowed')
    toml, bundle = root/'kdb.toml', root/'kdb'
    cfg = lake.lake_config(toml)
    report_dir = Path(cfg.catalog).resolve().parent/'reprocessing'
    report_dir.mkdir(parents=True, exist_ok=True)
    destination = Path(mkdtemp(prefix='apply-cached-' if args.apply_cached else 'chunk-first-', dir=report_dir))/'report.json'
    report = {'stage': 'cached-writer' if args.apply_cached else 'extraction-only',
              'status':'running', 'papers':{}, 'requested_papers':sorted(chosen)}
    ctx = None
    agent = None
    try:
        # Use the existing key policy, with no additional credit ceiling.
        if not args.apply_cached:
            from openrouter import check_budget
            key = os.environ.get('OPENROUTER_API_KEY') or getpass.getpass('OpenRouter key: ').strip()
            if not key:
                raise ValueError('OpenRouter key is required')
            os.environ['OPENROUTER_API_KEY'] = key
            model_cfg = config.load(root/'models/openrouter.toml')
            if str(model_cfg.base_url).rstrip('/') != 'https://openrouter.ai/api/v1':
                raise ValueError('Expected the existing OpenRouter model profile')
            req = Request('https://openrouter.ai/api/v1/key', headers={'Authorization':'Bearer '+key})
            with urlopen(req, timeout=20) as response:
                check_budget(json.load(response)['data'])
        ctx = lake.open_context(toml, bundle, model=None if args.apply_cached else model_cfg.model)
        if read_row(ctx,'papers',ctx.iri_base+'papers/'+HELD_OUT_PAPER):
            raise ValueError('Held-out paper already registered; do not alter Submission 2')
        report['snapshot_before'] = ctx.lake.snapshot()
        report['coverage_before'] = coverage(ctx)
        # Start with the 12 currently missing papers rather than redoing the first failure.
        registered = {row[0] for row in ctx.lake.con.execute('SELECT arxiv_id FROM papers').fetchall()}
        order = sorted(chosen, key=lambda pid:(pid in registered,pid))
        atomic_json(destination, report)
        if not args.apply_cached:
            agent = ingest.make_agent(config.model_from(model_cfg), bundle, config.settings_from(model_cfg), ctx)
        for n, pid in enumerate(order,1):
            print(f'\n=== {n}/{len(order)} {pid} ===', flush=True)
            rec = report['papers'][pid] = {'status':'running'}
            atomic_json(destination,report)
            try:
                pdf = bundle/'papers'/f'{pid}.pdf'
                digest = sha256_of(pdf.read_bytes())
                if digest != PAPERS[pid]['sha256']:
                    raise ValueError('Assigned PDF hash mismatch')
                if args.apply_cached:
                    source_hash, facts, cache_report = read_saved_facts(pdf, root/'lake'/'chunk-cache')
                    if source_hash != digest or not facts:
                        raise ValueError('No independently grounded cache facts for this assigned PDF')
                    # Normal registration and writer actions, not raw SQL writes.
                    paper = ingest.register(ctx,pdf,paper_origin(pid))
                    writer = prepare_extracted_rows(ctx,paper,facts)
                    written = writer.submit()
                    checked = ingest.check(ctx,written.touched)
                    rejected = [item for item in writer.skipped if item.get('reason') != 'Benchmark facts are ontology-only in the current schema']
                    rec.update(status='review_required' if checked.errors or rejected else 'applied',
                               facts=len(facts),row_changes=len(written), skipped=writer.skipped,
                               prepared_results=len(writer.rows['results']),
                               validation_errors=[str(e) for e in checked.errors],cache_report=cache_report)
                    print(f'{pid}: {len(facts)} grounded cache facts, {len(written)} row changes, {len(writer.skipped)} skipped', flush=True)
                    if checked.errors:
                        atomic_json(destination,report)
                        break
                else:
                    done = ingest.ingest(ctx,pdf,agent,model_cfg.context,pages_per_chunk=1,
                                         origin=paper_origin(pid),extract_only=True)
                    rec.update(done.report())
                    if len(done.chunks)==0:
                        rec.update(status='review_required',reason='No chunks produced')
                    else:
                        rec['status']='review_required' if rec['requires_review'] else 'extracted'
                    import pdfplumber
                    with pdfplumber.open(pdf) as document:
                        rec['pdf_page_count'] = len(document.pages)
                    target_pages = {page for chunk in done.chunks for page in ([chunk['primary_page']] if chunk.get('primary_page') else chunk['pages'])}
                    rec['missing_target_pages'] = sorted(set(range(1, rec['pdf_page_count'] + 1)) - target_pages)
                    if rec['missing_target_pages']:
                        rec['status'] = 'review_required'
                    rec['fact_kinds']=dict(Counter(f.kind for f in done.facts))
                    rec['chunk_count']=len(done.chunks)
                    print(f'{pid}: {rec["chunk_count"]} chunks, {rec["failed_chunks"]} failed, {rec["partial_chunks"]} partial, {len(done.facts)} facts', flush=True)
            except KeyboardInterrupt:
                rec['status']='interrupted'
                raise
            except Exception as exc:
                rec.update(status='failed',reason=f'{type(exc).__name__}: {exc}',traceback=traceback.format_exc())
                print(rec['traceback'],file=sys.stderr,flush=True)
                # An account or connection failure affects every subsequent request.
                if type(exc).__name__ in {'ModelHTTPError','ModelAPIError','APIConnectionError','APITimeoutError','RateLimitError','AuthenticationError'}:
                    atomic_json(destination,report)
                    break
            finally:
                atomic_json(destination,report)
        report['coverage_after']=coverage(ctx)
        report['snapshot_after']=ctx.lake.snapshot()
        if args.apply_cached:
            findings=[f for r in (validate.validate(bundle,lake=ctx.lake),ground.ground(bundle,lake=ctx.lake,store=ctx.store)) for f in r.findings]
            report['validation_errors']=[str(f) for f in findings if f.level=='error']
        else:
            report['snapshot_unchanged']=report['snapshot_before']==report['snapshot_after']
            if not report['snapshot_unchanged']:
                raise RuntimeError('Unexpected lake changes during extraction-only stage')
        counts=Counter(rec['status'] for rec in report['papers'].values())
        counts['not_attempted']=len(chosen)-len(report['papers'])
        report['paper_status_counts']=dict(counts)
        report['chunk_totals']={k:sum(r.get(k,0) for r in report['papers'].values()) for k in ('chunk_count','failed_chunks','partial_chunks')}
        success='applied' if args.apply_cached else 'extracted'
        report['status']='finished' if counts[success]==len(chosen) and not report.get('validation_errors') else 'review_required'
        print('\n=== STAGE SUMMARY ===',flush=True)
        print(json.dumps({k:v for k,v in report.items() if k!='papers'},indent=2),flush=True)
        return int(report['status']!='finished')
    except BaseException as exc:
        report.update(status='interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed',reason=str(exc))
        raise
    finally:
        if ctx is not None:
            ctx.lake.close()
        atomic_json(destination,report)
        print('Stage report:',destination,flush=True)

if __name__=='__main__':
    raise SystemExit(main())
