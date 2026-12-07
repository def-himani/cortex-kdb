"""Offline, source-grounded recovery of cached scientific facts.

Uses only assigned, already registered PDFs, historical validated extraction caches,
existing ontology and the official SeedOntology and writer actions. No model is
constructed, no network request, no raw database write, no cache/checkpoint deletion.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import os
from pathlib import Path
import re
from tempfile import mkdtemp
import unicodedata

# Required to retain appended Docling grid indices when re-grounding cached facts.
os.environ.setdefault('CORTEX_PDF_PARSER', 'docling')

from kdb_tools import ground, validate
from kdb_tools.actions.objects import read_row
from kdb_tools.media import sha256_of
from . import ingest, lake
from .chunk_cache import atomic_json
from .context_resolution import (
    Assertion, FIELD_PREFIXES, deduplicate_for_repair, deterministic_training_repair,
    exact_phrase, propose_term,
)
from .evidence import locate_quote_evidence
from .library import PAPERS, HELD_OUT_PAPER
from .reprocess import coverage, read_saved_facts
from .resolution import TermResolver, ResolutionError, normalize_name
from .writer import RowWriter, fact_evidence, fact_key, prepare_extracted_rows

# This is a restrictive gate for explicit task labels, not a dictionary that
# assigns scientific conditions to experiments. Generic task counts are excluded.
ACTION = re.compile(r'^(?:pick(?:ing)?|place|placing|move|moving|open(?:ing)?|close|closing|push(?:ing)?|pull(?:ing)?|grasp(?:ing)?|stack(?:ing)?|insert(?:ing)?|put(?:ting)?|lift(?:ing)?|pour(?:ing)?|press(?:ing)?|turn(?:ing)?|fold(?:ing)?|wipe|wiping|slide|sliding|reach(?:ing)?|sort(?:ing)?|navigate|navigating)\s+\S', re.I)
GENERIC = {'unknown', 'unspecified', 'none', 'n/a', 'all', 'overall', 'seen', 'unseen', 'simulation', 'robot', 'task', 'tasks', 'benchmark', 'suite', 'single task', 'multiple tasks', 'manipulation', 'robot manipulation'}


def spelling(value):
    """Only whitespace/hyphen/underscore variants, not broad fuzzy normalization."""
    return re.sub(r'[\s_‐‑‒–—-]+', '', unicodedata.normalize('NFKC', value).casefold())


def appears(value, quote):
    # Preserve word boundaries; only separator placement may differ.
    chars = re.sub(r'[\s_‐‑‒–—-]+', '', unicodedata.normalize('NFKC', value).casefold())
    if len(chars) < 5 or not chars.isalnum():
        return False
    pattern = r'(?<!\w)' + r'[\s_‐‑‒–—-]*'.join(map(re.escape, chars)) + r'(?!\w)'
    return re.search(pattern, unicodedata.normalize('NFKC', quote).casefold()) is not None


def spelling_repairs(ctx, facts):
    """Match a cited variant to ONE already established dataset, never create a merge.

    Names with changed letters, digits, punctuation other than separators, and any
    cross-table collision are left alone. Existing identities are not renamed.
    """
    known = defaultdict(dict)
    other = set()
    for table in ('models', 'datasets'):
        for iri, title, aliases in ctx.lake.con.execute(f'SELECT iri, title, aliases FROM {table}').fetchall():
            for name in [title, *(aliases or [])]:
                if not isinstance(name, str):
                    continue
                if table == 'datasets':
                    known[spelling(name)][iri] = title
                else:
                    other.add(spelling(name))
    for (title,) in ctx.lake.con.execute('SELECT title FROM papers').fetchall():
        if isinstance(title, str):
            other.add(spelling(title))
    repaired, decisions = [], []
    for f in facts:
        if f.kind not in ('dataset', 'training'):
            repaired.append(f)
            continue
        name = f.entity if f.kind == 'dataset' else f.dataset
        key = spelling(name)
        matches = known.get(key, {})
        if len(matches) != 1 or key in other or not appears(name, f.quote):
            repaired.append(f)
            continue
        iri, title = next(iter(matches.items()))
        if normalize_name(name) == normalize_name(title):
            repaired.append(f)
            continue
        # Adding the known exact title as an alias lets the existing writer keep
        # the original source spelling AND resolve the old identity. For a link,
        # use the established title; the original source quotation stays untouched.
        if f.kind == 'dataset':
            updated = f.model_copy(update={'aliases': list(dict.fromkeys([*f.aliases, title]))})
            if updated == f:
                repaired.append(f)
                continue
        else:
            updated = f.model_copy(update={'dataset': title})
        decisions.append({'kind': f.kind, 'page': f.page, 'printed_name': name,
                          'existing_title': title, 'existing_iri': iri, 'quote': f.quote})
        repaired.append(updated)
    return repaired, decisions


def source_candidates(fact):
    """Only the fact's own validated evidence, not arbitrary pages in the paper."""
    candidates = []
    if fact.kind == 'table_result':
        candidates.append((fact.page, fact.header, 'header'))
        candidates.extend((fact.page, c.text, 'cell') for c in fact.context_cells)
    elif getattr(fact, 'quote', None):
        candidates.append((fact.page, fact.quote, 'prose'))
    candidates.extend((q.page, q.quote, 'protocol') for q in fact.condition_evidence)
    return list(dict.fromkeys(candidates))


def already_resolved(resolver, field, label):
    if not label:
        return None
    try:
        return resolver.resolve(label, *FIELD_PREFIXES[field])
    except ResolutionError as exc:
        # Never add a term when an existing label is ambiguous.
        if not str(exc).startswith('Unknown ontology term:'):
            raise
        return None


def task_assertion(paper, f, label):
    """Require a specific action label explicitly printed in its own evidence.

    A table context cell must contain the label as its entire text; a prose
    quotation must actually identify a task. No guessed names or inferred robots.
    """
    if not label or normalize_name(label) in GENERIC or not ACTION.match(label.strip()):
        return None
    if len(label) > 100 or re.search(r'\d\s*(?:tasks?|trials?|episodes?)\b', label, re.I):
        return None
    for page, quote, kind in source_candidates(f):
        if not quote or not exact_phrase(label, quote):
            continue
        if kind in ('header', 'cell'):
            # Reconstructed composite headers may not be a contiguous quotation.
            # A longer explicit protocol quote can establish the same term instead.
            if normalize_name(label) != normalize_name(quote):
                continue
        elif not re.search(r'\b(?:tasks?|manipulation|evaluat(?:e|es|ed|ion|ing)|perform(?:s|ed|ing)?)\b', quote, re.I):
            continue
        try:
            locate_quote_evidence(paper.pdf, paper.sha256, page, quote)
        except ValueError:
            continue
        return Assertion(field='task', value=label, page=page, quote=quote, new_term=True)
    return None


def recover_terms(ctx, paper, facts):
    """Seed only missing, explicitly grounded named robotics tasks.

    Deliberately do NOT auto-create benchmark/suite/embodiment terms from a bare
    model-generated label: their protocol identity and hierarchy require evidence.
    """
    by_label = defaultdict(list)
    for f in facts:
        if f.kind in ('result', 'table_result') and f.task:
            by_label[normalize_name(f.task)].append(f)
    seeded, unresolved = [], []
    for _, group in sorted(by_label.items()):
        label = group[0].task
        resolver = TermResolver(ctx.root)
        try:
            if already_resolved(resolver, 'task', label):
                continue
            assertion = None
            for f in group:
                try:
                    # Recheck physical cell, primary quote, attribution and protocol
                    # citations before any new ontology term can be created.
                    fact_evidence(paper, f)
                    assertion = task_assertion(paper, f, label)
                except ValueError:
                    continue
                if assertion:
                    break
            if not assertion:
                raise ResolutionError('No exact source-backed specific task label in the fact evidence')
            iri = propose_term(ctx, paper, assertion)
            seeded.append({'field': 'task', 'label': label, 'iri': iri,
                           'page': assertion.page, 'quote': assertion.quote,
                           'cached_facts_with_label': len(group)})
            print(f'  Grounded ontology task: {label} ({len(group)} cached facts)', flush=True)
        except (ValueError, OSError) as exc:
            unresolved.append({'field': 'task', 'label': label, 'reason': str(exc), 'facts': len(group)})
    return seeded, unresolved


def run(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--paper', action='append', help='Restrict to specific already registered initial-library papers')
    args = parser.parse_args(argv)
    chosen = set(args.paper or [])
    if chosen - (set(PAPERS) - {HELD_OUT_PAPER}):
        parser.error('Only initial-library paper IDs are allowed')
    toml = lake.find_config()
    root = toml.resolve().parent / 'kdb'
    cfg = lake.lake_config(toml)
    parent = Path(cfg.catalog).resolve().parent
    cache = parent / 'chunk-cache'
    if not Path(cfg.catalog).is_file() or not cache.is_dir():
        raise ValueError('Existing lake and cached extractions are required')
    report_dir = parent / 'reprocessing'
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = Path(mkdtemp(prefix='offline-resolution-', dir=report_dir)) / 'report.json'
    report = {'status': 'running', 'new_model_requests': 0, 'papers': {}}
    ctx = lake.open_context(toml, root, model=None)
    try:
        report['before'] = coverage(ctx)
        report['snapshot_before'] = ctx.lake.snapshot()
        print('Live coverage before:', report['before'], flush=True)
        atomic_json(report_path, report)
        for paper_id, assigned in sorted(PAPERS.items()):
            if paper_id == HELD_OUT_PAPER or (chosen and paper_id not in chosen):
                continue
            row = read_row(ctx, 'papers', ctx.iri_base + 'papers/' + paper_id)
            if not row:
                continue
            rec = {'status': 'running'}
            report['papers'][paper_id] = rec
            try:
                pdf = root / 'papers' / f'{paper_id}.pdf'
                # Identity verification happens BEFORE any reading or writing.
                source_hash = sha256_of(pdf.read_bytes())
                if source_hash != assigned['sha256'] or row.get('media') != source_hash:
                    raise ValueError('Assigned and registered source hashes do not match')
                if not (cache / source_hash).is_dir():
                    raise ValueError('No existing extraction cache')
                source_hash, raw, cache_report = read_saved_facts(pdf, cache)
                if not raw:
                    raise ValueError('No independently grounded cached facts')
                paper = ingest.Paper(pdf, source_hash, row.get('version'))
                facts = deduplicate_for_repair(raw)
                print(f'{paper_id}: {len(facts)} cached facts', flush=True)
                rec['cached_facts'] = len(facts)
                rec['cache_rejections'] = cache_report['rejected']
                rec['missing_complete_cache_pages'] = cache_report['missing_complete_cache_pages']
                rec['seeded_terms'], rec['unresolved_terms'] = recover_terms(ctx, paper, facts)
                facts, rec['dataset_spelling_repairs'] = spelling_repairs(ctx, facts)
                facts = deduplicate_for_repair(facts)
                resolver = TermResolver(ctx.root)
                keys = Counter(fact_key(f) for f in facts)
                decisions = []
                for f in facts:
                    if keys[fact_key(f)] != 1:
                        continue
                    decision = deterministic_training_repair(f, resolver)
                    if decision:
                        decisions.append(decision)
                # Check each proposed resolution separately through the existing
                # writer before passing it to the actual preparation step.
                reviewer = RowWriter(ctx, paper)
                reviewer.facts = list(facts)
                accepted = []
                rec['rejected_context_repairs'] = []
                for decision in decisions:
                    try:
                        reviewer.apply_context_resolutions([decision])
                        accepted.append(decision)
                    except (ValueError, OSError) as exc:
                        rec['rejected_context_repairs'].append({'decision': decision, 'reason': str(exc)})
                writer = prepare_extracted_rows(ctx, paper, facts, context_resolutions=accepted)
                rec['context_repairs'] = writer.applied_context_resolutions
                rec['skipped'] = writer.skipped
                rec['skip_reasons'] = dict(Counter(item['reason'] for item in writer.skipped))
                rec['prepared_results'] = len(writer.rows['results'])
                rec['prepared_training_links'] = len(writer.rows['trained_on'])
                rec['status'] = 'applying'
                atomic_json(report_path, report)
                written = writer.submit()
                checked = ingest.check(ctx, written.touched)
                rec.update(status='applied' if not checked.errors else 'validation_failed',
                           row_changes=len(written), validation_errors=[str(x) for x in checked.errors])
                print(f'  {len(rec["seeded_terms"])} grounded terms; {len(rec["dataset_spelling_repairs"])} spelling repairs; '
                      f'{rec["prepared_results"]} prepared results; {len(written)} row changes; '
                      f'{len(checked.errors)} validation errors', flush=True)
                for reason, count in Counter(item['reason'] for item in writer.skipped).most_common(5):
                    print(f'  Still unresolved ({count}): {reason}', flush=True)
                if checked.errors:
                    atomic_json(report_path, report)
                    break
            except (ValueError, OSError) as exc:
                rec.update(status='unavailable', reason=str(exc))
                print(f'  {paper_id}: {exc}', flush=True)
            atomic_json(report_path, report)
        report['after'] = coverage(ctx)
        report['delta'] = {k: v - report['before'][k] for k, v in report['after'].items()}
        findings = [item for check in (validate.validate(ctx.root, lake=ctx.lake),
                    ground.ground(ctx.root, lake=ctx.lake, store=ctx.store)) for item in check.findings]
        report['validation_errors'] = [str(item) for item in findings if item.level == 'error']
        report['validation_warnings'] = [str(item) for item in findings if item.level != 'error']
        report['snapshot_after'] = ctx.lake.snapshot()
        report['status'] = 'finished'
        atomic_json(report_path, report)
        print('Live coverage after:', report['after'])
        print('Coverage delta:', report['delta'])
        print('New model requests: 0')
        print('Validation errors:', len(report['validation_errors']))
        print('Report:', report_path)
        return int(bool(report['validation_errors']) or not report['papers'] or any(r['status'] != 'applied' for r in report['papers'].values()))
    except BaseException as exc:
        report.update(status='interrupted', reason=str(exc))
        atomic_json(report_path, report)
        print('Report:', report_path, flush=True)
        raise
    finally:
        ctx.lake.close()


if __name__ == '__main__':
    raise SystemExit(run())
