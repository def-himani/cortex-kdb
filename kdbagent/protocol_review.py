"""Review cached table protocols locally; use official typed writer and ontology actions.

No model, network, cache mutation, checkpoint edits, or source PDF modifications.
Human approval is required for scientific context and new ontology terms.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
from tempfile import mkdtemp

os.environ.setdefault('CORTEX_PDF_PARSER', 'docling')

import pdfplumber
from kdb_tools.actions.objects import read_row
from kdb_tools.media import sha256_of
from kdb_tools.locate import find_quote
from kdb_tools import ground, validate
from . import ingest, lake
from .chunk_cache import atomic_json, digest
from .context_resolution import Assertion, FIELD_PREFIXES, exact_phrase, propose_term
from .library import PAPERS, HELD_OUT_PAPER
from .reprocess import coverage, read_saved_facts
from .resolution import TermResolver, ResolutionError
from .tables import detect_tables, TableResultFact
from .writer import fact_evidence, prepare_extracted_rows, resolve_conditions

FIELDS = ('task', 'benchmark', 'suite', 'embodiment')


def physical_key(f):
    return (f.page, f.table, f.row, f.column)


def protocol_key(f):
    # Distinct columns/row headers can have distinct conditions despite identical
    # displayed labels. Never apply one decision across different physical columns.
    transposed = (f.model_row or f.row) < f.row
    axis = f.row if transposed else f.column
    context = tuple((c.row, c.column, c.text) for c in f.context_cells)
    return (f.page, f.table, transposed, axis, f.header_row,
            f.header_column if transposed else f.column, f.header, f.metric,
            f.task, f.benchmark, f.suite, f.embodiment, f.perturbation, context)


def select_cached(facts, report, page):
    """Select report entries only when the exact measurement also exists in a verified cache."""
    by_cell = defaultdict(dict)
    for f in facts:
        if isinstance(f, TableResultFact):
            by_cell[physical_key(f)][digest(f.model_dump(mode='json'))] = f
    chosen = {}
    conflicts = set()
    for entry in report['skipped']:
        if entry['kind'] != 'table_result' or (page and entry['page'] != page):
            continue
        f = TableResultFact.model_validate(entry['fact'])
        key = physical_key(f)
        cached = by_cell.get(key, {}).get(digest(f.model_dump(mode='json')))
        if cached is None:
            print(f'  Not an exact verified cache match: {key}; skipping')
            continue
        if key in chosen and chosen[key] != cached:
            conflicts.add(key)
        chosen[key] = cached
    for key in conflicts:
        print(f'  Conflicting cached interpretations at {key}; skipping')
        chosen.pop(key, None)
    groups = defaultdict(list)
    for f in chosen.values():
        groups[protocol_key(f)].append(f)
    return sorted(groups.values(), key=lambda g: physical_key(g[0]))


class LocalEvidence:
    """Find uniquely grounded source phrases locally, including longer spans around repeated labels."""
    def __init__(self, doc, pdf, source_hash):
        self.doc = doc
        self.pdf = pdf
        self.source_hash = source_hash
        self.lines = [(page.page_number, [' '.join(x.split()) for x in
                       (page.extract_text() or '').splitlines() if x.strip()]) for page in doc.pages]
        self.verified = {}

    def verify(self, page, quote):
        key = (page, quote)
        if key not in self.verified:
            try:
                self.verified[key] = (1 <= page <= len(self.doc.pages) and
                                      len(find_quote(self.doc.pages[page-1], quote)) == 1)
            except ValueError:
                self.verified[key] = None
        return self.verified[key]

    def choices(self, labels, primary, cached_quotes, limit=8):
        # Search full local text for literal labels. A match alone is not proof
        # of experimental applicability; the human must confirm that relationship.
        labels = [x for x in labels if x and len(x) >= 3]
        if not labels:
            return []
        matches = set()
        def match(q):
            return any(exact_phrase(label, q) for label in labels)
        for page, quote in cached_quotes:
            if quote and len(quote) <= 1200 and match(quote):
                matches.add((page, ' '.join(quote.split())))
        for page, lines in self.lines:
            for i in range(len(lines)):
                # A single repeated header may be ambiguous; longer surrounding
                # text can identify an exact occurrence without inventing text.
                for start, end in ((i,i+1), (i,i+2), (max(0,i-1),i+1), (max(0,i-1),i+2)):
                    quote = ' '.join(lines[start:end])
                    if 8 <= len(quote) <= 600 and match(quote):
                        matches.add((page, quote))
        ranked = sorted(matches, key=lambda x: (abs(x[0]-primary), -min(len(x[1]), 230), x[0], x[1]))
        out = []
        for page, quote in ranked:
            if self.verify(page, quote):
                out.append((page, quote))
                if len(out) >= limit:
                    break
        return out


def known_labels(resolver, field, iri):
    return sorted({resolver.label(iri), *(label for label, iris in resolver.index.items() if iri in iris)}, key=lambda x: (-len(x), x))


def resolve_choice(resolver, field, value, benchmark=None):
    if field == 'suite' and benchmark:
        suite = resolver.resolve_suite(value, benchmark, *FIELD_PREFIXES[field])
        if suite:
            return suite
        candidate = resolver.resolve(value, *FIELD_PREFIXES[field])
        if candidate and not resolver.is_narrower(candidate, benchmark):
            raise ResolutionError('Suite is not narrower than the chosen benchmark')
        return candidate
    return resolver.resolve(value, *FIELD_PREFIXES[field])


def evidence_prompt(evidence, labels, page, cached_quotes):
    options = evidence.choices(labels, page, cached_quotes)
    for i, (p, q) in enumerate(options, 1):
        print(f'  [{i}] p{p}: {q}')
    print('  [m] enter a verbatim source quote and page; [s] skip this protocol')
    while True:
        choice = input('Evidence (choose only if it applies to this exact experiment): ').strip()
        if choice == 's':
            return None
        if choice.isdigit() and 1 <= int(choice) <= len(options):
            return options[int(choice)-1]
        if choice == 'm':
            try:
                p = int(input('PDF page: '))
                q = input('Exact source quote: ').strip()
                if evidence.verify(p, q) and any(exact_phrase(x, q) for x in labels):
                    return p,q
                print('Quote must be uniquely grounded and contain a chosen term or its verified alias.')
            except ValueError:
                print('Invalid page or quote.')
        else:
            print('Select a listed option, m, or s.')


def print_grid(doc, f):
    page = doc.pages[f.page-1]
    tables = detect_tables(page)
    grid = tables[f.table-1].extract()
    print(f'\nPhysical table {f.table}, PDF page {f.page}:')
    for row, cells in enumerate(grid, 1):
        print(f'R{row}: ' + ' | '.join(f'C{col}={str(text or "").replace(chr(10), " ")}' for col,text in enumerate(cells,1) if text))


def choose_field(ctx, paper, evidence, f, field, default, benchmark, cached_quotes):
    while True:
        resolver = TermResolver(ctx.root)
        print(f'\n{field.upper()} (cached: {getattr(f,field)!r})')
        if default:
            print(f'  Previous approved value: {default}')
        print('  Enter an existing ontology label/IRI, ? to search labels, + to propose a literal new term, or s to skip.')
        name = input('Value: ').strip()
        if name == 's':
            return None
        if name == '?' or name.startswith('? '):
            filter_text = name[1:].strip().casefold()
            candidates = resolver.within(*FIELD_PREFIXES[field])
            if field == 'suite' and benchmark:
                candidates = {i for i in candidates if resolver.is_narrower(i, benchmark)}
            for iri in sorted(candidates,key=resolver.label):
                if not filter_text or filter_text in resolver.label(iri).casefold():
                    print(f'  {resolver.label(iri)} | {iri}')
            continue
        if not name:
            name = default or getattr(f,field,None)
            if not name:
                print('No default. Choose a supported value or skip.')
                continue
        new = name == '+' or name.startswith('+ ')
        if new:
            name = name[1:].strip() or input('Literal printed term: ').strip()
        try:
            iri = resolve_choice(resolver, field, name, benchmark)
        except ResolutionError as exc:
            if not new or not str(exc).startswith('Unknown ontology term:'):
                print(exc)
                continue
            iri = None
        if iri:
            labels = known_labels(resolver,field,iri)
        else:
            if not new or not name or field == 'suite' and not benchmark:
                print('An explicit name and a known benchmark parent are required.')
                continue
            labels = [name]
        selected = evidence_prompt(evidence, labels, f.page, cached_quotes)
        if not selected:
            return None
        page, quote = selected
        if not iri and field == 'suite':
            parent_labels = known_labels(resolver,'benchmark',benchmark)
            if not any(exact_phrase(x,quote) for x in parent_labels):
                print('A new suite citation must also explicitly identify its benchmark. Choose another quote.')
                continue
        if not iri and not exact_phrase(name,quote):
            print('New term must appear literally in the source citation.')
            continue
        if input(f'Confirm that {name!r} applies to EVERY measurement in this group [y/N]: ').strip().lower() != 'y':
            continue
        return {'field':field,'value':iri or name,'page':page,'quote':quote,'new_term':not bool(iri)}


def run(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--report',type=Path,required=True)
    ap.add_argument('--paper',required=True)
    ap.add_argument('--page',type=int)
    args = ap.parse_args(argv)
    if args.paper not in PAPERS or args.paper == HELD_OUT_PAPER:
        ap.error('Only registered initial-library papers are permitted')
    data = json.loads(args.report.read_text())
    paper_report = data['papers'][args.paper]
    toml = lake.find_config()
    root = toml.resolve().parent/'kdb'
    cfg = lake.lake_config(toml)
    parent = Path(cfg.catalog).resolve().parent
    if not Path(cfg.catalog).is_file():
        raise ValueError('Existing catalog required')
    ctx = lake.open_context(toml,root,model=None)
    try:
        row = read_row(ctx,'papers',ctx.iri_base+'papers/'+args.paper)
        pdf = root/'papers'/f'{args.paper}.pdf'
        source_hash = sha256_of(pdf.read_bytes())
        if not row or row.get('media') != source_hash or PAPERS[args.paper]['sha256'] != source_hash:
            raise ValueError('Assigned and registered PDF hashes must match')
        paper = ingest.Paper(pdf,source_hash,row.get('version'))
        _, facts, _ = read_saved_facts(pdf,parent/'chunk-cache')
        groups = select_cached(facts,paper_report,args.page)
        print(f'{len(groups)} distinct physical protocol groups; {sum(map(len,groups))} verified cached measurements.')
        print('No model requests. No writes unless a complete, source-verified protocol is explicitly approved.')
        cached_quotes = [(f.page,f.quote) for f in facts if getattr(f,'quote',None)]
        cached_quotes.extend((q.page,q.quote) for f in facts for q in getattr(f,'condition_evidence',[]))
        destination = parent/'reprocessing'
        destination.mkdir(parents=True,exist_ok=True)
        report_path = Path(mkdtemp(prefix='protocol-review-',dir=destination))/'report.json'
        report = {'paper':args.paper,'new_model_requests':0,'before':coverage(ctx),'groups':[],'status':'reviewing'}
        atomic_json(report_path,report)
        previous = {}
        with pdfplumber.open(pdf) as doc:
            evidence = LocalEvidence(doc,pdf,source_hash)
            for number,group in enumerate(groups,1):
                f = group[0]
                print_grid(doc,f)
                print(f'\nGroup {number}/{len(groups)}: {len(group)} measurements; header {f.header!r}, metric {f.metric!r}; cells {[physical_key(x)[2:] for x in group]}')
                print('Cached context:',{k:getattr(f,k) for k in (*FIELDS,'perturbation')})
                print('Confirm that the displayed numerical cells measure actual model performance and share one experiment.')
                if input('Review group? [y/N]: ').strip().lower() != 'y':
                    continue
                # Retain only user-confirmed conditions. Explicitly review all required
                # fields, including previously resolved but unsupported assignments.
                picked = []
                benchmark = None
                for field in ('benchmark','suite','embodiment','task'):
                    resolver=TermResolver(ctx.root)
                    default=previous.get(field)
                    decision=choose_field(ctx,paper,evidence,f,field,default,benchmark,cached_quotes)
                    if not decision:
                        break
                    picked.append(decision)
                    if field=='benchmark':
                        if decision['new_term']:
                            # A suite cannot be reviewed against a hypothetical parent.
                            print('New benchmark requires explicit ontology registration before suite review; skipping group without writing.')
                            break
                        benchmark=decision['value']
                if len(picked)!=4:
                    print('Incomplete protocol; no ontology or result edits for this group.')
                    continue
                # Do not collapse distinct measurement conditions: a metric and
                # perturbation are retained only after human review of the grid.
                print(f'Metric: {f.metric!r}; perturbation: {f.perturbation!r}; original measurement text/coordinates remain unchanged.')
                if input('Confirm metric, perturbation, model attribution and shared protocol [y/N]: ').strip().lower()!='y':
                    continue
                quotes = list(dict.fromkeys((x['page'],x['quote']) for x in picked))
                # Preserve original valid quotes, but enforce the schema bound.
                if any(len(set(quotes)|{(q.page,q.quote) for q in x.condition_evidence})>6 for x in group):
                    print('Too many context quotations for the existing schema; skipping group.')
                    continue
                for x in group:
                    fact_evidence(paper,x)
                entry={'cells':[physical_key(x) for x in group],'approved':picked,'status':'approved'}
                report['groups'].append(entry)
                atomic_json(report_path,report)
                # Existing official SeedOntology contract is used, never raw markdown
                # fabrication or raw database writes. Terms are created only after
                # all required decisions and source evidence have been reviewed.
                values={}
                try:
                    for decision in picked:
                        field=decision['field']
                        value=decision['value']
                        if decision['new_term']:
                            assertion=Assertion.model_validate(decision)
                            current=TermResolver(ctx.root)
                            try:
                                existing=resolve_choice(current,field,value,values.get('benchmark'))
                            except ResolutionError as exc:
                                if not str(exc).startswith('Unknown ontology term:'):
                                    raise
                                existing=None
                            value=existing or propose_term(ctx,paper,assertion,values.get('benchmark'))
                        values[field]=value
                    repaired=[]
                    for x in group:
                        citations=list(dict.fromkeys([*((q.page,q.quote) for q in x.condition_evidence),*quotes]))
                        payload=x.model_dump(mode='json')
                        payload.update(values)
                        payload['condition_evidence']=[{'page':p,'quote':q} for p,q in citations]
                        new_fact=TableResultFact.model_validate(payload)
                        fact_evidence(paper,new_fact)
                        conditions=resolve_conditions(TermResolver(ctx.root),new_fact)
                        if not all(conditions.get(k) for k in FIELDS):
                            raise ValueError('Required conditions still unresolved')
                        repaired.append(new_fact)
                    writer=prepare_extracted_rows(ctx,paper,repaired)
                    entry['prepared_results']=len(writer.rows['results'])
                    entry['skipped']=writer.skipped
                    if entry['prepared_results']!=len(repaired):
                        raise ValueError('Not every approved measurement prepared a unique result; refusing row writes')
                    written=writer.submit()
                    checked=ingest.check(ctx,written.touched)
                    entry.update(status='applied' if not checked.errors else 'validation_failed',row_changes=len(written),validation_errors=[str(e) for e in checked.errors])
                    print(f'{entry["prepared_results"]} prepared results; {len(written)} row changes; {len(checked.errors)} validation errors')
                    if checked.errors:
                        atomic_json(report_path,report)
                        break
                    previous=values
                except (ValueError,OSError) as exc:
                    entry.update(status='unresolved',reason=str(exc))
                    print('Not fully applied:',exc)
                atomic_json(report_path,report)
        report['after']=coverage(ctx)
        report['delta']={k:report['after'][k]-v for k,v in report['before'].items()}
        findings=[x for check in (validate.validate(ctx.root,lake=ctx.lake),ground.ground(ctx.root,lake=ctx.lake,store=ctx.store)) for x in check.findings]
        report['validation_errors']=[str(x) for x in findings if x.level=='error']
        report['status']='finished'
        atomic_json(report_path,report)
        print('Coverage delta:',report['delta'])
        print('New model requests: 0')
        print('Validation errors:',len(report['validation_errors']))
        print('Report:',report_path)
        return int(bool(report['validation_errors']))
    finally:
        ctx.lake.close()


if __name__=='__main__':
    raise SystemExit(run())
