"""Install the new semantic table compilation stage into the existing Docling pipeline.

Changes source code only. Never opens the lake or runs a model. Requires the previously
installed Docling and bounded-ingestion adapters. Existing cache paths remain intact.
"""
from pathlib import Path
import os
import tempfile

MARKER = '# cortex semantic table compiler v1'


def once(s, old, new):
    if s.count(old) != 1:
        raise SystemExit('Unexpected source version; no integration edits applied. Expected current Docling batching installation.')
    return s.replace(old, new, 1)


def main():
    root=Path.cwd()
    paths=[root/'kdbagent'/name for name in ('chunking.py','ingest.py')]
    if not (root/'kdbagent/scientific_tables.py').is_file():
        raise SystemExit('Extract the complete archive into the project first.')
    original=[p.read_text() for p in paths]
    if all(MARKER in s for s in original):
        print('Semantic compiler already installed.'); return
    if any(MARKER in s for s in original) or not all('# cortex docling batching v2' in s for s in original):
        raise SystemExit('Expected the complete preceding Docling batching integration.')
    chunks, ingest=original
    chunks=once(chunks,'from .docling_layout import enabled as docling_enabled, selected_tables',
        'from .docling_layout import enabled as docling_enabled, selected_tables\nfrom .scientific_tables import compact_enabled\n'+MARKER)
    start=chunks.index('            # cortex docling batching v2')
    end=chunks.index('            while True:',start)
    previous=chunks[start:end]
    # Retain legacy grouping for historical use. In semantic mode use one
    # physical table, partitioning only if the INPUT cannot fit the context.
    chunks=chunks[:start]+'''            if active is not None and compact_enabled():
                end = len(rows)
            else:
'''+''.join('    '+line if line.strip() else line for line in previous.splitlines(keepends=True))+chunks[end:]
    chunks=once(chunks,'                end -= 1\n            for context in (prose, nearby):',
        '                end = start + max(1, (end-start)//2) if compact_enabled() else end-1\n            for context in (prose, nearby):')
    ingest=once(ingest,'from .docling_layout import enabled as docling_enabled, prepare_layout',
        'from .docling_layout import enabled as docling_enabled, prepare_layout\nfrom .scientific_tables import compact_enabled, compile_chunk\n'+MARKER)
    # New compiler only intercepts table groups. Exact historical prose cache
    # lookups, original writer, annotation and action logging stay unchanged.
    ingest=once(ingest,'    from .recovery import observed_usage, recover_saved_failure\n\n    scientific =',
        '''    from .recovery import observed_usage, recover_saved_failure

    if compact_enabled() and isinstance(chunk, GroupedChunk) and chunk.table_only:
        return compile_chunk(agent, chunk, prompt, pdf_sha256=pdf_sha256,
                             cache=cache, context=context)

    scientific =''')
    # A request-count limit alone does not control huge generations. Cap output
    # of newly requested prose chunks too. Existing compatible cache entries
    # are still independently grounded and reused as before.
    ingest=once(ingest,'            result = agent.run_sync(prompt, deps=chunk, capabilities=[RequestBudget(context)],\n                                    usage_limits=UsageLimits(request_limit=request_limit))',
        '''            if compact_enabled():
                result = agent.run_sync(prompt, deps=chunk, capabilities=[RequestBudget(context)],
                    model_settings={"max_tokens": 3072},
                    usage_limits=UsageLimits(request_limit=min(request_limit, 2), output_tokens_limit=6144))
            else:
                result = agent.run_sync(prompt, deps=chunk, capabilities=[RequestBudget(context)],
                                    usage_limits=UsageLimits(request_limit=request_limit))''')
    # Add exact evidence quotes beyond model/benchmark mentions, including
    # protocols from other extracted results. Same-page source already present.
    ingest=once(ingest,'            context_facts = [fact for fact in facts if fact.kind in {"model", "benchmark"}\n                             and fact.page != chunk.primary_page]',
        '''            context_facts = [fact for fact in facts if fact.kind in {"model", "benchmark"}
                             and fact.page != chunk.primary_page]
            if compact_enabled():
                from types import SimpleNamespace
                for fact in facts:
                    if fact.kind not in {"result", "benchmark", "dataset"}:
                        continue
                    for q in getattr(fact, "condition_evidence", []):
                        if q.page != chunk.primary_page:
                            context_facts.append(SimpleNamespace(page=q.page, quote=q.quote, entity=fact.entity))
                    if fact.kind in {"result", "dataset"} and fact.page != chunk.primary_page and getattr(fact, "quote", None):
                        context_facts.append(fact)''')
    changes=[chunks,ingest]
    # Syntax checks only, not regression tests or a live ingestion run.
    for p,s in zip(paths,changes): compile(s,str(p),'exec')
    new=root/'kdbagent/scientific_tables.py'
    compile(new.read_text(),str(new),'exec')
    backups=[p.with_suffix(p.suffix+'.before-semantic-compiler') for p in paths]
    if any(p.exists() for p in backups): raise SystemExit('Existing compiler backups found; refusing to overwrite them.')
    for p,s in zip(backups,original): p.write_text(s)
    for p,s in zip(paths,changes):
        with tempfile.NamedTemporaryFile(mode='w',encoding='utf-8',dir=p.parent,delete=False) as f:
            f.write(s); tmp=Path(f.name)
        os.replace(tmp,p)
    print('Installed semantic table compiler: protocol mapping -> local numeric cell expansion -> existing grounded writer.')
    print('One model request per table group; 3072-token output cap by default. Existing cache and database unchanged.')

if __name__=='__main__': main()
