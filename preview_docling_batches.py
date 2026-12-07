"""Print the actual initial ingestion chunk plan using the existing local layout."""
import argparse
from collections import Counter
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--paper', required=True)
    parser.add_argument('--context', type=int, default=32768)
    args = parser.parse_args()
    os.environ['CORTEX_PDF_PARSER'] = 'docling'
    from kdb_tools import guard
    from kdbagent.chunking import iter_pdf_chunks, GroupedChunk, ChunkingFailure
    from kdbagent.docling_layout import prepare_layout, source_hash, layout_path
    from kdbagent.ingest import get_prompt_budget
    from kdbagent.library import PAPERS, HELD_OUT_PAPER
    from kdbagent.resolution import TermResolver
    if args.paper not in PAPERS or args.paper == HELD_OUT_PAPER:
        parser.error('Select an initial-library paper')
    root = Path.cwd() / 'kdb'
    pdf = root / 'papers' / f'{args.paper}.pdf'
    if source_hash(pdf) != PAPERS[args.paper]['sha256']:
        raise SystemExit('Wrong assigned PDF version')
    path = layout_path(pdf)
    if path is None or not path.is_file():
        raise SystemExit('Run the local docling_layout command for this paper first.')
    prepare_layout(pdf)  # cached only; no agent constructed
    budget = get_prompt_budget(args.context)
    vocab = 'Seed ontology labels by category:\n' + TermResolver(root).prompt_vocabulary() + '\n\n'
    source_budget = budget - guard.estimate(vocab) - min(500, budget // 8) - 16
    counts = Counter()
    tables = Counter()
    for chunk, prompt in iter_pdf_chunks(pdf, source_budget, pages_per_chunk=1,
                                        scientific=True, continue_on_prompt_too_long=True):
        if isinstance(chunk, ChunkingFailure):
            counts['preflight failures'] += 1
            print('Preflight failure:', chunk.pages, chunk.error)
        elif isinstance(chunk, GroupedChunk) and chunk.table_only:
            counts['table chunks'] += 1
            tables[chunk.primary_page] += 1
        else:
            counts['prose chunks'] += 1
    print('Paper:', args.paper)
    print('Cell budget:', os.environ.get('CORTEX_TABLE_CELL_LIMIT', '32'))
    print('Total planned chunks:', sum(counts.values()))
    print('Breakdown:', dict(counts))
    print('Table chunks by page:', dict(sorted(tables.items())))
    print('No model requests or lake writes. This counts chunks, not successful results.')

if __name__ == '__main__':
    main()
