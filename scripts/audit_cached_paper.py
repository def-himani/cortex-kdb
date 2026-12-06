"""Plan replay of one cached paper without inference or database writes."""
import argparse
import json
from pathlib import Path

from kdb_tools import config

from kdbagent import ingest, lake
from kdbagent.cache_audit import read_cached_paper, audit
from kdbagent.library import PAPER_VERSIONS, submission_one_papers
from kdbagent.chunk_cache import atomic_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paper", help="Unversioned Submission 1 arXiv identifier")
    parser.add_argument("--allow-partial", action="store_true", help="Audit partial recovery caches explicitly")
    args = parser.parse_args()
    root = Path("kdb").resolve()
    pdf = next((path for path in submission_one_papers(root) if path.stem == args.paper), None)
    if pdf is None:
        parser.error("Paper is not in Submission 1")
    toml = Path("kdb.toml").resolve()
    cfg = config.load(toml)
    # Agent construction only; read_cached_paper cannot call run_sync.
    agent = ingest.make_agent(config.model_from(cfg), root, config.settings_from(cfg))
    cache = ingest.make_chunk_cache(root, agent, cfg.model, cfg.context)
    digest, facts, chunks = read_cached_paper(pdf, cfg.context, cache, allow_partial=args.allow_partial)
    version = PAPER_VERSIONS[pdf.stem]
    ctx = lake.open_context(toml, root, model=cfg.model)
    try:
        report = audit(ctx, ingest.Paper(pdf, digest, version), facts, chunks)
    finally:
        ctx.lake.close()
    destination = root.parent / "lake" / "audits" / f"{args.paper}-batch13.json"
    atomic_json(destination, report)
    print(f"Validated cached chunks: {len(chunks)}")
    print(f"Cached facts: {len(facts)}")
    print("New model requests: 0")
    print("Prepared rows:", {key: len(rows) for key, rows in report["prepared_rows"].items()})
    print("Skipped:", len(report["skipped"]))
    print("Unresolved fields preserved as evidence:", len(report["field_warnings"]))
    print("Duplicate candidates:", len(report["duplicate_candidates"]))
    for row in report["duplicate_candidates"]:
        print(json.dumps(row, ensure_ascii=False))
    for result in report["result_review"]:
        fact = result["result"]
        print(f"Result page {fact['page']}: {fact['entity']} | {fact['value']} {fact['metric']}")
        print("Conditions:", {key: value["status"] for key, value in result["conditions"].items()})
    print("Audit file:", destination)
    print("No database actions submitted; no checkpoint or cache changes.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
