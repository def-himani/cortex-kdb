"""Plan replay of one cached paper without inference or database writes."""
import argparse
import json
from pathlib import Path
import tomllib

from kdb_tools import config

from kdbagent import ingest, lake
from kdbagent.cache_audit import read_cached_paper, audit
from kdbagent.library import PAPER_VERSIONS, submission_one_papers
from kdbagent.chunk_cache import atomic_json
from kdbagent.writer import prepare_extracted_rows


def _read_cache_config(path):
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    return config.Config(
        base_url=raw["base_url"],
        model=raw["model"],
        context=raw.get("context", 32768),
        reasoning_effort=raw.get("reasoning_effort"),
    )


def _cache_config_for_paper(path, root, paper, explicit=None):
    if explicit is not None:
        return _read_cache_config(Path(explicit))

    checkpoint = root.parent / "lake" / "ingestion-checkpoint.json"
    if checkpoint.is_file():
        state = json.loads(checkpoint.read_text(encoding="utf-8"))
        record = state.get("papers", {}).get(paper, {})
        provider = record.get("provider") or state.get("identity", {})
        if all(provider.get(key) is not None for key in ("model", "context", "base_url")):
            expected = {key: provider[key] for key in ("model", "context", "base_url")}
            candidates = [path, path.parent / "models" / "openrouter.toml"]
            matching = []
            for candidate in candidates:
                if candidate.is_file():
                    cfg = _read_cache_config(candidate)
                    if all(getattr(cfg, key) == value for key, value in expected.items()):
                        matching.append((candidate, cfg))
            settings = {tuple(sorted(config.settings_from(cfg).items())) for _, cfg in matching}
            if len(settings) > 1:
                raise ValueError("Multiple matching provider profiles have different cache settings; pass --model-config")
            if matching:
                return matching[0][1]
            raise ValueError("No local provider profile matches the paper's checkpoint; pass --model-config")
    return _read_cache_config(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paper", help="Unversioned Submission 1 arXiv identifier")
    parser.add_argument("--model-config", type=Path,
                        help="provider profile used for extraction; default: match the paper checkpoint")
    parser.add_argument("--allow-partial", action="store_true", help="Audit partial recovery caches explicitly")
    parser.add_argument("--resolutions", type=Path,
                        help="JSON list of reviewed fact_key/field/source-quote resolutions")
    parser.add_argument("--output", type=Path, help="dry-run report path; existing files are never replaced")
    parser.add_argument("--apply-report", type=Path,
                        help="apply a previously reviewed dry-run report if its cache and lake snapshot still match")
    args = parser.parse_args()
    if args.resolutions and args.apply_report:
        parser.error("--resolutions is only for dry runs; --apply-report reuses its saved resolutions")
    if args.output and args.apply_report:
        parser.error("--output is only for dry runs; apply reports use a separate .applied.json file")
    root = Path("kdb").resolve()
    pdf = next((path for path in submission_one_papers(root) if path.stem == args.paper), None)
    if pdf is None:
        parser.error("Paper is not in Submission 1")
    resolutions = []
    reviewed = None
    if args.resolutions:
        resolutions = json.loads(args.resolutions.read_text(encoding="utf-8"))
        if not isinstance(resolutions, list):
            parser.error("--resolutions must contain a JSON list")
    if args.apply_report:
        reviewed = json.loads(args.apply_report.read_text(encoding="utf-8"))
        if not isinstance(reviewed, dict):
            parser.error("--apply-report must be a dry-run report JSON object")
        if reviewed.get("arxiv_id") != args.paper:
            parser.error("The review report belongs to a different paper")
        resolutions = reviewed.get("review_resolution_input", [])
    toml = Path("kdb.toml").resolve()
    cfg = _cache_config_for_paper(toml, root, args.paper, args.model_config)
    # Construct the agent to reproduce its normalized cache identity only.
    # read_cached_paper never invokes it or reads a provider API key.
    agent = ingest.make_agent(config.model_from(cfg), root, config.settings_from(cfg))
    cache = ingest.make_chunk_cache(root, agent, cfg.model, cfg.context)
    digest, facts, chunks = read_cached_paper(pdf, cfg.context, cache, allow_partial=args.allow_partial)
    version = PAPER_VERSIONS[pdf.stem]
    ctx = lake.open_context(toml, root, model=cfg.model)
    try:
        paper_record = ingest.Paper(pdf, digest, version)
        report = audit(ctx, paper_record, facts, chunks, context_resolutions=resolutions)
        if args.apply_report:
            if any(chunk.get("recovery") for chunk in chunks) and not args.allow_partial:
                parser.error("Applying a partial-recovery report requires --allow-partial")
            if reviewed.get("sha256") != digest or reviewed.get("snapshot") != ctx.lake.snapshot():
                parser.error("The paper or lake changed since the dry-run report; create a new report")
            if reviewed.get("facts_sha256") != report["facts_sha256"]:
                parser.error("Cached facts differ from the dry-run report")
            for key in ("prepared_rows", "skipped", "context_resolutions"):
                if reviewed.get(key) != report.get(key):
                    parser.error(f"Reprocessing changed {key}; create and review a new dry-run report")
            destination = args.apply_report.with_suffix(".applied.json")
            if destination.exists():
                parser.error(f"Refusing to overwrite apply report: {destination}")
            writer = prepare_extracted_rows(
                ctx, paper_record, facts, context_resolutions=resolutions,
            )
            if ctx.lake.snapshot() != reviewed["snapshot"]:
                parser.error("Lake changed during apply preflight; no rows were submitted")
            written = writer.submit()
            checked = ingest.check(ctx, written.touched)
            apply_result = {
                "dry_run_report": str(args.apply_report),
                "rows_written": list(written),
                "touched_rows": written.touched,
                "errors": [str(item) for item in checked.errors],
                "warnings": [str(item) for item in checked.warnings],
                "new_model_requests": 0,
            }
            atomic_json(destination, apply_result)
            print(f"Rows written: {len(written)}")
            print(f"Validation errors: {len(checked.errors)}")
            print(f"Apply report: {destination}")
            return int(bool(checked.errors))
    finally:
        ctx.lake.close()
    destination = args.output or root.parent / "lake" / "audits" / f"{args.paper}-cache-review.json"
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite dry-run report: {destination}")
    atomic_json(destination, report)
    print(f"Validated cached chunks: {len(chunks)}")
    print(f"Cached facts: {len(facts)}")
    print("New model requests: 0")
    print("Prepared rows:", {key: len(rows) for key, rows in report["prepared_rows"].items()})
    print("Skipped:", len(report["skipped"]))
    print("Reviewed context resolutions:", len(report["context_resolutions"]))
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
    print("To apply after reviewing this report, rerun with --apply-report and --allow-partial if applicable.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
