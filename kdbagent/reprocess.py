"""Replay saved extraction output without constructing or calling a model."""

import json
import re
from pathlib import Path
from tempfile import mkdtemp

import pdfplumber
from kdb_tools import ground, validate
from kdb_tools.actions.objects import read_row
from kdb_tools.agent import Chunk, evidence, problems_with
from kdb_tools.media import sha256_of

from . import ingest, lake
from .chunk_cache import ChunkCache, atomic_json, digest
from .library import PAPERS, HELD_OUT_PAPER
from .writer import TABLE_CLASSES, prepare_extracted_rows


def read_saved_facts(pdf, cache_directory):
    """Check historical cache integrity and re-ground each fact independently.

    Historical keys cannot reproduce today's prompt. Their digests protect the
    stored payload; PDF hashing and current validators establish source evidence.
    No cache entry is promoted into the current inference cache.
    """
    pdf = Path(pdf)
    source_hash = sha256_of(pdf.read_bytes())
    cache = ChunkCache(Path(cache_directory), {})
    facts, entries, rejected, seen = [], [], [], set()
    with pdfplumber.open(pdf) as document:
        page_count = len(document.pages)
    for path in sorted((cache.directory / source_hash).glob("pages-*.json")):
        match = re.fullmatch(r"pages-([0-9]+(?:-[0-9]+)*)-[0-9a-f]{64}\.json", path.name)
        if not match:
            continue
        pages = [int(number) for number in match[1].split("-")]
        try:
            if any(page < 1 or page > page_count for page in pages):
                raise ValueError("Cache page is outside the source PDF")
            entry = cache.load(path)
            if entry is None or not isinstance(entry["output"].get("facts"), list):
                raise ValueError("Cache has no facts array")
        except (ValueError, OSError) as error:
            rejected.append({"cache": str(path), "reason": str(error)})
            continue
        entries.append({"path": str(path), "sha256": sha256_of(path.read_bytes()),
                        "pages": pages, "partial": bool(entry.get("recovery"))})
        for raw in entry["output"]["facts"]:
            key = digest(raw)
            if key in seen:
                continue
            try:
                fact = ingest.ChunkFacts.model_validate({"facts": [raw]}).facts[0]
                chunk = Chunk(pdf, pages)
                if fact.page not in pages:
                    raise ValueError("Fact is outside its cached pages")
                errors = problems_with(chunk, list(evidence(fact)))
                errors.extend(ingest.table_grounding_errors(chunk, [fact]))
                if errors:
                    raise ValueError("; ".join(errors))
                if fact.kind in {"result", "table_result"}:
                    ingest.trial_quote(fact)
                    ingest.attributed_model(fact)
            except ValueError as error:
                rejected.append({"cache": str(path), "fact": raw, "reason": str(error)})
                continue
            seen.add(key)
            facts.append(fact)
    covered = {page for entry in entries if not entry["partial"] for page in entry["pages"]}
    return source_hash, facts, {
        "entries": entries, "rejected": rejected,
        "missing_complete_cache_pages": sorted(set(range(1, page_count + 1)) - covered),
    }


def coverage(ctx):
    """Count rows and required scientific relationships in the live lake."""
    counts = {table: ctx.lake.con.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
              for table in TABLE_CLASSES}
    counts["models_with_training"] = ctx.lake.con.execute(
        "SELECT count(DISTINCT model) FROM trained_on"
    ).fetchone()[0]
    counts["results_with_required_conditions"] = ctx.lake.con.execute(
        "SELECT count(*) FROM results WHERE task IS NOT NULL AND benchmark IS NOT NULL "
        "AND suite IS NOT NULL AND embodiment IS NOT NULL"
    ).fetchone()[0]
    evidence_count = 0
    for table in TABLE_CLASSES:
        if table == "papers":
            continue
        for (refs,) in ctx.lake.con.execute(f"SELECT evidence FROM {table}").fetchall():
            refs = json.loads(refs) if isinstance(refs, str) else refs
            evidence_count += len(refs or [])
    counts["evidence_entries"] = evidence_count
    return counts


def reprocess_cached(toml, root, cache_directory=None):
    """Apply available cached facts and save a durable before/after report."""
    cfg = lake.lake_config(toml)
    if not Path(cfg.catalog).is_file():
        raise ValueError("Offline replay requires the existing lake catalog")
    directory = Path(cache_directory or Path(toml).parent / "lake" / "chunk-cache")
    if not directory.is_dir():
        raise ValueError(f"Cache directory does not exist: {directory}")
    parent = Path(cfg.catalog).parent / "reprocessing"
    parent.mkdir(parents=True, exist_ok=True)
    destination = Path(mkdtemp(prefix="cached-", dir=parent)) / "report.json"
    ctx = lake.open_context(toml, root, model=None)
    report = {"new_model_requests": 0, "papers": {}, "status": "running"}
    try:
        report.update(before=coverage(ctx), snapshot_before=ctx.lake.snapshot())
        atomic_json(destination, report)
        for paper_id, assigned in sorted(PAPERS.items()):
            existing = read_row(ctx, "papers", ctx.iri_base + "papers/" + paper_id)
            if paper_id == HELD_OUT_PAPER and existing is None:
                continue
            record = {"status": "pending"}
            report["papers"][paper_id] = record
            try:
                pdf = Path(root) / "papers" / f"{paper_id}.pdf"
                if not pdf.is_file():
                    raise ValueError("Source PDF is missing")
                source_hash = sha256_of(pdf.read_bytes())
                if source_hash != assigned["sha256"]:
                    raise ValueError("Source PDF differs from the assigned library version")
                if existing is None or existing.get("media") != source_hash:
                    raise ValueError("Paper must already be registered with the same PDF bytes")
                source_hash, facts, cache_report = read_saved_facts(pdf, directory)
                record.update(cache_report, cached_facts=len(facts))
                if not facts:
                    raise ValueError("No usable saved facts found for this paper")
                paper = ingest.Paper(pdf, source_hash, existing.get("version"))
                writer = prepare_extracted_rows(ctx, paper, facts)
                record.update(skipped=writer.skipped, field_warnings=writer.field_warnings,
                              context_resolutions=writer.applied_context_resolutions,
                              status="applying")
                atomic_json(destination, report)
                written = writer.submit()
                checked = ingest.check(ctx, written.touched)
                record.update(rows_written=list(written), touched_rows=written.touched,
                              validation_errors=[str(item) for item in checked.errors],
                              status="applied" if not checked.errors else "validation_failed")
                print(f"{paper_id}: {len(facts)} cached facts, {len(written)} row changes, "
                      f"{len(writer.skipped)} skipped, {len(checked.errors)} validation errors", flush=True)
            except (ValueError, OSError) as error:
                record.update(status="unavailable", reason=str(error))
                print(f"{paper_id}: {error}", flush=True)
            atomic_json(destination, report)
        report["after"] = coverage(ctx)
        report["delta"] = {key: value - report["before"][key] for key, value in report["after"].items()}
        findings = [
            item
            for check in (
                validate.validate(ctx.root, lake=ctx.lake),
                ground.ground(ctx.root, lake=ctx.lake, store=ctx.store),
            )
            for item in check.findings
        ]
        report["validation_errors"] = [str(item) for item in findings if item.level == "error"]
        report["validation_warnings"] = [str(item) for item in findings if item.level != "error"]
        report["snapshot_after"] = ctx.lake.snapshot()
        report["status"] = "finished"
        atomic_json(destination, report)
        print("New model requests: 0")
        print("Coverage before:", report["before"])
        print("Coverage after:", report["after"])
        print("Coverage delta:", report["delta"])
        print(f"Validation errors: {len(report['validation_errors'])}")
        print(f"Report: {destination}")
        return int(bool(report["validation_errors"]) or any(
            item["status"] != "applied" for item in report["papers"].values()
        ))
    except BaseException as error:
        report.update(status="interrupted", reason=str(error))
        atomic_json(destination, report)
        raise
    finally:
        ctx.lake.close()
