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


def _saved_prompt(messages):
    if not isinstance(messages, list):
        return None
    for message in messages:
        if not isinstance(message, dict):
            continue
        parts = message.get("parts")
        if not isinstance(parts, list):
            continue
        for part in parts:
            if not isinstance(part, dict):
                continue
            if part.get("part_kind") == "user-prompt" and isinstance(part.get("content"), str):
                return part["content"]
    return None


def _replay_semantic_plan_failures(pdf, source_hash, cache_directory, page_count):
    """Re-expand captured table plans locally; never repair or call a model."""
    from .chunking import GroupedChunk
    from .scientific_tables import _captured_semantic_plan, expand_plan
    from .tables import data_rows, detect_tables

    cache_root = Path(cache_directory) / source_hash
    recovered, replays, rejected = [], [], []
    pattern = re.compile(r"pages-([0-9]+(?:-[0-9]+)*)-[0-9a-f]{64}\.failed\.json")
    for path in sorted(cache_root.glob("pages-*.failed.json")):
        match = pattern.fullmatch(path.name)
        if match is None:
            continue
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
        except (IndexError, KeyError, OSError, TypeError, ValueError) as error:
            rejected.append({"cache": str(path), "reason": str(error)})
            continue
        if not isinstance(report, dict):
            continue
        messages = report.get("messages")
        plan = _captured_semantic_plan(messages if isinstance(messages, list) else [])
        if plan is None:
            continue

        pages = [int(value) for value in match.group(1).split("-")]
        reported_pages = report.get("pages")
        if (not isinstance(reported_pages, list)
                or any(type(page) is not int for page in reported_pages)
                or reported_pages != pages
                or any(page < 1 or page > page_count for page in pages)):
            rejected.append({
                "cache": str(path),
                "reason": "Failed-diagnostic pages do not match its cache path or PDF",
            })
            continue
        prompt = _saved_prompt(messages)
        if prompt is None:
            rejected.append({"cache": str(path), "reason": "Saved table prompt is missing"})
            continue
        table_markers = list(re.finditer(
            r"(?m)^=== TABLE ([0-9]+) ===[^\r\n]*$", prompt,
        ))
        if len(table_markers) != 1:
            rejected.append({
                "cache": str(path),
                "reason": "Saved prompt does not identify exactly one physical table",
            })
            continue
        marker = table_markers[0]
        page_markers = list(re.finditer(r"=== page ([0-9]+) ===", prompt[:marker.start()]))
        if not page_markers:
            rejected.append({"cache": str(path), "reason": "Saved table page is missing"})
            continue
        page_number = int(page_markers[-1].group(1))
        if page_number not in pages:
            rejected.append({
                "cache": str(path),
                "reason": "Saved table page is outside its failed-diagnostic scope",
            })
            continue
        table_number = int(marker.group(1))
        following = prompt[marker.end():]
        section_end = re.search(
            r"(?m)^(?:=== TABLE |=== page |Page text for context:|"
            r"Model-attribution-only evidence)",
            following,
        )
        table_text = following[:section_end.start()] if section_end else following
        printed_rows = {
            int(value) for value in re.findall(r"(?m)^R([0-9]+):", table_text)
        }

        try:
            with pdfplumber.open(pdf) as document:
                tables = detect_tables(document.pages[page_number - 1])
                if not 1 <= table_number <= len(tables):
                    raise ValueError("Saved table index is outside the current PDF layout")
                table = tables[table_number - 1]
                target_rows = set(data_rows(table)) & printed_rows
            condition_pages = set(pages)
            if isinstance(plan, dict) and "mappings" in plan:
                # v4 stores the exact source group and condition scope;
                # never replay a compact all-rows selector against extra rows.
                from .semantic_mapping import VERSION as mapping_version
                from .semantic_candidates import VERSION as candidate_version, build_candidates, candidate_payload
                saved_rows = report.get("target_rows")
                saved_conditions = report.get("condition_pages")
                if (report.get("semantic_version") not in (mapping_version, candidate_version)
                        or report.get("table") != table_number
                        or report.get("primary_page") != page_number
                        or not isinstance(saved_rows, list) or not saved_rows
                        or any(type(row) is not int for row in saved_rows)
                        or saved_rows != sorted(set(saved_rows))
                        or not set(saved_rows) <= target_rows
                        or not isinstance(saved_conditions, list)
                        or any(type(p) is not int for p in saved_conditions)
                        or saved_conditions != sorted(set(saved_conditions))
                        or page_number not in saved_conditions
                        or not set(saved_conditions) <= set(pages)):
                    raise ValueError("Compact mapping diagnostic has inconsistent source scope")
                expected_prefix = (
                    f"Target data rows (physical indices): {json.dumps(saved_rows)}\n"
                    f"Condition-context PDF pages: {json.dumps(saved_conditions)}\n"
                )
                if not prompt.startswith(expected_prefix):
                    raise ValueError("Compact mapping prompt and saved scope disagree")
                target_rows = set(saved_rows)
                condition_pages = set(saved_conditions)
                if report.get("semantic_version") == candidate_version:
                    with pdfplumber.open(pdf) as document:
                        table = detect_tables(document.pages[page_number - 1])[table_number - 1]
                        candidates, _ = build_candidates(table.extract(), target_rows)
                    expected = json.loads(json.dumps(candidate_payload(candidates)))
                    if report.get("candidates") != expected:
                        raise ValueError("Saved candidate IDs do not match the original physical grid")
            if not target_rows:
                raise ValueError("Saved prompt contains no target data rows for this table")
            chunk = GroupedChunk(
                pdf, pages, table_rows={table_number: target_rows},
                table_only=True, primary_page=page_number,
                condition_pages=condition_pages,
            )
            output, plan_rejections = expand_plan(chunk, source_hash, plan)
        except (IndexError, KeyError, OSError, TypeError, ValueError) as error:
            rejected.append({"cache": str(path), "reason": str(error)})
            continue

        recovered.extend(
            (fact.model_dump(mode="json"), pages, path)
            for fact in output.facts
        )
        replays.append({
            "path": str(path),
            "sha256": sha256_of(path.read_bytes()),
            "pages": pages,
            "table": table_number,
            "facts_recovered": len(output.facts),
            "compiler_rejections": plan_rejections,
        })
        rejected.extend({
            "cache": str(path),
            "semantic_plan_rejection": item,
        } for item in plan_rejections)
    return recovered, replays, rejected


def read_saved_facts(pdf, cache_directory, *, filenames=None):
    """Re-ground historical cached facts and saved semantic plans independently.

    Historical keys cannot reproduce today's prompt. Their digests protect the
    stored payload; PDF hashing and current validators establish source evidence.
    Captured plans are re-expanded from the unchanged PDF and never promoted into
    the inference cache.
    """
    pdf = Path(pdf)
    source_hash = sha256_of(pdf.read_bytes())
    cache = ChunkCache(Path(cache_directory), {})
    facts, entries, rejected, seen = [], [], [], set()
    with pdfplumber.open(pdf) as document:
        page_count = len(document.pages)

    def accept_fact(raw, pages, path):
        key = digest(raw)
        if key in seen:
            return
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
        except (ValueError, TypeError, IndexError, AttributeError) as error:
            rejected.append({"cache": str(path), "fact": raw, "reason": str(error)})
            return
        seen.add(key)
        facts.append(fact)

    source_dir = cache.directory / source_hash
    paths = (source_dir.glob("pages-*.json") if filenames is None
             else (source_dir / name for name in filenames))
    for path in sorted(paths):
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
            accept_fact(raw, pages, path)

    if filenames is None:
        semantic_facts, semantic_replays, semantic_rejections = _replay_semantic_plan_failures(
            pdf, source_hash, cache.directory, page_count,
        )
    else:
        semantic_facts, semantic_replays, semantic_rejections = [], [], []
    for raw, pages, path in semantic_facts:
        accept_fact(raw, pages, path)
    rejected.extend(semantic_rejections)
    covered = {page for entry in entries if not entry["partial"] for page in entry["pages"]}
    return source_hash, facts, {
        "entries": entries, "rejected": rejected,
        "semantic_plan_replays": semantic_replays,
        "semantic_plan_facts": len(semantic_facts),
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
