"""The kdb command: lake init, ingest, ask, export and history.

kdb finds kdb.toml in the current folder or the nearest folder above it, and the kDB in the kdb
folder next to it, so you can run it from anywhere inside your project.
"""

from __future__ import annotations

import argparse
import sys
import sqlite3
from pathlib import Path

import duckdb
from kdb_tools import config, guard
from kdb_tools.actions import Failed
from kdb_tools.export import ExportError, export
from pydantic_ai.exceptions import AgentRunError

from . import ask, ingest
from . import lake as KL
from .batch import atomic_json, run_library
from .computations import compute
from .coverage import show_coverage
from .reprocess import reprocess_cached
from .submission import package_submission
from .conflicts import record_contested
from .analysis_store import save_analysis
from .citations import CitationError, collect_citations, display_image, render_answer, show_citations, validate_citations
from . import history as H


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="kdb")
    p.add_argument("--config", type=Path, help="kdb.toml; default: the nearest one in or above this folder")
    p.add_argument("--model-config", type=Path, help="override inference settings only; keep the existing lake")
    p.add_argument("--kdb", type=Path, help="the kDB bundle; default: the kdb folder next to kdb.toml")
    sub = p.add_subparsers(dest="cmd", required=True)
    replay = sub.add_parser("reprocess-cached", help="apply saved facts with zero model requests")
    replay.add_argument("--cache-dir", type=Path, help="existing chunk-cache directory")
    lake = sub.add_parser("lake", help="set up your lake").add_subparsers(dest="lake_cmd", required=True)
    init = lake.add_parser("init", help="make the lake, seed the ontologies and bind the tables")
    init.add_argument("--team", required=True, help="your team or student id, such as team-7; it goes into every IRI")
    i = sub.add_parser("ingest", help="add one paper to the lake")
    i.add_argument("pdf", type=Path)
    i.add_argument("--origin", help="where the PDF came from; default: its arXiv page")
    i.add_argument("--report", type=Path, help="write ingestion diagnostics as JSON")
    batch = sub.add_parser("ingest-library", help="ingest or resume the 30 Submission 1 papers")
    batch.add_argument("--limit", type=int, help="maximum number of new paper attempts")
    batch.add_argument("--pages-per-chunk", type=int, default=1, help="group up to this many pages within the context budget")
    batch.add_argument("--paper", help="attempt only this unversioned initial-library arXiv ID")
    batch.add_argument("--refresh", action="store_true", help="reprocess the library with a separate resumable checkpoint")
    review = sub.add_parser("coverage", help="show recorded row coverage and pages needing review")
    review.add_argument("--refresh", action="store_true", help="show the library refresh checkpoint")
    review.add_argument("--paper", help="show the reasons for each skipped fact")
    batch.add_argument("--review-skips", action="store_true", help="re-extract flagged pages of one completed --paper")
    contest = sub.add_parser("contest", help="record a reviewed contradiction between grounded rows")
    contest.add_argument("claim", help="<row IRI>#evidence/<index>")
    contest.add_argument("disputed_by", nargs="+", help="one or more disputing evidence references")
    contest.add_argument("--confirm", action="store_true", required=True,
                         help="confirm that you reviewed the evidence and established a real contradiction")
    calc = sub.add_parser("compute", help="store a derived value from results with comparable protocols")
    calc.add_argument("operation", choices=["difference", "mean"])
    calc.add_argument("iris", nargs="+", metavar="RESULT_IRI", help="ordered result IRIs reviewed for comparability")
    release = sub.add_parser("submission", help="verify and package a committed 30- or 31-paper state")
    release.add_argument("stage", type=int, choices=[1, 2])
    release.add_argument("out", type=Path, help="parent directory for both submission packages")
    a = sub.add_parser("ask", help="answer a question from the lake")
    a.add_argument("question")
    a.add_argument("--show", action="store_true", help="show each cited region with its highlight")
    a.add_argument("--save", action="store_true", help="file the answer back into the lake as an Analysis row")
    e = sub.add_parser("export", help="write the lake into a folder to submit, such as your shared Drive folder")
    e.add_argument("out", type=Path)
    h = sub.add_parser("history", help="list earlier questions, answers and citations")
    h.add_argument("--paper", help="filter by arXiv ID, optionally including its version")
    h.add_argument("--limit", type=int, default=50, help="maximum number of records (default: 50)")
    h.add_argument("--id", type=int, help="retrieve a particular recorded answer")
    h.add_argument("--json", action="store_true", help="include full conversation and metadata as JSON")
    args = p.parse_args(argv)
    toml = args.config or KL.find_config()
    root = args.kdb or toml.absolute().parent / "kdb"
    name = "lake init" if args.cmd == "lake" else args.cmd
    try:
        if args.cmd == "reprocess-cached":
            return reprocess_cached(toml, root, args.cache_dir)
        elif args.cmd == "history":
            H.print_history(H.history_path(root), args.paper, args.limit, args.id, args.json)
        elif args.cmd == "lake":
            for line in KL.init(toml, root, args.team):
                print(line)
            print(f"the lake of {args.team} is ready")
        elif args.cmd == "export":
            print(f"exported to {export(KL.lake_config(toml), root, args.out)}")
        elif args.cmd == "ingest":
            return _ingest(toml, root, args)
        elif args.cmd == "ingest-library":
            return run_library(toml, root, limit=args.limit, paper_id=args.paper,
                               model_config=args.model_config, pages_per_chunk=args.pages_per_chunk,
                               review_skips=args.review_skips, refresh=args.refresh)
        elif args.cmd == "coverage":
            checkpoint_name = "coverage-checkpoint.json" if args.refresh else "ingestion-checkpoint.json"
            path = Path(KL.lake_config(toml).catalog).resolve().parent / checkpoint_name
            show_coverage(path, args.paper)
        elif args.cmd == "submission":
            print(f"Verified submission: {package_submission(toml, root, args.stage, args.out)}")
        elif args.cmd in ("compute", "contest"):
            ctx = KL.open_context(toml, root)
            try:
                if args.cmd == "compute":
                    print(f"Computed {compute(ctx, args.operation, args.iris)}")
                else:
                    print(f"recorded {record_contested(ctx, args.claim, args.disputed_by)}")
            finally:
                ctx.lake.close()
        elif args.cmd == "ask":
            return _ask(toml, root, args)
    except NotImplementedError as e:
        print(f"kdb {name}: not written yet: {e}", file=sys.stderr)
        return 2
    except FileNotFoundError as e:
        if Path(e.filename or "") != toml:
            print(f"kdb {name}: {e}", file=sys.stderr)
            return 1
        print(f"kdb {name}: there is no {toml}; copy kdb.toml.example to kdb.toml", file=sys.stderr)
        return 1
    except AgentRunError as e:  # the model gave up, ran out of retries or hit a usage limit
        print(f"kdb {name}: the model run failed: {e}", file=sys.stderr)
        return 1
    except (KL.LakeError, ExportError, Failed, config.ConfigError, guard.PromptTooLong, duckdb.Error, sqlite3.Error, ValueError, OSError) as e:
        print(f"kdb {name}: {e}", file=sys.stderr)
        return 1
    return 0


def _ask(toml: Path, root: Path, args) -> int:
    cfg = config.load(args.model_config or toml)
    guard.check(args.question, cfg.context)
    ctx = KL.open_context(toml, root, model=cfg.model)
    try:
        snapshot = ctx.lake.snapshot()
        commit, dirty = H.git_provenance(toml.absolute().parent)
        agent = ask.make_agent(config.model_from(cfg), config.settings_from(cfg))
        out = ask.answer(agent, ctx, args.question, cfg.context)
        citations = collect_citations(ctx, out)
        validate_citations(ctx, citations)
        if ctx.lake.snapshot() != snapshot:
            raise CitationError("The lake changed during answering; retry against a stable snapshot")
        rendered = render_answer(out, citations)
        path = H.history_path(root)
        run_id = H.record(path, args.question, out, rendered, citations, cfg.model, snapshot, commit, dirty)
        print(rendered)
        usage = out.usage
        print(f"Model usage: {usage.get('input_tokens', 0):,} input tokens, "
              f"{usage.get('output_tokens', 0):,} output tokens, "
              f"{usage.get('requests', 0)} requests, {usage.get('tool_calls', 0)} tool calls")
        print(f"Elapsed: {out.elapsed_seconds:.1f} seconds")
        print(f"History: #{run_id} (lake snapshot {snapshot})")
        if args.show:
            if not citations:
                print("No cited regions to display.")
            else:
                for image in show_citations(ctx, citations, path.parent / "evidence-images" / str(run_id)):
                    display_image(image)
        if args.save:
            if not out.answerable:
                print("Analysis not saved: the answer is unsupported.")
            else:
                iri = save_analysis(ctx, args.question, out)
                H.link_analysis(path, run_id, iri)
                print(f"Saved analysis: {iri}")
    finally:
        ctx.lake.close()
    return 0


def _ingest(toml: Path, root: Path, args) -> int:
    cfg = config.load(args.model_config or toml)
    ctx = KL.open_context(toml, root, model=cfg.model)
    try:
        agent = ingest.make_agent(config.model_from(cfg), root, config.settings_from(cfg), ctx)
        done = ingest.ingest(ctx, args.pdf, agent, cfg.context, origin=args.origin)
    finally:
        ctx.lake.close()
    print(f"{len(done.facts)} facts, {len(done.rows)} rows written")
    print(f"{len(done.chunks)} chunks, {len(done.skipped)} skipped facts, "
          f"{len(done.candidates)} potential conflicts requiring review")
    report = done.report()
    if report["failed_chunks"]:
        print(f"{report['failed_chunks']} chunks failed locally and require review")
    elif report["partial_chunks"]:
        print(f"{report['partial_chunks']} chunks were partially recovered and require review")
    usage = done.usage
    print(f"Model usage: {usage['input_tokens']:,} input tokens, {usage['output_tokens']:,} output tokens, "
          f"{usage['requests']} requests, {usage['tool_calls']} tool calls")
    print(f"Elapsed: {done.elapsed_seconds:.1f} seconds")
    for problem in done.checked.errors + done.checked.warnings:
        print(f"{problem.level} {problem.rule} {problem.path}: {problem.message}")
    if args.report:
        atomic_json(args.report, done.report())
        print(f"Report: {args.report}")
    return 1 if done.checked.errors or report["requires_review"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
