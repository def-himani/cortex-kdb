"""Run review questions once on a single snapshot and save answers, evidence and token usage."""

import argparse
import json
from pathlib import Path

from kdb_tools import config, guard

from kdbagent import ask, history, lake
from kdbagent.batch import atomic_json
from kdbagent.citations import collect_citations, render_answer, validate_citations


def evaluate(toml, cases, output):
    cfg = config.load(toml)
    root = toml.resolve().parent / "kdb"
    ctx = lake.open_context(toml, root, model=cfg.model)
    try:
        snapshot = ctx.lake.snapshot()
        commit, dirty = history.git_provenance(root.parent)
        agent = ask.make_agent(config.model_from(cfg), config.settings_from(cfg))
        results = []
        for case in cases:
            question = case["question"]
            guard.check(question, cfg.context)
            out = ask.answer(agent, ctx, question, cfg.context)
            citations = collect_citations(ctx, out)
            validate_citations(ctx, citations)
            if ctx.lake.snapshot() != snapshot:
                raise ValueError("The lake changed during evaluation")
            rendered = render_answer(out, citations)
            record = history.record(history.history_path(root), question, out, rendered, citations,
                                    cfg.model, snapshot, commit, dirty)
            papers = {c.paper_id for c in citations}
            results.append({"question": question, "history_id": record, "answer": rendered,
                            "expected_answerable": case["answerable"], "answerable": out.answerable,
                            "answerability_matches": out.answerable == case["answerable"],
                            "missing_required_papers": sorted(set(case.get("required_papers", [])) - papers),
                            "cited_papers": sorted(papers), "usage": out.usage})
            atomic_json(output, {"model": cfg.model, "git_commit": commit, "git_dirty": dirty,
                                 "snapshot": snapshot, "completed": len(results), "planned": len(cases),
                                 "total_tokens": sum(r["usage"]["input_tokens"] + r["usage"]["output_tokens"]
                                                     for r in results), "questions": results})
    finally:
        ctx.lake.close()
    return all(r["answerability_matches"] and not r["missing_required_papers"] for r in results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("kdb.toml"))
    parser.add_argument("--cases", type=Path, default=Path(__file__).with_name("qa_cases.json"))
    parser.add_argument("--out", type=Path, default=Path("lake/qa-evaluation.json"))
    args = parser.parse_args()
    cases = json.loads(args.cases.read_text(encoding="utf-8"))
    if not cases:
        parser.error("Supply at least one review question")
    passed = evaluate(args.config, cases, args.out)
    print(f"Recorded answers and token counts in {args.out}")
    raise SystemExit(0 if passed else 1)
