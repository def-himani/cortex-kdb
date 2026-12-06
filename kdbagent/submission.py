"""Package a committed library state and compare the held-out update with its baseline."""

from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from kdb_tools.diff import diff, lake_diff
from kdb_tools.export import export, restore, RestoreError
from kdb_tools.ground import ground
from kdb_tools.lake import Lake, store_for
from kdb_tools.validate import validate

from . import lake as KL
from .batch import atomic_json
from .conflicts import EVIDENCE_TABLES, resolve_evidence, result_candidates
from .library import HELD_OUT_PAPER, PAPERS


def _git(root, *args):
    result = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)
    if result.returncode:
        raise ValueError(result.stderr.strip() or "Could not identify the committed bundle")
    return result.stdout.strip()


def _revision(root):
    if not _git(root, "ls-files", "--", "index.md"):
        raise ValueError("Commit the kDB bundle in Git before packaging it")
    if _git(root, "status", "--porcelain", "--untracked-files=all", "--", "."):
        raise ValueError("Commit the current kDB bundle so the export has a matching Git revision")
    return _git(root, "rev-parse", "HEAD")


def _library(ctx, stage):
    expected = set(PAPERS)
    if stage == 1:
        expected.remove(HELD_OUT_PAPER)
    rows = ctx.lake.con.execute("SELECT arxiv_id, version, media FROM papers").fetchall()
    actual = {pid for pid, _, _ in rows}
    if len(rows) != len(expected) or actual != expected:
        raise ValueError(f"Submission {stage} requires {len(expected)} distinct papers. "
                         f"Missing: {sorted(expected - actual)}. Unexpected: {sorted(actual - expected)}.")
    sources = set()
    for pid, version, digest in rows:
        entry = PAPERS[pid]
        file = ctx.root / "papers" / (pid + ".pdf")
        if (version, digest) != (entry["version"], entry["sha256"]) or sha256(file.read_bytes()).hexdigest() != digest:
            raise ValueError(f"{pid} must match the assigned {pid}{entry['version']} PDF and paper row")
        sources.add(digest)
    cited = set()
    for table in EVIDENCE_TABLES:
        # Evidence is a JSON list of MediaRefs on each instance row.
        entries = ctx.lake.con.execute(
            f"SELECT DISTINCT json_extract_string(ref.value, '$.sha256') FROM {table}, json_each(evidence) ref"
        ).fetchall()
        hashes = {digest for (digest,) in entries}
        if hashes - sources:
            raise ValueError(f"{table} cites media outside this submission's library")
        if table in ("models", "datasets", "trained_on", "results"):
            cited.update(hashes)
    missing = sorted(pid for pid in expected if PAPERS[pid]["sha256"] not in cited)
    if missing:
        raise ValueError(f"No grounded instance evidence for {', '.join(missing)}")


def _action_digest(ctx, snapshot):
    rows = ctx.lake.con.execute(
        "SELECT action_id FROM kdb.action_log AT (VERSION => ?) ORDER BY action_id", [snapshot]
    ).fetchall()
    return sha256(json.dumps(rows).encode()).hexdigest()


def _check(report):
    if report.errors:
        problems = [f"{item.rule} {item.path}: {item.message}" for item in report.findings if item.level == "error"]
        raise ValueError(f"{report.tool} reported {report.errors} errors:\n" + "\n".join(problems[:10]))
    return report.as_dict()


def _findings(ctx, baseline, commit, snapshot, changes):
    start, revision = baseline["snapshot"], baseline["commit"]
    if baseline["team"] != ctx.team or start >= snapshot or _action_digest(ctx, start) != baseline["action_digest"]:
        raise ValueError("Submission 1 belongs to a different lake history or is not an earlier snapshot")
    _git(ctx.root, "merge-base", "--is-ancestor", revision, commit)
    pages = _check(diff(ctx.root, git_revs=(revision, commit)))
    touched = {r["iri"] for kind in ("added", "changed") for r in changes["tables"]["results"][kind]}
    papers = dict(ctx.lake.con.execute("SELECT media, arxiv_id || version FROM papers").fetchall())

    def source(reference):
        _, row, ref, _ = resolve_evidence(ctx, reference)
        return {"reference": reference, "row_title": row.get("title"), "paper": papers[ref["sha256"]], **ref}

    contested = []
    for iri, claim, disputed_by in ctx.lake.con.execute("SELECT iri, claim, disputed_by FROM contested ORDER BY iri").fetchall():
        contested.append({"iri": iri, "claim": source(claim), "disputed_by": [source(item) for item in disputed_by]})
    actions = {}
    for aid, kind, row_edits, page_edits in ctx.lake.con.execute(
        "SELECT action_id, action_type, row_edits, page_edits FROM kdb.action_log WHERE action_id IN "
        "(SELECT unnest(?::VARCHAR[]))", [changes["actions"]]
    ).fetchall():
        actions[aid] = {"kind": kind, "rows": json.loads(row_edits), "pages": json.loads(page_edits)}
    candidates = result_candidates(ctx, touched)
    for pair in candidates:
        pair["sources"] = [source(pair["claim"]), source(pair["disputed_by_candidate"])]
    return {"baseline": baseline, "snapshot": snapshot, "commit": commit, "rows": changes["tables"],
            "pages": pages, "actions": actions, "contested": contested, "candidates": candidates}


def _write_findings(folder, report):
    atomic_json(folder / "changes.json", report)
    lines = ["# LIBERO-Plus findings", "",
             f"Compared lake snapshots {report['baseline']['snapshot']} and {report['snapshot']}.",
             f"Git revisions: {report['baseline']['commit']} and {report['commit']}.", "",
             "| Table | Added | Updated | Removed |", "| --- | ---: | ---: | ---: |"]
    for table, changes in report["rows"].items():
        lines.append(f"| {table} | {len(changes['added'])} | {len(changes['changed'])} | {len(changes['removed'])} |")
    lines += ["", "## Row and page changes", ""]
    for table, changes in report["rows"].items():
        for operation, entries in changes.items():
            # Report changed fields from logged before/after values, keeping the full edits in JSON.
            groups = {}
            for item in entries:
                fields = set()
                for aid in item["actions"]:
                    for edit in report["actions"][aid]["rows"]:
                        if (edit["table"], edit["iri"]) != (table, item["iri"]):
                            continue
                        before, after = edit["before"] or {}, edit["after"] or {}
                        fields.update(k for k in before.keys() | after.keys() if before.get(k) != after.get(k))
                detail = ", ".join(sorted(fields)) if operation == "changed" else ""
                groups.setdefault(detail, []).append(item["iri"].rsplit("/", 1)[-1])
            for detail, names in groups.items():
                suffix = f" ({detail})" if detail else ""
                lines.append(f"- {table}, {operation}{suffix}: " + ", ".join(f"`{n}`" for n in names))
    pages = report["pages"]
    for op in ("added", "changed", "removed"):
        names = [item["path"] if isinstance(item, dict) else item for item in pages[op]]
        if names:
            lines.append(f"- Pages {op}: " + ", ".join(names))
        if pages["files"][op]:
            lines.append(f"- Other bundle files {op}: " + ", ".join(pages["files"][op]))
    lines += ["", f"Ontology pages: {len(pages['added'])} added, {len(pages['changed'])} changed, "
              f"{len(pages['removed'])} removed, {pages['unchanged']} byte-identical.",
              "", "## Disagreements", ""]
    for row in report["contested"]:
        sources = [row["claim"], *row["disputed_by"]]
        citations = ", ".join(f"{s['paper']} p. {s.get('page')}" for s in sources)
        lines.append(f"- {row['iri']} ({citations})")
    if not report["contested"]:
        lines.append("There are no recorded contested rows in this snapshot.")
    lines += ["", f"{len(report['candidates'])} result pairs with matching recorded conditions have unequal values.",
              "Review their protocols and source passages before drawing conclusions about superseded claims.",
              "", "The accompanying changes.json lists each changed row, page and media object, the actions "
              "responsible, their edits, and the exact evidence for each reviewed dispute."]
    (folder / "findings.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def package_submission(toml: Path, root: Path, stage: int, out: Path) -> Path:
    """Check the export by reopening a hash-verified restore before publishing the directory."""
    if stage not in (1, 2):
        raise ValueError("Choose submission 1 or 2")
    root, out = root.resolve(), out.resolve()
    if out.is_relative_to(root):
        raise ValueError("Choose an export directory outside the kDB bundle")
    dest = out / f"submission-{stage}"
    if dest.exists():
        raise ValueError(f"{dest} already exists. Choose a fresh output directory to preserve this export")
    baseline = None
    if stage == 2:
        receipt = out / "submission-1" / "receipt.json"
        if not receipt.is_file():
            raise ValueError("Choose the output directory containing the verified Submission 1 export")
        baseline = json.loads(receipt.read_text(encoding="utf-8"))
    commit = _revision(root)
    cfg = KL.lake_config(toml)
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as tmp:
        staging = Path(tmp) / "package"
        staging.mkdir()
        ctx = KL.open_context(toml, root)
        with closing(ctx.lake) as lake:
            _library(ctx, stage)
            snapshot = lake.snapshot()
            receipt = {"stage": stage, "snapshot": snapshot, "team": cfg.team, "commit": commit,
                       "action_digest": _action_digest(ctx, snapshot)}
        if baseline is not None:
            changes = _check(lake_diff(cfg, root, baseline["snapshot"], snapshot))
            ctx = KL.open_context(toml, root)
            with closing(ctx.lake):
                if ctx.lake.snapshot() != snapshot:
                    raise ValueError("Lake changed during the comparison")
                _write_findings(staging, _findings(ctx, baseline, commit, snapshot, changes))
        exported = export(cfg, root, staging, snapshot=snapshot)
        try:
            restored = restore(exported, Path(tmp) / "restore")
        except RestoreError as error:
            raise ValueError(f"Restore verification failed: {error}") from error
        with closing(Lake.open(restored)) as lake:
            if lake.snapshot() != snapshot:
                raise ValueError("The restored snapshot differs from the export")
            checks = [_check(validate(root, lake=lake)), _check(ground(root, lake=lake, store=store_for(restored)))]
        if _revision(root) != commit:
            raise ValueError("The bundle changed during export")
        atomic_json(staging / "verification.json", {"reports": checks})
        atomic_json(staging / "receipt.json", {**receipt, "export": exported.name})
        staging.rename(dest)
    return dest
