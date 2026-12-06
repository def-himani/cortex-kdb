"""Exercise both snapshots through the CLI with a small, grounded library."""

import json
from hashlib import sha256
import subprocess

import pytest

from kdbagent import ingest, submission
from kdbagent import lake as KL
from kdbagent.computations import compute
from test_starter import FACT, initialized, kdb, paper, project, scripted, seed_robotics_terms
from test_ingestion_reliability import synthetic_paper


def test_incremental_submission(initialized, paper, tmp_path, monkeypatch):
    root = initialized / "kdb"
    toml = initialized / "kdb.toml"
    out = tmp_path / "exports"
    def git(*args):
        subprocess.run(["git", "-C", str(initialized), "-c", "user.name=Test", "-c", "user.email=test@example.org",
                        *args], check=True, capture_output=True)
    git("init", "-q")
    ctx = KL.open_context(toml, root)
    try:
        seed_robotics_terms(ctx)
        quotes = ["ExampleModel reports 53.7 percent success on LIBERO-Long over 100 trials.",
                  "ExampleModel reports 55.1 percent success on LIBERO-Long over 100 trials."]
        held_out = synthetic_paper(ctx, quotes)
        monkeypatch.setattr(submission, "HELD_OUT_PAPER", held_out.stem)
        monkeypatch.setattr(submission, "PAPERS", {
            p.stem: {"version": "v1", "sha256": sha256(p.read_bytes()).hexdigest()} for p in (paper, held_out)
        })
        agent = ingest.make_agent(scripted({"facts": [FACT]})[0], root, lake_context=ctx)
        assert any("lookup_name" in getattr(ts, "tools", {}) for ts in agent.toolsets)
        initial = ingest.ingest(ctx, paper, agent, 32768,
                                origin=f"https://arxiv.org/abs/{paper.stem}v1")
        assert not initial.checked.errors
    finally:
        ctx.lake.close()
    git("add", "kdb")
    git("commit", "-qm", "Initial library")
    assert kdb(initialized, "submission", "1", str(out)) == 0
    baseline = json.loads((out / "submission-1/receipt.json").read_text())
    ctx = KL.open_context(toml, root)
    try:
        facts = [dict(FACT, kind="result", entity="ExampleModel", sentence=q, quote=q, value=v, trials=100,
                      task="Pick and place", benchmark="LIBERO", suite="LIBERO-Long", embodiment="Franka Panda",
                      metric="success rate (%)") for q, v in zip(quotes, [53.7, 55.1])]
        done = ingest.ingest(ctx, held_out, ingest.make_agent(scripted({"facts": facts})[0]), 32768,
                             origin=f"https://arxiv.org/abs/{held_out.stem}v1")
        assert not done.checked.errors
        iris = [r[0] for r in ctx.lake.con.execute("SELECT iri FROM results ORDER BY value DESC").fetchall()]
        iri = compute(ctx, "difference", iris)
        value, inputs, code = ctx.lake.con.execute("SELECT value, inputs, code FROM computations WHERE iri=?", [iri]).fetchone()
        assert value == pytest.approx(1.4) and inputs == [x + "#value" for x in iris]
        assert "values[0] - values[1]" in code
        snapshot = ctx.lake.snapshot()
        assert compute(ctx, "difference", iris) == iri and ctx.lake.snapshot() == snapshot
        with pytest.raises(ValueError, match="distinct"):
            compute(ctx, "mean", iris * 2)
    finally:
        ctx.lake.close()
    git("add", "kdb")
    git("commit", "-qm", "Held-out paper")
    assert kdb(initialized, "submission", "1", str(tmp_path / "wrong-stage")) == 1
    assert kdb(initialized, "submission", "2", str(out)) == 0
    changes = json.loads((out / "submission-2/changes.json").read_text())
    assert changes["baseline"] == baseline
    assert len(changes["rows"]["papers"]["added"]) == 1
    assert len(changes["rows"]["results"]["added"]) == 2
    assert len(changes["candidates"]) == 1 and not changes["contested"]
    assert "byte-identical" in (out / "submission-2/findings.md").read_text()
    assert all(r["ok"] for r in json.loads((out / "submission-2/verification.json").read_text())["reports"])
