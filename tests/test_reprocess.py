"""Offline cache migration must never fall back to inference."""

import json

from kdb_tools.media import sha256_of
from kdbagent import ingest, reprocess, lake
from kdbagent.chunk_cache import ChunkCache, USAGE_KEYS
from test_starter import paper, project, initialized, FACT, kdb, seed_robotics_terms, RESULT_QUOTE


def save_cache(project, paper, facts, identity=None, recovery=None):
    cache = ChunkCache(project / "lake" / "chunk-cache", identity or {"schema": "old"})
    path = cache.path(sha256_of(paper.read_bytes()), [1], "historical prompt")
    cache.save(path, {"facts": facts}, dict.fromkeys(USAGE_KEYS, 0), recovery=recovery)
    return path


def test_replays_old_keys_preserves_cache_and_checkpoints(initialized, project, paper, monkeypatch):
    ctx = lake.open_context(project / "kdb.toml", project / "kdb")
    try:
        seed_robotics_terms(ctx)
        ingest.write_rows(ctx, ingest.register(ctx, paper), [])
    finally:
        ctx.lake.close()
    result = {
        "kind": "result", "entity": "OpenVLA", "page": 1,
        "sentence": RESULT_QUOTE, "quote": RESULT_QUOTE,
        "value": 53.7, "metric": "success rate (%)", "task": "Pick and place",
        "benchmark": "LIBERO", "suite": "LIBERO-Long", "embodiment": "Franka Panda",
    }
    saved = save_cache(project, paper, [FACT, result])
    checkpoint = project / "lake" / "ingestion-checkpoint.json"
    checkpoint.write_text('{"original": true}')
    original = saved.read_bytes(), checkpoint.read_bytes()
    monkeypatch.setattr(reprocess, "PAPERS", {paper.stem: {
        "sha256": sha256_of(paper.read_bytes()), "version": "v1",
    }})

    def forbid(*args, **kwargs):
        raise AssertionError("Offline replay attempted inference")

    monkeypatch.setattr(ingest, "make_agent", forbid)
    monkeypatch.setattr(ingest, "run_extraction_chunk", forbid)
    assert kdb(project, "reprocess-cached") == 0
    reports = list((project / "lake" / "reprocessing").glob("*/report.json"))
    report = json.loads(reports[0].read_text())
    assert report["delta"]["models"] == 1
    assert report["delta"]["results_with_required_conditions"] == 1
    assert report["delta"]["evidence_entries"] >= 2
    assert report["new_model_requests"] == 0
    assert report["validation_errors"] == []
    assert (saved.read_bytes(), checkpoint.read_bytes()) == original
    assert kdb(project, "reprocess-cached") == 0
    reports = [json.loads(path.read_text()) for path in (project / "lake" / "reprocessing").glob("*/report.json")]
    assert any(all(value == 0 for value in item["delta"].values()) for item in reports)


def test_rejects_corruption_and_unsupported_facts(project, paper):
    invalid = {**FACT, "quote": "This quotation does not exist."}
    good = save_cache(project, paper, [FACT, invalid], recovery={"partial": True})
    corrupt = save_cache(project, paper, [FACT], identity={"schema": "other"})
    payload = json.loads(corrupt.read_text())
    payload["output"]["facts"] = []
    corrupt.write_text(json.dumps(payload))
    _, facts, report = reprocess.read_saved_facts(paper, good.parents[1])
    assert len(facts) == 1
    assert len(report["rejected"]) == 2
    assert report["entries"][0]["partial"] is True
    assert report["missing_complete_cache_pages"] == [1]
