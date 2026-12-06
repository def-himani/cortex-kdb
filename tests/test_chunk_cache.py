"""Offline tests for local extraction cache persistence and isolation."""

import json

import pytest

from kdbagent.chunk_cache import ChunkCache, USAGE_KEYS


def test_cache_round_trip_and_separate_keys(tmp_path):
    cache = ChunkCache(tmp_path, {"model": "test", "schema": 1})
    path = cache.path("abc", [2], "page text")
    assert cache.load(path) is None
    usage = {key: 1 for key in USAGE_KEYS}
    output = {"facts": []}
    cache.save(path, output, usage)
    assert cache.load(path)["output"] == output
    assert cache.load(path)["usage"] == usage
    assert cache.path("abc", [3], "page text") != path
    assert cache.path("abc", [2], "changed text") != path
    assert cache.path("changed-pdf", [2], "page text") != path
    assert ChunkCache(tmp_path, {"model": "other", "schema": 1}).path("abc", [2], "page text") != path


def test_modified_cache_is_rejected(tmp_path):
    cache = ChunkCache(tmp_path, {})
    path = cache.path("abc", [1], "page")
    cache.save(path, {"facts": []}, {key: 0 for key in USAGE_KEYS})
    data = json.loads(path.read_text())
    data["output"]["facts"] = [{"changed": True}]
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="content mismatch"):
        cache.load(path)


def test_failure_does_not_create_success_cache(tmp_path):
    cache = ChunkCache(tmp_path, {})
    path = cache.path("abc", [1], "page")
    diagnostic = cache.failure(path, {"error": "invalid output"})
    assert diagnostic.exists()
    assert json.loads(diagnostic.read_text())["error"] == "invalid output"
    assert cache.load(path) is None


def test_validated_chunk_replay(tmp_path):
    from types import SimpleNamespace
    from kdb_tools.agent import Chunk
    from kdb_tools.media import sha256_of
    from kdbagent import ingest
    from test_starter import FACT, scripted
    from fpdf import FPDF

    paper = tmp_path / "test.pdf"
    pdf = FPDF(unit="pt", format="letter")
    pdf.add_page()
    pdf.set_font("Helvetica", size=10)
    pdf.text(30, 60, FACT["quote"])
    pdf.output(str(paper))

    cache = ChunkCache(tmp_path, {"model": "scripted"})
    chunk = Chunk(paper, [1])
    sha = sha256_of(paper.read_bytes())
    prompt = "Extract the fact."
    first = ingest.run_extraction_chunk(
        ingest.make_agent(scripted({"facts": [FACT]})[0]), chunk, prompt,
        pdf_sha256=sha, cache=cache,
    )
    assert not first.cached
    assert first.usage["requests"] >= 1

    def unexpected_call(*args, **kwargs):
        pytest.fail("A validated cached chunk should not call the model again")

    replay = ingest.run_extraction_chunk(
        SimpleNamespace(run_sync=unexpected_call), chunk, prompt,
        pdf_sha256=sha, cache=cache,
    )
    assert replay.cached
    assert replay.output == first.output
    assert replay.usage == {key: 0 for key in USAGE_KEYS}
    assert replay.original_usage == first.usage
