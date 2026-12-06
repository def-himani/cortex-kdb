"""Recover only complete, independently validated facts, never invent fields."""
import json

import pytest

from kdbagent.chunk_cache import ChunkCache, USAGE_KEYS
from kdbagent.recovery import observed_usage, select_valid_facts, recover_saved_failure


def response(facts):
    return {"kind": "response", "parts": [{"part_kind": "tool-call", "tool_name": "final_result",
                                            "args": {"facts": facts}}]}


def validate(item):
    if not isinstance(item, dict) or not item.get("ok"):
        raise ValueError("unsupported")
    return item


def test_select_best_single_response_and_reject_bad_facts():
    messages = [response([{"ok": 1}, {"bad": 1}, {"ok": 1}]), response([{"ok": 2}, {"ok": 3}, {"bad": 2}])]
    output, meta = select_valid_facts(messages, validate)
    assert output == {"facts": [{"ok": 2}, {"ok": 3}]}
    assert meta["partial"] and meta["accepted"] == 2
    assert len(meta["attempts"][0]["rejected"]) == 1
    assert meta["selected_message_index"] == 2


def test_never_salvage_retry_input_or_repair_invalid_json():
    messages = [{"kind": "request", "parts": response([{"ok": 1}])["parts"]},
                {"kind": "response", "parts": [{"part_kind": "text", "content": '{"facts":[{"ok":1}'}]}]
    assert select_valid_facts(messages, validate) is None
    assert select_valid_facts([response([{"bad": 1}])], validate) is None
    assert select_valid_facts([response([])], validate) is None


def test_usage_is_observed_only():
    message = response([])
    message["usage"] = {"input_tokens": 100, "output_tokens": 20, "cache_read_tokens": 10}
    usage = observed_usage([message, {"kind": "request"}, response([])])
    assert usage == {"input_tokens": 100, "output_tokens": 20, "cache_read_tokens": 10,
                     "requests": 2, "tool_calls": 0}


def test_recovery_metadata_preserves_old_cache_compatibility(tmp_path):
    cache = ChunkCache(tmp_path, {})
    path = cache.path("abc", [1], "prompt")
    usage = dict.fromkeys(USAGE_KEYS, 0)
    cache.save(path, {"facts": []}, usage)
    assert "recovery" not in cache.load(path)
    cache.save(path, {"facts": [{"ok": 1}]}, usage, recovery={"partial": True})
    assert cache.load(path)["recovery"]["partial"]
    entry = json.loads(path.read_text())
    entry["recovery"]["extra"] = True
    path.write_text(json.dumps(entry))
    with pytest.raises(ValueError, match="content mismatch"):
        cache.load(path)


def test_recover_real_pdf_and_replay(tmp_path, monkeypatch):
    from fpdf import FPDF
    from kdb_tools.agent import Chunk
    from kdb_tools.media import sha256_of
    from types import SimpleNamespace
    from kdbagent import ingest
    from test_starter import FACT

    paper = tmp_path / "test.pdf"
    pdf = FPDF(unit="pt", format="letter")
    pdf.add_page()
    pdf.set_font("Helvetica", size=10)
    pdf.text(30, 60, FACT["quote"])
    pdf.output(str(paper))
    sha = sha256_of(paper.read_bytes())
    cache = ChunkCache(tmp_path, {"model": "scripted"})
    path = cache.path(sha, [1], "prompt")
    messages = [response([FACT, {**FACT, "quote": "Fabricated text"}, {**FACT, "page": 2}, {"kind": "result"}])]
    cache.failure(path, {"error_type": "UnexpectedModelBehavior", "pages": [1], "messages": messages})
    output, usage, metadata = recover_saved_failure(Chunk(paper, [1]), cache, path)
    assert len(output.facts) == 1
    assert metadata["accepted"] == 1 and len(metadata["attempts"][0]["rejected"]) == 3
    assert cache.load(path)["recovery"]["partial"]
    monkeypatch.setenv("CORTEX_RECOVER_PARTIAL", "1")
    def unexpected(*args, **kwargs):
        pytest.fail("Should reuse cache without a model call")
    result = ingest.run_extraction_chunk(SimpleNamespace(run_sync=unexpected), Chunk(paper, [1]), "prompt",
                                         pdf_sha256=sha, cache=cache)
    assert result.cached and result.recovery["partial"] and result.output == output
    assert result.usage == dict.fromkeys(USAGE_KEYS, 0)


def test_recover_after_actual_scripted_validation_failure(tmp_path, monkeypatch):
    from fpdf import FPDF
    from kdb_tools.agent import Chunk
    from kdb_tools.media import sha256_of
    from kdbagent import ingest
    from test_starter import FACT, scripted

    paper = tmp_path / "test.pdf"
    pdf = FPDF(unit="pt", format="letter")
    pdf.add_page()
    pdf.set_font("Helvetica", size=10)
    pdf.text(30, 60, FACT["quote"])
    pdf.output(str(paper))
    sha = sha256_of(paper.read_bytes())
    cache = ChunkCache(tmp_path, {"model": "scripted"})
    chunk = Chunk(paper, [1])
    invalid = {**FACT, "quote": "Fabricated text"}
    agent = ingest.make_agent(scripted({"facts": [FACT, invalid]})[0])
    monkeypatch.setenv("CORTEX_RECOVER_PARTIAL", "1")
    result = ingest.run_extraction_chunk(agent, chunk, "Extract supported facts.", pdf_sha256=sha, cache=cache)
    assert not result.cached
    assert result.recovery["partial"]
    assert len(result.output.facts) == 1
    assert result.output.facts[0].quote == FACT["quote"]
    path = cache.path(sha, [1], "Extract supported facts.")
    assert path.with_suffix(".failed.json").exists()
    assert cache.load(path)["recovery"]["partial"]
