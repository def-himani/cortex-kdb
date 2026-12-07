"""Recover only complete, independently validated facts, never invent fields."""
import json

import pytest

from kdbagent.chunk_cache import ChunkCache, USAGE_KEYS
from kdbagent.recovery import observed_usage, select_valid_facts, recover_saved_failure
from test_starter import ctx, initialized, paper, project  # noqa: F401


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
    from test_starter import scripted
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
    monkeypatch.delenv("CORTEX_RECOVER_PARTIAL", raising=False)
    result = ingest.run_extraction_chunk(agent, chunk, "Extract supported facts.", pdf_sha256=sha, cache=cache)
    assert not result.cached
    assert result.recovery["partial"]
    assert len(result.output.facts) == 1
    assert result.output.facts[0].quote == FACT["quote"]
    path = cache.path(sha, [1], "Extract supported facts.")
    assert path.with_suffix(".failed.json").exists()
    assert cache.load(path)["recovery"]["partial"]


def test_unrecoverable_validation_failure_is_recorded_without_cache_success(tmp_path, monkeypatch):
    from fpdf import FPDF
    from kdb_tools.agent import Chunk
    from kdb_tools.media import sha256_of
    from kdbagent import ingest
    from test_starter import scripted

    paper = tmp_path / "unsupported.pdf"
    pdf = FPDF(unit="pt", format="letter")
    pdf.add_page()
    pdf.set_font("Helvetica", size=10)
    pdf.text(30, 60, "The original text does not support this claim.")
    pdf.output(str(paper))
    sha = sha256_of(paper.read_bytes())
    cache = ChunkCache(tmp_path / "cache", {"model": "scripted"})
    chunk = Chunk(paper, [1])
    unsupported = {
        "kind": "model", "entity": "UnsupportedModel",
        "sentence": "UnsupportedModel has a verified architecture.",
        "quote": "This fabricated sentence is absent.", "page": 1,
    }
    agent = ingest.make_agent(scripted({"facts": [unsupported]})[0])
    monkeypatch.delenv("CORTEX_RECOVER_PARTIAL", raising=False)

    result = ingest.run_extraction_chunk(
        agent, chunk, "Extract supported facts.", pdf_sha256=sha, cache=cache,
    )

    path = cache.path(sha, [1], "Extract supported facts.")
    assert result.output.facts == []
    assert result.failure["error_type"] == "UnexpectedModelBehavior"
    assert result.failure["validation_retries"]
    assert path.with_suffix(".failed.json").is_file()
    assert cache.load(path) is None


def test_ingestion_continues_after_failed_chunk_and_requires_review(ctx, tmp_path, monkeypatch):
    from fpdf import FPDF
    from kdb_tools.agent import Chunk
    from kdbagent import ingest

    paper = tmp_path / "2307.00001.pdf"
    quote = "NextPageModel is described on the second page."
    pdf = FPDF(unit="pt", format="letter")
    for text in ("First page has no safe facts.", quote):
        pdf.add_page()
        pdf.set_font("Helvetica", size=10)
        pdf.text(30, 60, text)
    pdf.output(str(paper))

    fact = ingest.Fact(
        kind="model", entity="NextPageModel", sentence=quote, quote=quote, page=2,
    )
    chunks = [(Chunk(paper, [1]), "first chunk"), (Chunk(paper, [2]), "second chunk")]
    runs = [
        ingest.ChunkRun(
            ingest.ChunkFacts(facts=[]), dict.fromkeys(USAGE_KEYS, 0),
            failure={"error_type": "UnexpectedModelBehavior", "reason": "validation failed"},
        ),
        ingest.ChunkRun(ingest.ChunkFacts(facts=[fact]), dict.fromkeys(USAGE_KEYS, 0)),
    ]
    processed = []

    monkeypatch.delenv("CORTEX_CHUNK_CACHE", raising=False)
    monkeypatch.setattr(ingest, "iter_pdf_chunks", lambda **_: iter(chunks))

    def run_chunk(_agent, chunk, _prompt, **_kwargs):
        processed.append(chunk.pages)
        return runs.pop(0)

    monkeypatch.setattr(ingest, "run_extraction_chunk", run_chunk)
    done = ingest.ingest(ctx, paper, object(), context=32768)

    assert processed == [[1], [2]]
    assert len(done.facts) == 1 and done.facts[0].entity == "NextPageModel"
    assert done.report()["failed_chunks"] == 1
    assert done.report()["requires_review"]


def test_permanent_chunk_error_is_not_swallowed(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from kdb_tools.agent import Chunk
    from kdb_tools.media import sha256_of
    from kdbagent import ingest

    paper = tmp_path / "permanent-error.pdf"
    paper.write_bytes(b"not read when the provider fails")
    error = RuntimeError("authentication failure")

    def fail(*_args, **_kwargs):
        raise error

    monkeypatch.delenv("CORTEX_RECOVER_PARTIAL", raising=False)
    with pytest.raises(RuntimeError, match="authentication failure"):
        ingest.run_extraction_chunk(
            SimpleNamespace(run_sync=fail), Chunk(paper, [1]), "prompt",
            pdf_sha256=sha256_of(paper.read_bytes()),
        )


@pytest.mark.parametrize(
    ("error", "error_type"),
    [
        ("Tool 'find_quote' exceeded max retries count of 2", "UnexpectedModelBehavior"),
        ("request exceeds the configured context budget", "PromptTooLong"),
    ],
)
def test_chunk_local_tool_and_context_failures_are_reported_without_cache(
    tmp_path, error, error_type,
):
    from types import SimpleNamespace

    from kdb_tools import guard
    from kdb_tools.agent import Chunk
    from kdb_tools.media import sha256_of
    from pydantic_ai.exceptions import UnexpectedModelBehavior
    from kdbagent import ingest

    paper = tmp_path / "paper.pdf"
    paper.write_bytes(b"local test input")
    exception = (
        UnexpectedModelBehavior(error)
        if error_type == "UnexpectedModelBehavior"
        else guard.PromptTooLong(error)
    )

    def fail(*_args, **_kwargs):
        raise exception

    result = ingest.run_extraction_chunk(
        SimpleNamespace(run_sync=fail), Chunk(paper, [1]), "prompt",
        pdf_sha256=sha256_of(paper.read_bytes()),
    )

    assert result.output.facts == []
    assert result.failure["error_type"] == error_type
    assert error in result.failure["reason"]


def test_prompt_budget_failure_sentinel_is_reported_and_later_chunk_runs(ctx, tmp_path, monkeypatch):
    from fpdf import FPDF
    from kdb_tools.agent import Chunk
    from kdbagent import ingest
    from kdbagent.chunking import ChunkingFailure
    from test_starter import FACT

    paper = tmp_path / "2307.00002.pdf"
    pdf = FPDF(unit="pt", format="letter")
    pdf.add_page()
    pdf.add_page()
    pdf.set_font("Helvetica", size=10)
    pdf.text(30, 60, FACT["quote"])
    pdf.output(str(paper))
    fact = ingest.Fact.model_validate(FACT)
    chunks = [
        (ChunkingFailure([1], "page exceeds prompt budget"), ""),
        (Chunk(paper, [2]), "second page"),
    ]
    monkeypatch.delenv("CORTEX_CHUNK_CACHE", raising=False)
    monkeypatch.setattr(ingest, "iter_pdf_chunks", lambda **_: iter(chunks))
    monkeypatch.setattr(
        ingest, "run_extraction_chunk",
        lambda *_args, **_kwargs: ingest.ChunkRun(
            ingest.ChunkFacts(facts=[fact]), dict.fromkeys(USAGE_KEYS, 0),
        ),
    )

    done = ingest.ingest(ctx, paper, object(), context=32768)

    assert done.report()["failed_chunks"] == 1
    assert done.report()["requires_review"]
    assert len(done.facts) == 1
    assert done.facts[0].quote == FACT["quote"]
