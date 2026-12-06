import pytest
from kdbagent import batch, ingest
from kdbagent.coverage import review_pages
from kdbagent.evidence import EvidenceError
from kdbagent.writer import fact_evidence, trial_quote
from kdb_tools.media import sha256_of
from test_extraction_agent import synthetic_pdf, RESULT_FACT, SECOND_PAGE_QUOTE


def test_checkpoint_provider_transition_requires_same_lake(tmp_path):
    old = {"team": "t", "catalog": "/lake", "iri_base": "iri", "base_url": "local", "model": "local", "context": 16000}
    new = dict(old, model="paid", base_url="openrouter", context=32000)
    path = tmp_path / "checkpoint.json"
    batch.atomic_json(path, {"identity": old, "papers": {"a": {"status": "complete"}}})
    state = batch.load_checkpoint(path, new, allow_model_change=True)
    assert state["identity"] == new
    assert state["papers"]["a"]["provider"]["model"] == "local"
    for key in ("team", "iri_base", "catalog"):
        with pytest.raises(batch.BatchError):
            batch.load_checkpoint(path, dict(new, **{key: "other"}), allow_model_change=True)


def test_trial_count_requires_separate_grounded_quote(synthetic_pdf):
    paper = ingest.Paper(synthetic_pdf, sha256_of(synthetic_pdf.read_bytes()))
    raw = dict(RESULT_FACT, trials=100)
    with pytest.raises(EvidenceError):
        trial_quote(ingest.ResultFact(**raw))
    fact = ingest.ResultFact(**raw, trials_evidence={"page": 2, "quote": SECOND_PAGE_QUOTE})
    refs = fact_evidence(paper, fact)
    assert [(ref.page, ref.quote) for ref in refs] == [(1, RESULT_FACT["quote"]), (2, SECOND_PAGE_QUOTE)]
    with pytest.raises(EvidenceError):
        trial_quote(fact.model_copy(update={"trials": 10}))


def test_review_selects_skips_and_partial_chunks():
    report = {"skipped": [{"page": 2, "kind": "training"}, {"page": 1, "kind": "benchmark"}],
              "chunks": [{"pages": [4], "recovery": {"partial": True}}, {"pages": [6, 7], "possible_truncation": True}]}
    assert review_pages(report) == {2, 4, 6, 7}
