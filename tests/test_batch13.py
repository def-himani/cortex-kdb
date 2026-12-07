"""Integration tests against the starter's temporary local lake."""
from types import SimpleNamespace
import pytest

from kdb_tools.media import sha256_of
from kdbagent import ingest
from kdbagent.cache_audit import audit, read_cached_paper
from kdbagent.chunk_cache import ChunkCache, USAGE_KEYS
from kdbagent.chunking import iter_pdf_chunks
from kdbagent.resolution import ROBOTICS, TermResolver, ResolutionError
from test_ingestion_reliability import synthetic_paper
from test_starter import paper, project, initialized, ctx  # noqa: F401


def model(name, quote):
    return {"kind": "model", "entity": name, "quote": quote, "sentence": quote, "page": 1}


def test_acronym_definition_processed_before_short_name(ctx):
    quotes = ["MCIL is a baseline.", "We evaluate multi-context imitation learning (MCIL)."]
    path = synthetic_paper(ctx, quotes)
    facts = ingest.ChunkFacts.model_validate({"facts": [model("MCIL", quotes[0]),
        model("multi-context imitation learning (MCIL)", quotes[1])] }).facts
    registered = ingest.register(ctx, path)
    done = ingest.write_rows(ctx, registered, facts)
    assert not done.skipped
    rows = ctx.lake.con.execute("SELECT title, aliases FROM models").fetchall()
    assert len(rows) == 1
    assert "MCIL" in rows[0][1]
    assert not ingest.check(ctx, done.touched).errors


def test_missing_cache_never_falls_back(tmp_path):
    from fpdf import FPDF
    pdf = tmp_path / "paper.pdf"
    document = FPDF(unit="pt", format="letter")
    document.add_page()
    document.set_font("Helvetica", size=10)
    document.text(30, 60, "MCIL is a baseline.")
    document.output(str(pdf))
    cache = ChunkCache(tmp_path / "cache", {"model": "test"})
    with pytest.raises(ValueError, match="Missing validated compatible cache"):
        read_cached_paper(pdf, 32768, cache)
    assert not cache.directory.exists()
    digest = sha256_of(pdf.read_bytes())
    [(chunk, prompt)] = list(iter_pdf_chunks(pdf, ingest.get_prompt_budget(32768), pages_per_chunk=1))
    path = cache.path(digest, list(chunk.pages), prompt)
    cache.save(path, {"facts": [model("MCIL", "MCIL is a baseline.")]},
               {key: 0 for key in USAGE_KEYS})
    actual_digest, facts, chunks = read_cached_paper(pdf, 32768, cache)
    assert actual_digest == digest and len(facts) == len(chunks) == 1


@pytest.mark.parametrize("old_hash", [
    "3fb22c04fb46f0cf6b08d325ac1eea8065ed5d0837c9ab52f3e3b65bad033055",
    "b100b30a7906b18dcad58e341f2753d5b2fbf2408df0f9a7510258943ece85dd",
])
def test_cached_paper_uses_validated_legacy_key_lookup(tmp_path, old_hash):
    from fpdf import FPDF

    pdf = tmp_path / "paper.pdf"
    document = FPDF(unit="pt", format="letter")
    document.add_page()
    document.set_font("Helvetica", size=10)
    document.text(30, 60, "MCIL is a baseline.")
    document.output(str(pdf))
    digest = sha256_of(pdf.read_bytes())
    current = ChunkCache(tmp_path / "cache", {
        "model": "test", "table_validator_sha256": "current",
        "table_geometry_sha256": "current-geometry",
    })
    legacy = ChunkCache(tmp_path / "cache", {
        "model": "test", "table_validator_sha256": old_hash,
    })
    [(chunk, prompt)] = list(iter_pdf_chunks(
        pdf, ingest.get_prompt_budget(32768), pages_per_chunk=1,
    ))
    legacy.save(
        legacy.path(digest, list(chunk.pages), prompt),
        {"facts": [model("MCIL", "MCIL is a baseline.")]},
        {key: 0 for key in USAGE_KEYS},
    )

    actual_digest, facts, chunks = read_cached_paper(pdf, 32768, current)

    assert actual_digest == digest
    assert len(facts) == len(chunks) == 1
    assert chunks[0]["original_usage"] == {key: 0 for key in USAGE_KEYS}


def test_audit_does_not_write_rows_or_annotations(ctx):
    path = synthetic_paper(ctx, ["MCIL is a baseline."])
    facts = ingest.ChunkFacts.model_validate({"facts": [model("MCIL", "MCIL is a baseline.")]}).facts
    before = ctx.lake.snapshot()
    report = audit(ctx, ingest.Paper(path, sha256_of(path.read_bytes())), facts, [])
    assert report["new_model_requests"] == 0
    assert len(report["prepared_rows"]["models"]) == 1
    assert ctx.lake.snapshot() == before
    assert ctx.lake.con.execute("SELECT count(*) FROM models").fetchone()[0] == 0
    assert not (ctx.root / "annotated" / path.name).exists()


def test_ontology_formatting_not_semantic_guess():
    terms = TermResolver.__new__(TermResolver)
    iri = ROBOTICS + "tasks/long-horizon-manipulation"
    terms.terms = {iri}
    terms.index = {"long-horizon-manipulation": {iri}}
    assert terms.resolve("long horizon manipulation", ROBOTICS + "tasks/") == iri
    with pytest.raises(ResolutionError):
        terms.resolve("short horizon tasks", ROBOTICS + "tasks/")


def test_duplicate_candidate_is_not_merged_in_live_lake(ctx):
    quotes = ["MCIL is a baseline.", "The multi-context imitation learning approach is a baseline.",
              "We evaluate multi-context imitation learning (MCIL)."]
    path = synthetic_paper(ctx, quotes)
    registered = ingest.register(ctx, path)
    long = "multi-context imitation learning (MCIL)"
    old = ingest.ChunkFacts.model_validate({"facts": [model("MCIL", quotes[0]),
                                                      model(long, quotes[1])] }).facts
    done = ingest.write_rows(ctx, registered, old)
    assert not done.skipped
    assert ctx.lake.con.execute("SELECT count(*) FROM models").fetchone()[0] == 2
    facts = ingest.ChunkFacts.model_validate({"facts": [model(long, quotes[2])] }).facts
    before = ctx.lake.snapshot()
    report = audit(ctx, registered, facts, [])
    assert len(report["duplicate_candidates"]) == 1
    assert "multiple models rows" in report["skipped"][0]["reason"]
    assert ctx.lake.snapshot() == before
    assert ctx.lake.con.execute("SELECT count(*) FROM models").fetchone()[0] == 2


def test_dataset_unknown_annotation_label_preserves_evidence_not_term(ctx):
    from kdb_tools.report import Report
    from kdb_tools.seed import seed_action
    from kdbagent.resolution import DATASETS
    quotes = ["ExampleSet contains human demonstrations.",
              "ExampleSet uses crowd-sourced language annotations."]
    path = synthetic_paper(ctx, quotes)
    spec = {"domain": "datasets", "base_iri": DATASETS, "title": "Datasets", "description": "Test terms.",
            "papers": {"test": path.stem}, "terms": [
                {"slug": "human-collected", "kind": "collection", "pref_label": "Human-collected",
                 "scope": [{"text": "Collection by people.", "quote": {"paper": "test", "page": 1, "text": quotes[0]}}]},
            ]}
    report = Report("test", extra={"written": [], "terms": 0, "types": 0})
    seed_action(ctx, "datasets", spec, report)
    assert not report.findings
    # The unresolved annotation fact comes first; known collection must be processed first.
    raw = [dict(model("ExampleSet", quote), kind="dataset", collection=[label])
           for quote, label in [(quotes[1], "Crowd-sourced"), (quotes[0], "Human-collected")]]
    facts = ingest.ChunkFacts.model_validate({"facts": raw}).facts
    done = ingest.write_rows(ctx, ingest.register(ctx, path), facts)
    assert not done.skipped
    assert len(done.field_warnings) == 1
    assert done.field_warnings[0]["term"] == "Crowd-sourced"
    assert ctx.lake.con.execute("SELECT collection FROM datasets").fetchall() == [([DATASETS + "collection/human-collected"],)]
    description, = ctx.lake.con.execute("SELECT description FROM datasets").fetchone()
    assert quotes[1] in description
    assert not ingest.check(ctx, done.touched).errors
