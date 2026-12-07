import pytest
from fpdf import FPDF

from kdb_tools.media import sha256_of
from kdbagent import ingest
from kdbagent.cache_audit import audit
from kdbagent.coverage import show_coverage
from kdbagent.resolution import DATASETS, ResolutionError
from kdbagent.writer import EvidenceError, fact_key
from test_starter import ctx, initialized, paper, project, seed_robotics_terms  # noqa: F401


CONTEXT_QUOTE = (
    "We evaluate pick and place on the LIBERO benchmark and LIBERO-Long suite "
    "using the Franka Panda robot."
)
RESULT_QUOTE = "ExampleModel achieves a success rate of 53.9%."


def two_page_paper(ctx):
    path = ctx.root / "papers" / "2300.00002.pdf"
    pdf = FPDF(unit="pt", format="letter")
    for text in (CONTEXT_QUOTE, RESULT_QUOTE):
        pdf.add_page()
        pdf.set_font("Helvetica", size=10)
        pdf.text(30, 60, text)
    pdf.set_title("Cross-page context test")
    pdf.output(str(path))
    return path


def test_reviewed_cross_page_conditions_prepare_grounded_results_without_writes(ctx, paper):
    seed_robotics_terms(ctx)
    path = two_page_paper(ctx)
    fact = ingest.ResultFact(
        kind="result", entity="ExampleModel", sentence=RESULT_QUOTE,
        quote=RESULT_QUOTE, page=2, value=53.9, metric="success rate (%)",
    )
    fields = {
        "task": "Pick and place",
        "benchmark": "LIBERO",
        "suite": "LIBERO-Long",
        "embodiment": "Franka Panda",
    }
    resolutions = [{
        "fact_key": fact_key(fact),
        "fields": {
            key: {"value": value, "page": 1, "quote": CONTEXT_QUOTE}
            for key, value in fields.items()
        },
    }]
    before = ctx.lake.snapshot()

    report = audit(
        ctx, ingest.Paper(path, sha256_of(path.read_bytes())), [fact], [],
        context_resolutions=resolutions,
    )

    assert len(report["prepared_rows"]["results"]) == 1
    row = report["prepared_rows"]["results"][0]
    assert row["task"].endswith("/tasks/pick-and-place")
    assert row["benchmark"].endswith("/benchmarks/libero")
    assert row["suite"].endswith("/benchmarks/libero-long")
    assert row["embodiment"].endswith("/embodiments/franka-panda")
    assert {item["page"] for item in row["evidence"]} == {1, 2}
    assert len(report["context_resolutions"]) == 4
    assert report["new_model_requests"] == 0
    assert ctx.lake.snapshot() == before
    assert ctx.lake.con.execute("SELECT count(*) FROM results").fetchone()[0] == 0
    assert not (ctx.root / "annotated" / path.name).exists()


def test_context_resolution_rejects_ungrounded_quotes_and_unseeded_terms(ctx, paper):
    seed_robotics_terms(ctx)
    path = two_page_paper(ctx)
    fact = ingest.ResultFact(
        kind="result", entity="ExampleModel", sentence=RESULT_QUOTE,
        quote=RESULT_QUOTE, page=2, value=53.9, metric="success rate (%)",
    )
    bad_quote = [{
        "fact_key": fact_key(fact),
        "fields": {"benchmark": {
            "value": "LIBERO", "page": 1, "quote": "The benchmark is used for evaluation.",
        }},
    }]
    with pytest.raises(EvidenceError, match="Quote not found"):
        audit(ctx, ingest.Paper(path, sha256_of(path.read_bytes())), [fact], [],
              context_resolutions=bad_quote)

    unseeded = [{
        "fact_key": fact_key(fact),
        "fields": {"benchmark": {
            "value": "Unlisted benchmark", "page": 1, "quote": CONTEXT_QUOTE,
        }},
    }]
    with pytest.raises(ResolutionError, match="Unknown ontology term"):
        audit(ctx, ingest.Paper(path, sha256_of(path.read_bytes())), [fact], [],
              context_resolutions=unseeded)


def test_term_resolution_accepts_team_extension_and_scopes_suites_to_benchmark(ctx):
    from kdb_tools.report import Report
    from kdb_tools.seed import seed_action
    from kdbagent.resolution import ROBOTICS, TermResolver

    seed_robotics_terms(ctx)
    path = two_page_paper(ctx)
    spec = {
        "domain": "team-7-robotics",
        "title": "Team 7 robotics extensions",
        "base_iri": "https://kdb.aegean.ai/vla/team-7/robotics/",
        "extends": ["robotics"],
        "papers": {"review": path.stem},
        "terms": [
            {
                "slug": "test-benchmark",
                "kind": "benchmarks",
                "pref_label": "Test Benchmark",
                "scope": [{
                    "text": "A test evaluation protocol.",
                    "quote": {"paper": "review", "page": 1, "text": CONTEXT_QUOTE},
                }],
            },
            {
                "slug": "test-suite",
                "kind": "benchmarks",
                "pref_label": "Test Suite",
                "alt_labels": ["LIBERO-Long suite"],
                "broader": ["test-benchmark"],
                "scope": [{
                    "text": "A test subset within the evaluation protocol.",
                    "quote": {"paper": "review", "page": 1, "text": CONTEXT_QUOTE},
                }],
            },
        ],
    }
    report = Report("test", extra={"written": [], "terms": 0, "types": 0})
    seed_action(ctx, "team-7-robotics", spec, report)
    assert report.errors == 0

    resolver = TermResolver(ctx.root)
    benchmark = resolver.resolve("Test Benchmark", ROBOTICS + "benchmarks/")
    suite = resolver.resolve("Test Suite", ROBOTICS + "benchmarks/")
    assert benchmark == "https://kdb.aegean.ai/vla/team-7/robotics/benchmarks/test-benchmark"
    assert suite == "https://kdb.aegean.ai/vla/team-7/robotics/benchmarks/test-suite"
    assert resolver.resolve_suite("LIBERO-Long suite", benchmark, ROBOTICS + "benchmarks/") == suite
    assert resolver.resolve_suite("LIBERO-Long suite", suite, ROBOTICS + "benchmarks/") is None


def test_cache_audit_keeps_unresolved_result_conditions_rejected(ctx):
    from test_ingestion_reliability import synthetic_paper

    line = "ExampleModel achieves a success rate of 53.9%."
    path = synthetic_paper(ctx, [line])
    fact = ingest.ResultFact(
        kind="result", entity="ExampleModel", sentence=line, quote=line,
        page=1, value=53.9, metric="success rate (%)",
    )
    report = audit(ctx, ingest.Paper(path, sha256_of(path.read_bytes())), [fact], [])
    assert report["prepared_rows"]["results"] == []
    assert any("Missing required result conditions" in item["reason"] for item in report["skipped"])


def test_reviewed_dataset_collection_and_training_role_remain_evidence_bound(ctx, paper):
    from kdb_tools.report import Report
    from kdb_tools.seed import seed_action

    path = two_page_paper(ctx)
    collection_quote = "ExampleDataset demonstrations were collected by teleoperation."
    training_quote = "ExampleModel was pretrained on ExampleDataset."
    pdf = FPDF(unit="pt", format="letter")
    pdf.add_page()
    pdf.set_font("Helvetica", size=10)
    pdf.text(30, 60, collection_quote)
    pdf.text(30, 80, training_quote)
    pdf.output(str(path))
    spec = {
        "domain": "datasets", "base_iri": DATASETS, "title": "Datasets",
        "description": "Review fixture terms.", "papers": {"review": path.stem},
        "terms": [
            {"slug": "teleoperation", "kind": "collection", "pref_label": "Teleoperation",
             "scope": [{"text": "Data collected by teleoperation.",
                        "quote": {"paper": "review", "page": 1, "text": collection_quote}}]},
            {"slug": "pretraining", "kind": "roles", "pref_label": "Pretraining",
             "alt_labels": ["pretrained on"],
             "scope": [{"text": "A model training role.",
                        "quote": {"paper": "review", "page": 1, "text": training_quote}}]},
        ],
    }
    seed_action(ctx, "datasets", spec, Report("test", extra={"written": [], "terms": 0, "types": 0}))
    dataset = ingest.Fact(
        kind="dataset", entity="ExampleDataset", sentence=collection_quote,
        quote=collection_quote, page=1,
    )
    training = ingest.TrainingFact(
        kind="training", entity="ExampleModel", dataset="ExampleDataset",
        sentence=training_quote, quote=training_quote, page=1,
    )
    resolutions = [
        {"fact_key": fact_key(dataset), "fields": {"collection": {
            "value": "Teleoperation", "page": 1, "quote": collection_quote,
        }}},
        {"fact_key": fact_key(training), "fields": {"role": {
            "value": "Pretraining", "page": 1, "quote": training_quote,
        }}},
    ]

    report = audit(
        ctx, ingest.Paper(path, sha256_of(path.read_bytes())), [training, dataset], [],
        context_resolutions=resolutions,
    )

    assert len(report["prepared_rows"]["datasets"]) == 1
    assert len(report["prepared_rows"]["trained_on"]) == 1
    assert report["skipped"] == []
    assert {item["page"] for item in report["prepared_rows"]["trained_on"][0]["evidence"]} == {1}
    assert ctx.lake.con.execute("SELECT count(*) FROM trained_on").fetchone()[0] == 0


def test_coverage_separates_rejections_recovery_and_targeted_reviews(tmp_path, capsys):
    import json

    path = tmp_path / "checkpoint.json"
    path.write_text(json.dumps({"papers": {"2307.15818": {
        "status": "complete",
        "report": {
            "facts": 8, "prepared_facts": 5, "rejected_facts": 1, "non_row_facts": 2,
            "partial_chunks": 1, "touched_rows": ["trained_on/example", "results/example"],
            "skipped": [
                {"kind": "benchmark", "page": 3,
                 "reason": "Benchmark facts are ontology-only in the current schema"},
                {"kind": "result", "page": 7, "reason": "Missing required result conditions"},
            ],
            "chunks": [
                {"pages": [9], "recovery": {"partial": True}},
                {"pages": [11], "failure": {"error_type": "UnexpectedModelBehavior"}},
            ],
        },
        "review": {"rows_written": 1, "skipped": 0, "pages": [7]},
    }}}))

    show_coverage(path, "2307.15818")

    output = capsys.readouterr().out
    assert "Prepared" in output and "Rejected" in output
    assert "unresolved pages: 7, 9, 11" in output
    assert "intentionally non-row facts: 2" in output
    assert "Latest targeted review:" in output
