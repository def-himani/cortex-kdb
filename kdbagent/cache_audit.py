"""Read-only, exact-key replay planning and cross-page result review packets."""
from pathlib import Path

from kdb_tools.media import sha256_of

from . import ingest
from .chunking import iter_pdf_chunks
from .identity import acronym_aliases
from .resolution import ROBOTICS, ResolutionError, EntityResolver, normalize_name
from .writer import prepare_extracted_rows


CONDITION_PREFIXES = {
    "task": ROBOTICS + "tasks/",
    "benchmark": ROBOTICS + "benchmarks/",
    "suite": ROBOTICS + "benchmarks/",
    "embodiment": ROBOTICS + "embodiments/",
    "perturbation": ROBOTICS + "perturbations/",
}


def read_cached_paper(pdf: Path, context: int, cache, *, allow_partial=False):
    """Require every current cache key to exist and pass original validation.

    No fallback to inference, recovery, historical keys or cache modification.
    """
    digest = sha256_of(pdf.read_bytes())
    facts, chunks = [], []
    for chunk, prompt in iter_pdf_chunks(pdf, ingest.get_prompt_budget(context), pages_per_chunk=1):
        cached = ingest.load_validated_chunk(
            chunk, prompt, pdf_sha256=digest, cache=cache, allow_partial=allow_partial,
        )
        if cached is None:
            raise ValueError(f"Missing current cache for pages {chunk.pages}: "
                             f"{cache.path(digest, list(chunk.pages), prompt)}")
        facts.extend(cached.output.facts)
        chunks.append({"pages": list(chunk.pages), "facts": len(cached.output.facts),
                       "original_usage": cached.original_usage, "recovery": cached.recovery})
    if not chunks:
        raise ValueError("Paper has no readable pages")
    return digest, facts, chunks


def condition_review(fact, facts, terms):
    """Collect paper-wide context for review, without assigning conditions.

    Context quotes are candidates, not proof that they apply to this result.
    In particular an embodiment or suite elsewhere in the paper may refer
    to a different experiment. No values are filled or inferred here.
    """
    fields = {}
    for field, prefix in CONDITION_PREFIXES.items():
        value = getattr(fact, field, None)
        try:
            resolved = terms.resolve(value, prefix)
            status = "resolved" if resolved else "missing"
            fields[field] = {"reported": value, "status": status, "iri": resolved}
        except ResolutionError as error:
            fields[field] = {"reported": value, "status": "unresolved", "reason": str(error)}
    for field, row in fields.items():
        row["required"] = field != "perturbation"
    # Preserve all source facts and page numbers, including other measured
    # results. A similar value alone never establishes identity of conditions.
    related = [other.model_dump(mode="json") for other in facts if other is not fact]
    return {"result": fact.model_dump(mode="json"), "conditions": fields,
            "context_candidates": related,
            "candidate_terms": {name: sorted(iri for iri in terms.terms if iri.startswith(prefix))
                                for name, prefix in CONDITION_PREFIXES.items()},
            "review_required": True}


def audit(ctx, paper, facts, chunks):
    """Run the same writer preparation used for normal ingestion, never submit."""
    before = ctx.lake.snapshot()
    writer = prepare_extracted_rows(ctx, paper, facts)
    duplicates = []
    existing = EntityResolver(ctx)
    for fact in facts:
        if fact.kind != "model":
            continue
        aliases = acronym_aliases(fact.entity, fact.quote)
        if not aliases:
            continue
        matches = set()
        # Query the original live index, not staged in-memory changes.
        for alias in [fact.entity, *aliases]:
            matches.update(existing.index.get(("models", normalize_name(alias)), set()))
        if len(matches) > 1:
            item = {"rows": sorted(matches), "entity": fact.entity, "aliases": aliases,
                    "page": fact.page, "quote": fact.quote}
            if item not in duplicates:
                duplicates.append(item)
    if before != ctx.lake.snapshot():
        raise ValueError("Lake changed during audit; run against a stable snapshot")
    return {
        "arxiv_id": paper.arxiv_id, "sha256": paper.sha256, "snapshot": before,
        "new_model_requests": 0, "chunks": chunks,
        "facts": [fact.model_dump(mode="json") for fact in facts],
        "prepared_rows": {table: list(rows.values()) for table, rows in writer.rows.items()},
        "skipped": writer.skipped, "field_warnings": writer.field_warnings,
        "duplicate_candidates": duplicates,
        "result_review": [condition_review(fact, facts, writer.terms) for fact in facts
                          if fact.kind in {"result", "table_result"}],
        "notice": "Read-only proposed row patches; not submitted or final schema/semantic validation.",
    }
