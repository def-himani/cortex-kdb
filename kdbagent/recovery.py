"""Recover independently validated facts from failed local model responses.

Never repair invented quotations or synthesize missing fields. Recovery is
explicitly opt-in, and every recovered chunk is marked as partial.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

from .chunk_cache import USAGE_KEYS
# cortex bounded extraction v1


def response_payloads(messages: list):
    """Yield complete JSON facts arrays from actual model responses only."""
    for number, message in enumerate(messages, 1):
        if not isinstance(message, dict) or message.get("kind") != "response":
            continue
        for part in message.get("parts", []):
            if not isinstance(part, dict):
                continue
            kind = part.get("part_kind")
            if kind == "tool-call":
                name = part.get("tool_name", "")
                if name != "final_result" and not name.startswith("final_result_"):
                    continue
                raw = part.get("args")
            elif kind == "text":
                raw = part.get("content")
                if isinstance(raw, str):
                    lines = raw.strip().splitlines()
                    if len(lines) >= 3 and lines[0].lower() in {"```json", "```"} and lines[-1] == "```":
                        raw = "\n".join(lines[1:-1])
            else:
                continue
            try:
                payload = json.loads(raw) if isinstance(raw, str) else raw
            except ValueError:
                continue  # Never guess missing JSON structure.
            if isinstance(payload, dict) and isinstance(payload.get("facts"), list):
                yield number, payload["facts"]


def select_valid_facts(messages: list, validate: Callable):
    """Use one response, not a union of contradictory retry attempts.

    validate(raw) returns a canonical JSON fact or raises ValueError.
    Prefer the response with most valid distinct facts; ties favor later output.
    """
    best = None
    attempts = []
    for number, raw_facts in response_payloads(messages):
        accepted = []
        rejected = []
        for index, raw in enumerate(raw_facts):
            try:
                fact = validate(raw)
            except ValueError as error:
                rejected.append({"index": index, "reason": str(error), "fact": raw})
                continue
            if fact not in accepted:
                accepted.append(fact)
        attempts.append({"message_index": number, "accepted": len(accepted),
                         "rejected": rejected})
        if accepted and (best is None or len(accepted) >= len(best[1])):
            best = (number, accepted, len(raw_facts))
    if best is None:
        return None
    number, accepted, original_count = best
    return {"facts": accepted}, {
        "partial": True, "selected_message_index": number,
        "accepted": len(accepted), "selected_response_facts": original_count,
        "attempts": attempts,
    }


def observed_usage(messages: list) -> dict:
    """Only usage present in captured responses; failed-run totals may be higher."""
    usage = {key: 0 for key in USAGE_KEYS}
    for message in messages:
        if not isinstance(message, dict) or message.get("kind") != "response":
            continue
        usage["requests"] += 1
        reported = message.get("usage") or {}
        for key in ("input_tokens", "output_tokens", "cache_read_tokens"):
            value = reported.get(key, 0)
            if type(value) is int and value >= 0:
                usage[key] += value
    return usage


def recover_saved_failure(chunk, cache, path: Path | None, *, report: dict | None = None):
    """Validate actual model output in a matching failure report. No inference."""
    from kdb_tools.agent import evidence, problems_with
    from .ingest import ChunkFacts, grouped_scope_errors, normalize_grouped_indices
    from .tables import TableResultFact, TableEvidenceError, locate_table_result
    from .evidence import EvidenceError, locate_quote_evidence
    from .writer import numeric_value_present, trial_quote, attributed_model
    from kdb_tools.media import sha256_of

    failure = path.with_suffix(".failed.json") if path is not None else None
    if report is None:
        if failure is None or not failure.is_file():
            return None
        report = json.loads(failure.read_text(encoding="utf-8"))
    if report.get("error_type") not in {"UnexpectedModelBehavior", "UsageLimitExceeded"} or report.get("pages") != list(chunk.pages):
        return None
    messages = report.get("messages")
    if not isinstance(messages, list):
        return None
    pdf_hash = sha256_of(chunk.document.read_bytes())

    def validate(raw):
        # The original discriminated union remains the final schema authority.
        output = ChunkFacts.model_validate({"facts": [raw]})
        output = normalize_grouped_indices(chunk, output)
        scope_errors = grouped_scope_errors(chunk, output.facts)
        if scope_errors:
            raise ValueError("; ".join(scope_errors))
        fact = output.facts[0]
        problems = problems_with(chunk, list(evidence(output)))
        if problems:
            raise ValueError("; ".join(problems))
        if fact.page not in chunk.pages:
            raise ValueError("Evidence outside the supplied pages")
        try:
            if fact.kind in ("result", "table_result"):
                citation = trial_quote(fact)
                if citation:
                    locate_quote_evidence(chunk.document, pdf_hash, citation.page, citation.quote)
            if isinstance(fact, TableResultFact):
                attributed_model(fact)
                locate_table_result(chunk.document, fact)
            else:
                locate_quote_evidence(chunk.document, pdf_hash, fact.page, fact.quote)
                if fact.kind == "result" and not numeric_value_present(fact.value, fact.quote):
                    raise ValueError("Result number absent from quotation")
        except (EvidenceError, TableEvidenceError) as error:
            raise ValueError(str(error)) from error
        return fact.model_dump(mode="json")

    recovered = select_valid_facts(messages, validate)
    if recovered is None:
        return None
    output, metadata = recovered
    metadata["source"] = failure.name if failure is not None else "captured failed response"
    metadata["usage_is_lower_bound"] = True
    if report.get("validation_retries"):
        metadata["reason"] = "bounded extraction ended before a complete validated response"
        metadata["error"] = report.get("error")
        metadata["validation_retries"] = report["validation_retries"]
    usage = observed_usage(messages)
    if cache is not None and path is not None:
        cache.save(path, output, usage, recovery=metadata)
    return ChunkFacts.model_validate(output), usage, metadata
