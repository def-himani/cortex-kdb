"""Derived values from reviewed, comparable result rows."""

from hashlib import sha256
import json
import math
from statistics import fmean

from kdb_tools.actions.objects import UpsertObjects, read_row
from kdb_tools.tools import KdbTools

from .conflicts import evidence_list, result_key
from .resolution import VLA_CLASSES


def compute(ctx, operation: str, iris: list[str]) -> str:
    if operation not in ("difference", "mean"):
        raise ValueError("Choose difference or mean")
    if len(set(iris)) != len(iris) or len(iris) < 2 or (operation == "difference" and len(iris) != 2):
        raise ValueError("Use two distinct result IRIs for a difference or at least two for a mean")
    if operation == "mean":
        iris = sorted(iris)
    rows = [read_row(ctx, "results", iri) for iri in iris]
    if any(not row or not evidence_list(row) for row in rows):
        raise ValueError("Every input must identify a result with evidence")
    keys = [result_key(row) for row in rows]
    # Model can vary. Conditions, trials, metric and unit must agree.
    if any(key is None for key in keys) or len({key[1:] for key in keys}) != 1:
        raise ValueError("Inputs must have matching experimental conditions and metric")
    checked = KdbTools(ctx.root, ctx=ctx).check_pages([f"results/{iri}" for iri in iris])
    if checked.errors:
        raise ValueError("Input grounding or validation failed: " + "; ".join(e.message for e in checked.errors))

    values = [row["value"] for row in rows]
    if any(value is None or not math.isfinite(value) for value in values):
        raise ValueError("Each input must contain a finite reported value")
    if operation == "difference":
        value = values[0] - values[1]
        expression = "values[0] - values[1]"
    else:
        value = fmean(values)
        expression = "statistics.fmean(values)"
    if not math.isfinite(value):
        raise ValueError("The derived value is outside the numeric range")
    inputs = [iri + "#value" for iri in iris]
    identity = sha256(json.dumps([operation, inputs]).encode()).hexdigest()
    iri = ctx.iri_base + "computations/" + identity
    refs = []
    for row in rows:
        for ref in evidence_list(row):
            if ref not in refs:
                refs.append(ref)
    code = ("import statistics\n" if operation == "mean" else "") + f"values = {values!r}\nvalue = {expression}"
    params = {"class_iri": VLA_CLASSES + "computation", "rows": [{
        "iri": iri, "title": f"{operation.capitalize()} of " + ", ".join(r["title"] for r in rows),
        "inputs": inputs, "value": value, "code": code, "evidence": refs,
    }]}
    action = UpsertObjects()
    plan = action.dry_run(ctx, params)
    if plan.row_edits:
        action.submit(ctx, params, plan)
    return iri
