# Offline protocol review

This is a local human-review workflow for previously verified cached table cells. It does not run an LLM. It is not an automated paper-ingestion or ontology-completion solution.

From the project directory:

```sh
CORTEX_PDF_PARSER=docling uv run --offline --no-sync python -m kdbagent.protocol_review \
  --report lake/reprocessing/offline-resolution-3kr1aoxb/report.json \
  --paper 2412.14058 --page 21
```

The supplied report has 35 rejected measurements, divided into five physical column groups of seven. The script re-reads the validated caches and selects exact matches only. A match with a report entry is not sufficient without local cache validation. It groups by physical column and protocol, because identical task labels can occur under distinct experimental conditions.

The tool displays the table locally, asks the reviewer to select the benchmark, suite, embodiment and task, and lists uniquely locatable local quotations mentioning the selected ontology term or alias. Longer quotations are searched when a repeated header is not uniquely locatable. Search results establish literal occurrence, not scientific applicability; the reviewer must confirm applicability. `? text` searches existing ontology labels; `+ literal name` proposes a new term with a literal, unique source quote. A new suite must have a known benchmark parent and a quote explicitly naming both. New benchmarks must first be registered separately. Enter `s` to skip a group that cannot be verified. Do not approve context simply because a label appears somewhere in the paper.

The script preserves numerical values, cell text, physical coordinates, printed model names, metric and perturbation. It requires explicit approval of the latter two and of the shared protocol. It uses existing SeedOntology, writer, annotation and validation actions. Existing resolved but unsupported labels can be corrected only with explicit human approval and new grounded evidence. It does not delete previous rows or caches or edit ingestion checkpoints. If conflicting interpretations already exist as database rows, separate reconciliation may be required. A newly seeded term may remain even if a later writer validation refuses the result group.

Syntax checked; physical grouping verified against the actual uploaded report. End-to-end execution against the user's local database and PDF is unverified. Actual recovered result count depends on available evidence and reviewer choices. No other table groups are recovered automatically by this tool.
