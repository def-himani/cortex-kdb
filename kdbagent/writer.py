"""Convert extracted facts into grounded DuckLake rows."""

from hashlib import sha256

import json
import logging
import re

import pdfplumber

from kdb_tools.actions.objects import UpsertObjects, read_row
from kdb_tools.validate import normalize_name as profile_name

from .library import PAPERS
from .conflicts import result_candidates
from .identity import acronym_aliases

from .evidence import (
    EvidenceError,
    locate_quote_evidence,
    locate_table_evidence,
    annotate_and_register,
)

from .tables import TableResultFact, TableEvidenceError

from .resolution import (
    ROBOTICS,
    DATASETS,
    VLA_DATASETS,
    VLA_CLASSES,
    ResolutionError,
    TermResolver,
    EntityResolver,
    normalize_name,
    entity_iri,
)


logger = logging.getLogger(__name__)


TABLE_CLASSES = {
    "papers": "paper",
    "models": "model",
    "datasets": "dataset",
    "trained_on": "trained-on",
    "results": "result",
}


def stable_id(*parts) -> str:
    """Generate a deterministic identifier for a relationship or result."""

    text = json.dumps(
        parts,
        sort_keys=True,
        ensure_ascii=False,
    )

    return sha256(text.encode("utf-8")).hexdigest()


def fact_key(fact) -> str:
    """Stable key for matching an explicit review to one cached fact."""
    identity = {
        key: getattr(fact, key, None)
        for key in ("kind", "entity", "page", "quote", "value", "metric",
                    "dataset", "table", "row", "column")
        if hasattr(fact, key)
    }
    return stable_id("fact", identity)


def unique_items(items: list) -> list:
    """Remove duplicates while preserving existing list order."""

    result = []

    for item in items:

        if item not in result:
            result.append(item)

    return result


def existing_evidence(row: dict) -> list:
    """Read evidence from a previously stored database row."""

    evidence = row.get("evidence") or []

    if isinstance(evidence, str):
        return json.loads(evidence)

    return evidence


def paper_metadata(paper) -> dict:
    """Read available PDF title metadata."""

    entry = PAPERS.get(paper.arxiv_id)
    if entry and entry["sha256"] == paper.sha256:
        title = entry["title"]
    else:
        with pdfplumber.open(paper.pdf) as document:
            title = (document.metadata or {}).get("Title")

    if not isinstance(title, str) or not title.strip():
        title = f"arXiv:{paper.arxiv_id}"

    return {
        "title": title.strip(),
        "arxiv_id": paper.arxiv_id,
        "media": paper.sha256,
        "version": paper.version,
    }


def trial_quote(fact):
    """Require an explicit count of attempts in the evidence for this result."""
    citation = fact.trials_evidence
    if fact.trials is None:
        if citation is not None:
            raise EvidenceError("Trial evidence supplied without a count")
        return None
    text = citation.quote if citation else getattr(fact, "quote", "")
    count = rf"(?<![\d.]){fact.trials}(?![\d.])"
    units = r"(?:trials?|episodes?|rollouts?|attempts?|repetitions?|runs?|evaluations?)"
    qualifier = r"(?:independent |evaluation |test |successful |robot )?"
    if not re.search(rf"{count}\s+{qualifier}{units}\b|\b{units}\s*[:=]\s*{count}", text.replace(",", ""), re.I):
        raise EvidenceError(f"Missing quotation establishing {fact.trials} trials. Cite the count or omit it.")
    return citation


def attributed_model(fact):
    if not isinstance(fact, TableResultFact) or not (fact.attributed_model or fact.attribution_evidence):
        return fact.entity
    if normalize_name(fact.entity) not in {"ours", "our model", "our method", "proposed model", "this work"}:
        raise EvidenceError("A named table row must retain its printed model name")
    name, citation = fact.attributed_model, fact.attribution_evidence
    if not name or not citation:
        raise EvidenceError("An anonymous table row needs both a model name and an attribution quote")
    quote = " ".join(citation.quote.split())
    if (not re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", quote, re.I)
            or not re.search(r"\b(our|ours|we|this work)\b", quote, re.I)):
        raise EvidenceError("The attribution quotation must identify the authors' method by name")
    return name


def fact_evidence(paper, fact):
    """Resolve an extracted fact to its source evidence."""

    if isinstance(fact, TableResultFact):

        attributed_model(fact)
        refs = locate_table_evidence(paper.pdf, paper.sha256, fact)
        if fact.attribution_evidence:
            quote = fact.attribution_evidence
            refs.append(locate_quote_evidence(paper.pdf, paper.sha256, quote.page, quote.quote))
    else:
        refs = [locate_quote_evidence(paper.pdf, paper.sha256, fact.page, fact.quote)]
    if fact.kind in ("result", "table_result"):
        for quote in fact.condition_evidence:
            ref = locate_quote_evidence(paper.pdf, paper.sha256, quote.page, quote.quote)
            if ref not in refs:
                refs.append(ref)
        citation = trial_quote(fact)
        if citation:
            ref = locate_quote_evidence(paper.pdf, paper.sha256, citation.page, citation.quote)
            if ref not in refs:
                refs.append(ref)
    return refs


def numeric_value_present(value: float, text: str) -> bool:
    """Check that a reported numerical value occurs in prose."""

    text = text.replace("−", "-")

    numbers = re.findall(
        r"(?<![\w.,])[+-]?(?:\d{1,3}(?:,\d{3})+|\d+|(?=\.\d))"
        r"(?:\.\d+)?(?:[eE][+-]?\d+)?(?!\d|[.,]\d)",
        text,
    )

    return any(
        float(number.replace(",", "")) == value
        for number in numbers
    )


def resolve_conditions(resolver, fact) -> dict:
    """Convert reported result conditions to ontology IRIs."""

    prefix = ROBOTICS + "benchmarks/"
    benchmark = resolver.resolve(fact.benchmark, prefix)
    suite = resolver.resolve_suite(fact.suite, benchmark, prefix) if benchmark else None
    if suite is None:
        suite = resolver.resolve(fact.suite, prefix)
    if suite is None and isinstance(fact, TableResultFact) and benchmark:
        suite = resolver.resolve_suite(fact.header, benchmark, prefix)
    if suite:
        parents = resolver.closest_broader(suite, prefix)
        if benchmark and parents and not resolver.is_narrower(suite, benchmark):
            raise ResolutionError("Suite does not belong to the named benchmark")
        if not benchmark and len(parents) == 1:
            benchmark = next(iter(parents))
    return {
        "task": resolver.resolve(
            fact.task,
            ROBOTICS + "tasks/",
        ),
        "benchmark": benchmark,
        "suite": suite,
        "embodiment": resolver.resolve(
            fact.embodiment,
            ROBOTICS + "embodiments/",
        ),
        "perturbation": resolver.resolve(
            fact.perturbation,
            ROBOTICS + "perturbations/",
        ),
    }


class WrittenRows(list):
    """A list of changed row paths, with diagnostics for the caller."""

    def __init__(self, changed, *, touched, skipped, candidates, field_warnings=None):
        super().__init__(changed)
        self.touched = touched
        self.skipped = skipped
        self.candidates = candidates
        self.field_warnings = list(field_warnings or [])


class RowWriter:
    """Prepare and submit grounded rows without overwriting old evidence."""

    def __init__(self, ctx, paper):

        self.ctx = ctx
        self.paper = paper

        self.terms = TermResolver(ctx.root)
        self.entities = EntityResolver(ctx)

        self.rows = {
            table: {}
            for table in TABLE_CLASSES
        }

        self.references = []
        self.skipped = []
        self.field_warnings = []
        self.context_evidence = {}
        self.applied_context_resolutions = []
        self.facts = []
        # Match the course's cross-table uniqueness rule, but do not use
        # its lossy normalization to silently merge different variants.
        self.name_owners = {}
        for table in ("papers", "models", "datasets"):
            columns = "iri, title" if table == "papers" else "iri, title, aliases"
            for row in ctx.lake.con.execute(f"SELECT {columns} FROM {table}").fetchall():
                iri, title = row[:2]
                aliases = row[2] or [] if len(row) == 3 else []
                self.remember_names(table, iri, [title, *aliases])

    def apply_context_resolutions(self, resolutions):
        """Apply only explicit, cited review decisions to previously unknown fields."""
        if not isinstance(resolutions, list):
            raise ResolutionError("Context resolutions must be a list")
        facts_by_key = {}
        for fact in self.facts:
            facts_by_key.setdefault(fact_key(fact), []).append(fact)

        supported_fields = {
            "task": (("result", "table_result"), (ROBOTICS + "tasks/",)),
            "benchmark": (("result", "table_result"), (ROBOTICS + "benchmarks/",)),
            "suite": (("result", "table_result"), (ROBOTICS + "benchmarks/",)),
            "embodiment": (("result", "table_result"), (ROBOTICS + "embodiments/",)),
            "perturbation": (("result", "table_result"), (ROBOTICS + "perturbations/",)),
            "metric": (("table_result",), ()),
            "role": (("training",), (DATASETS + "roles/", VLA_DATASETS + "roles/")),
            "collection": (("dataset",), (DATASETS + "collection/", VLA_DATASETS + "collection/")),
        }
        seen = set()
        for resolution in resolutions:
            if not isinstance(resolution, dict) or set(resolution) != {"fact_key", "fields"}:
                raise ResolutionError("Each context resolution needs only fact_key and fields")
            key = resolution["fact_key"]
            if not isinstance(key, str) or key in seen:
                raise ResolutionError("Context resolution fact_key is missing or duplicated")
            seen.add(key)
            matches = facts_by_key.get(key, [])
            if len(matches) != 1:
                raise ResolutionError(f"Context resolution does not identify one fact: {key}")
            fact = matches[0]
            updates = {}
            citations = []
            fields = resolution["fields"]
            if not isinstance(fields, dict) or not fields:
                raise ResolutionError(f"Context resolution has no fields: {key}")
            for field, assertion in fields.items():
                if field not in supported_fields:
                    raise ResolutionError(f"Unsupported reviewed field: {field!r}")
                kinds, prefixes = supported_fields[field]
                if fact.kind not in kinds:
                    raise ResolutionError(f"{field!r} cannot be resolved on a {fact.kind} fact")
                if not isinstance(assertion, dict) or set(assertion) != {"value", "page", "quote"}:
                    raise ResolutionError(f"{field!r} needs value, page and quote")
                value, page, quote = assertion["value"], assertion["page"], assertion["quote"]
                if not isinstance(value, str) or not value.strip() or type(page) is not int or page < 1:
                    raise ResolutionError(f"Invalid reviewed {field!r} value or page")
                if not isinstance(quote, str) or not quote.strip():
                    raise ResolutionError(f"Reviewed {field!r} needs a source quotation")
                current = getattr(fact, field, None)
                if field == "metric":
                    if normalize_name(value) not in normalize_name(quote):
                        raise ResolutionError("Reviewed metric must appear in its source quotation")
                elif field == "collection":
                    if value in (current or []):
                        raise ResolutionError(f"Collection {value!r} is already present")
                elif current:
                    try:
                        self.terms.resolve(current, *prefixes)
                    except ResolutionError as error:
                        if not str(error).startswith("Unknown ontology term:"):
                            raise
                    else:
                        raise ResolutionError(f"Refusing to replace resolved {field!r}")
                if field not in {"metric", "collection"}:
                    self.terms.resolve(value, *prefixes)
                citation = locate_quote_evidence(self.paper.pdf, self.paper.sha256, page, quote)
                citations.append(citation)
                if field == "collection":
                    updates[field] = unique_items((current or []) + [value])
                else:
                    updates[field] = value
                self.applied_context_resolutions.append({
                    "fact_key": key, "field": field, "value": value,
                    "page": page, "quote": quote,
                })
            if isinstance(fact, TableResultFact) and not fact.suite and "suite" not in updates:
                benchmark_name = updates.get("benchmark", fact.benchmark)
                benchmark_iri = self.terms.resolve(
                    benchmark_name,
                    ROBOTICS + "benchmarks/",
                )
                if benchmark_iri:
                    suite_iri = self.terms.resolve_suite(
                        fact.header,
                        benchmark_iri,
                        ROBOTICS + "benchmarks/",
                    )
                    if suite_iri:
                        updates["suite"] = fact.header
                        self.applied_context_resolutions.append({
                            "fact_key": key, "field": "suite", "value": fact.header,
                            "page": fact.page, "quote": fact.header,
                        })
            if updates:
                index = self.facts.index(fact)
                updated_fact = fact.model_copy(update=updates)
                self.facts[index] = updated_fact
                evidence = unique_items(self.context_evidence.get(key, []) + citations)
                self.context_evidence[key] = evidence
                self.context_evidence[fact_key(updated_fact)] = evidence

    def _resolve_or_none(self, value, *prefixes):
        try:
            return self.terms.resolve(value, *prefixes)
        except ResolutionError:
            return None

    def _source_assertion(self, source):
        page = source.get("page")
        quote = source.get("quote")
        if type(page) is int and page > 0 and isinstance(quote, str) and quote.strip():
            return {"page": page, "quote": quote}
        return None

    def _context_assertion(self, fact, iri, prefix):
        citations = [
            {"page": fact.page, "quote": getattr(fact, "quote", "")},
            *[{"page": ref.page, "quote": ref.quote} for ref in fact.condition_evidence],
        ]
        for citation in citations:
            if iri in self.terms.match_terms(citation["quote"], prefix):
                return citation
        if isinstance(fact, TableResultFact):
            quote = fact.header
            if iri in self.terms.match_terms(quote, prefix):
                return {"page": fact.page, "quote": quote}
        return None

    def _term_source_assertion(self, iri, page):
        sources = self.terms.sources_for_paper(self.paper.arxiv_id).get(iri, [])
        assertions = [
            assertion for source in sources
            if (assertion := self._source_assertion(source))
        ]
        if not assertions:
            return None
        return min(assertions, key=lambda item: abs(item["page"] - page))

    def _inferred_context_resolutions(self):
        """Build only unambiguous condition links supported by cited paper text."""
        results = [fact for fact in self.facts if fact.kind in ("result", "table_result")]
        facts_by_key = {}
        for fact in self.facts:
            facts_by_key.setdefault(fact_key(fact), []).append(fact)

        benchmark_terms = self.terms.within(ROBOTICS + "benchmarks/")
        task_prefix = ROBOTICS + "tasks/"
        benchmark_prefix = ROBOTICS + "benchmarks/"
        embodiment_prefix = ROBOTICS + "embodiments/"
        resolutions = []

        for fact in results:
            key = fact_key(fact)
            if len(facts_by_key[key]) != 1:
                continue
            fields = {}
            fact_quote = getattr(fact, "quote", "")
            condition_quotes = [
                {"page": fact.page, "quote": fact_quote},
                *[{"page": citation.page, "quote": citation.quote}
                  for citation in fact.condition_evidence],
            ]

            benchmark = self._resolve_or_none(fact.benchmark, benchmark_prefix)
            suite_iri = self._resolve_or_none(fact.suite, benchmark_prefix)
            suite_label = fact.suite

            if suite_iri is None:
                candidates = [fact.header] if isinstance(fact, TableResultFact) else []
                candidates.extend(value for value in (fact.task,) if value)
                suite_matches = set()
                for candidate in candidates:
                    for benchmark_candidate in benchmark_terms:
                        try:
                            suite = self.terms.resolve_suite(
                                candidate, benchmark_candidate, benchmark_prefix,
                            )
                        except ResolutionError:
                            suite = None
                        if suite:
                            suite_matches.add((suite, benchmark_candidate, candidate))
                            continue
                        suite_matches.update(
                            (matched, benchmark_candidate, candidate)
                            for matched in self.terms.match_terms(
                                candidate, benchmark_prefix,
                            )
                            if self.terms.is_narrower(matched, benchmark_candidate)
                        )
                if benchmark:
                    suite_matches = {
                        match for match in suite_matches if match[1] == benchmark
                    }
                if len({match[0] for match in suite_matches}) == 1:
                    suite_iri, parent, matched_label = next(iter(suite_matches))
                    suite_label = self.terms.label(suite_iri)
                    if benchmark is None:
                        parents = self.terms.closest_broader(suite_iri, benchmark_prefix)
                        if len(parents) == 1:
                            benchmark = next(iter(parents))
                            assertion = self._term_source_assertion(benchmark, fact.page)
                            if assertion is None:
                                assertion = self._context_assertion(
                                    fact, suite_iri, benchmark_prefix,
                                )
                            if assertion:
                                fields["benchmark"] = {
                                    "value": self.terms.label(benchmark), **assertion,
                                }
                    if not fact.suite and not isinstance(fact, TableResultFact):
                        assertion = self._context_assertion(fact, suite_iri, benchmark_prefix)
                        if assertion is None:
                            assertion = self._term_source_assertion(
                                suite_iri, fact.page,
                            )
                        if assertion:
                            fields["suite"] = {
                                "value": suite_label, **assertion,
                            }

            if benchmark is None and suite_iri:
                parents = self.terms.closest_broader(suite_iri, benchmark_prefix)
                if len(parents) == 1:
                    benchmark = next(iter(parents))
                    assertion = self._term_source_assertion(benchmark, fact.page)
                    if assertion is None:
                        assertion = self._context_assertion(
                            fact, suite_iri, benchmark_prefix,
                        )
                    if assertion:
                        fields["benchmark"] = {
                            "value": self.terms.label(benchmark), **assertion,
                        }

            task = self._resolve_or_none(fact.task, task_prefix)
            if task is None:
                task_candidates = {}
                if benchmark:
                    for other in self.facts:
                        if other.kind != "benchmark":
                            continue
                        source_benchmark = self._resolve_or_none(
                            other.entity, benchmark_prefix,
                        )
                        if source_benchmark != benchmark:
                            continue
                        for value in other.tasks:
                            matches = self.terms.match_terms(value, task_prefix)
                            grounded = matches & self.terms.match_terms(
                                other.quote, task_prefix,
                            )
                            if len(grounded) == 1:
                                iri = next(iter(grounded))
                                task_candidates.setdefault(iri, []).append({
                                    "page": other.page, "quote": other.quote,
                                })
                for assertion in condition_quotes:
                    for iri in self.terms.match_terms(assertion["quote"], task_prefix):
                        task_candidates.setdefault(iri, []).append(assertion)
                if len(task_candidates) == 1:
                    task_iri, assertions = next(iter(task_candidates.items()))
                    header = getattr(fact, "header", "") or ""
                    context = " ".join((header, fact_quote or ""))
                    context_words = set(re.findall(r"\b[\w-]+\b", normalize_name(context)))
                    assertion = max(
                        assertions,
                        key=lambda item: (
                            len(context_words & set(re.findall(
                                r"\b[\w-]+\b", normalize_name(item["quote"]),
                            ))),
                            -abs(item["page"] - fact.page),
                        ),
                    )
                    fields["task"] = {
                        "value": self.terms.label(task_iri), **assertion,
                    }

            embodiment = self._resolve_or_none(fact.embodiment, embodiment_prefix)
            if embodiment is None:
                cited_matches = {}
                for assertion in condition_quotes:
                    for iri in self.terms.match_terms(assertion["quote"], embodiment_prefix):
                        cited_matches.setdefault(iri, assertion)
                matches = set(cited_matches)
                if len(matches) == 1:
                    embodiment = next(iter(matches))
                    fields["embodiment"] = {
                        "value": self.terms.label(embodiment), **cited_matches[embodiment],
                    }
                elif not matches:
                    related_sources = {}
                    for other in self.facts:
                        if other.kind != "benchmark":
                            continue
                        same_task = (
                            task is not None
                            and self._resolve_or_none(other.entity, task_prefix) == task
                        )
                        same_benchmark = (
                            benchmark is not None
                            and self._resolve_or_none(other.entity, benchmark_prefix) == benchmark
                        )
                        if not (same_task or same_benchmark):
                            continue
                        mentioned = self.terms.match_terms(
                            other.quote, embodiment_prefix,
                        )
                        for value in other.embodiments:
                            mentioned &= self.terms.match_terms(
                                value, embodiment_prefix,
                            )
                        for iri in mentioned:
                            related_sources.setdefault(iri, []).append({
                                "page": other.page, "quote": other.quote,
                            })
                    if len(related_sources) == 1:
                        iri, assertions = next(iter(related_sources.items()))
                        assertion = min(
                            assertions, key=lambda item: abs(item["page"] - fact.page),
                        )
                        fields["embodiment"] = {
                            "value": self.terms.label(iri), **assertion,
                        }

            if fields:
                resolutions.append({"fact_key": key, "fields": fields})

        for fact in self.facts:
            key = fact_key(fact)
            if len(facts_by_key[key]) != 1:
                continue
            if fact.kind == "training" and not self._resolve_or_none(
                fact.role, DATASETS + "roles/", VLA_DATASETS + "roles/",
            ):
                matches = self.terms.match_terms(
                    fact.quote, DATASETS + "roles/", VLA_DATASETS + "roles/",
                )
                if len(matches) == 1:
                    iri = next(iter(matches))
                    resolutions.append({
                        "fact_key": key,
                        "fields": {"role": {
                            "value": self.terms.label(iri),
                            "page": fact.page,
                            "quote": fact.quote,
                        }},
                    })
            elif fact.kind == "dataset":
                collection_prefixes = (
                    DATASETS + "collection/", VLA_DATASETS + "collection/",
                )
                if any(self._resolve_or_none(value, *collection_prefixes)
                       for value in fact.collection):
                    continue
                matches = self.terms.match_terms(fact.quote, *collection_prefixes)
                if len(matches) == 1:
                    iri = next(iter(matches))
                    resolutions.append({
                        "fact_key": key,
                        "fields": {"collection": {
                            "value": self.terms.label(iri),
                            "page": fact.page,
                            "quote": fact.quote,
                        }},
                    })
        return resolutions

    def remember_names(self, table, iri, names):
        for name in names:
            if name and profile_name(name):
                self.name_owners.setdefault(profile_name(name), set()).add((table, iri))

    def check_names(self, table, iri, names):
        for name in names:
            if not name or not profile_name(name):
                continue
            owners = self.name_owners.get(profile_name(name), set())
            if owners - {(table, iri)}:
                raise ResolutionError(
                    f"Name collision under course normalization: {name!r}; "
                    "explicit identity review required"
                )

    def add_row(
        self,
        table: str,
        iri: str,
        fields: dict,
        references=None,
    ) -> None:
        """Merge a proposed row with previously recorded information."""

        pending = self.rows[table].get(iri)

        if pending is None:

            previous = read_row(
                self.ctx,
                table,
                iri,
            ) or {}

            pending = {"iri": iri}

            if table != "papers":

                pending["evidence"] = (
                    existing_evidence(previous)
                )

            if table in ("models", "datasets"):

                pending["aliases"] = (
                    previous.get("aliases") or []
                )

                if previous.get("description"):
                    pending["description"] = (
                        previous["description"]
                    )

                if previous.get("title"):
                    pending["title"] = previous["title"]

                for key in (
                    "collection",
                    "embodiments",
                    "tasks",
                    "modalities",
                    "model_class",
                ):
                    if previous.get(key) is not None:
                        pending[key] = previous[key]

        for key, value in fields.items():

            # Unknown values must not erase existing values.
            if value is None:
                continue

            if key in (
                "aliases",
                "collection",
                "embodiments",
                "tasks",
                "modalities",
            ):

                pending[key] = unique_items(
                    pending.get(key, []) + value
                )

            elif key == "description":

                descriptions = (
                    pending.get(key, "").split("\n")
                )

                pending[key] = "\n".join(
                    unique_items([
                        item
                        for item in descriptions + [value]
                        if item
                    ])
                )

            elif key == "title" and table in (
                "models",
                "datasets",
            ):

                pending.setdefault(key, value)

            else:
                pending[key] = value

        if references:

            evidence = [
                ref.model_dump(exclude_none=True)
                for ref in references
            ]

            pending["evidence"] = unique_items(
                pending.get("evidence", []) + evidence
            )

            self.references.extend(references)

        self.rows[table][iri] = pending

    def add_paper(self) -> None:
        """Prepare the paper's bibliographic row."""

        iri = (
            self.ctx.iri_base
            + "papers/"
            + self.paper.arxiv_id
        )

        previous = read_row(self.ctx, "papers", iri) or {}
        if previous.get("media") and previous["media"] != self.paper.sha256:
            raise ResolutionError(
                f"Paper {self.paper.arxiv_id} already has different registered bytes"
            )
        fields = paper_metadata(self.paper)
        if previous.get("version") and fields.get("version") and previous["version"] != fields["version"]:
            raise ResolutionError(f"Conflicting paper version for {self.paper.arxiv_id}")
        self.check_names("papers", iri, [fields["title"]])
        self.add_row("papers", iri, fields)
        self.remember_names("papers", iri, [fields["title"]])

    def add_entity(
        self,
        table: str,
        name: str,
        references,
        description: str | None = None,
        properties: dict | None = None,
    ) -> str:
        """Resolve or create a grounded model or dataset."""

        if table == "models":
            try:
                benchmark = self.terms.resolve(name, ROBOTICS + "benchmarks/")
            except ResolutionError as error:
                if not str(error).startswith("Unknown ontology term:"):
                    raise
                benchmark = None
            if benchmark is not None:
                raise ResolutionError(
                    f"Model name {name!r} matches a known benchmark; "
                    "classification requires review"
                )
        if table == "models" and normalize_name(name) in {
            "ours", "our model", "our method", "proposed model", "proposed method", "this work",
        }:
            raise ResolutionError(f"Unresolved model identity: {name!r}")
        properties = dict(properties or {})

        aliases = unique_items(
            [name] + properties.pop("aliases", [])
        )

        # Only an exact normalized name or an explicitly extracted alias
        # can establish identity. Refuse ambiguous merges.
        matches = set()
        for alias in aliases:
            matches.update(self.entities.index.get((table, normalize_name(alias)), set()))
        if len(matches) > 1:
            raise ResolutionError(f"Aliases identify multiple {table} rows: {aliases!r}")
        iri = next(iter(matches)) if matches else entity_iri(self.ctx.iri_base, table, name)
        self.check_names(table, iri, aliases)

        previous = (
            self.rows[table].get(iri)
            or read_row(self.ctx, table, iri)
            or {}
        )

        if table == "datasets":

            collection = (
                previous.get("collection") or []
            ) + (
                properties.get("collection") or []
            )

            if not collection:

                raise ResolutionError(
                    f"Dataset {name!r} has no supported "
                    "collection method"
                )

        if table == "models":

            old_class = previous.get("model_class")
            new_class = properties.get("model_class")

            if old_class and new_class and old_class != new_class:

                raise ResolutionError(
                    f"Conflicting model classification for {name!r}"
                )

        self.add_row(
            table,
            iri,
            {
                "title": name,
                "aliases": aliases,
                "description": description,
                **properties,
            },
            references,
        )

        for alias in aliases:

            self.entities.remember(
                table,
                alias,
                iri,
            )

        self.remember_names(table, iri, aliases)
        return iri

    def add_training(self, fact, references) -> None:
        """Prepare a grounded model-dataset relationship."""

        role = self.terms.resolve(
            fact.role,
            DATASETS + "roles/",
            VLA_DATASETS + "roles/",
        )

        if role is None:
            raise ResolutionError(
                "Training relationship has no reported role"
            )

        # Validate the dataset first: no placeholder dataset without collection.
        dataset = self.add_entity("datasets", fact.dataset, references)
        model = self.add_entity("models", fact.entity, references)

        iri = (
            self.ctx.iri_base
            + "trained-on/"
            + stable_id(model, dataset, role)
        )

        self.add_row(
            "trained_on",
            iri,
            {
                "model": model,
                "dataset": dataset,
                "role": role,
            },
            references,
        )

    def add_result(self, fact, references) -> None:
        """Prepare an experimental result under reported conditions."""

        conditions = resolve_conditions(
            self.terms,
            fact,
        )

        # Required experimental conditions must be established
        # before creating a Result row.
        required_conditions = (
            "task",
            "benchmark",
            "suite",
            "embodiment",
        )

        missing = [
            name
            for name in required_conditions
            if not conditions.get(name)
        ]

        if missing:
            raise ResolutionError(
                "Missing required result conditions: "
                + ", ".join(missing)
        )
        if not isinstance(fact, TableResultFact):

            if not numeric_value_present(
                fact.value,
                fact.quote,
            ):
                raise EvidenceError(
                    "Reported number is absent from its quotation"
                )

        model = self.add_entity(
            "models",
            attributed_model(fact),
            references,
        )

        # Keep results from different papers and evidence
        # locations separate instead of overwriting them.
        identifier = stable_id(
            self.paper.arxiv_id,
            model,
            fact.metric,
            fact.value,
            conditions,
            fact.trials,
            references[0].page,
            references[0].bbox,
        )

        iri = (
            self.ctx.iri_base
            + "results/"
            + identifier
        )

        self.add_row(
            "results",
            iri,
            {
                "title": f"{fact.entity}: {fact.metric}",
                "model": model,
                **conditions,
                "metric": fact.metric,
                "value": fact.value,
                "trials": fact.trials,
                "trials_reported": fact.trials is not None,
            },
            references,
        )

    def optional_terms(self, fact, field, names, *prefixes):
        """Resolve each optional term independently and retain rejected labels."""
        terms = []
        for name in names:
            try:
                term = self.terms.resolve(name, *prefixes)
                if term:
                    terms.append(term)
            except ResolutionError as error:
                self.field_warnings.append({
                    "entity": fact.entity, "page": fact.page, "field": field,
                    "term": name, "reason": str(error), "quote": fact.quote,
                })
        return terms

    def add_fact(self, fact) -> None:
        """Dispatch an extracted fact to its appropriate table."""

        # Benchmarks currently exist as ontology terms,
        # rather than a separate instance table.
        if fact.kind == "benchmark":
            return

        references = fact_evidence(
            self.paper,
            fact,
        )
        references.extend(self.context_evidence.get(fact_key(fact), []))

        if fact.kind == "model":

            classes = self.optional_terms(fact, "model_class", [fact.model_class], ROBOTICS + "models/")
            model_class = next(iter(classes), None)

            self.add_entity(
                "models",
                fact.entity,
                references,
                description=fact.sentence,
                properties={
                    "aliases": unique_items(fact.aliases + acronym_aliases(fact.entity, fact.quote)),
                    "model_class": model_class,
                },
            )

        elif fact.kind == "dataset":

            collection = []
            unresolved = []
            for name in fact.collection:
                try:
                    term = self.terms.resolve(
                        name, DATASETS + "collection/", VLA_DATASETS + "collection/",
                    )
                    if term:
                        collection.append(term)
                except ResolutionError as error:
                    # Never guess a synonym. Preserve the grounded description
                    # if the dataset has a supported collection elsewhere.
                    unresolved.append({"field": "collection", "term": name,
                                       "reason": str(error)})

            embodiments = self.optional_terms(
                fact, "embodiments", fact.embodiments, ROBOTICS + "embodiments/",
            )
            tasks = self.optional_terms(fact, "tasks", fact.tasks, ROBOTICS + "tasks/")
            modalities = self.optional_terms(
                fact, "modalities", fact.modalities, DATASETS + "modalities/",
                VLA_DATASETS + "modalities/", ROBOTICS + "modalities/",
            )

            iri = self.add_entity(
                "datasets",
                fact.entity,
                references,
                description=fact.quote if unresolved else fact.sentence,
                properties={
                    "aliases": fact.aliases,
                    "collection": [
                        item for item in collection if item
                    ],
                    "embodiments": [
                        item for item in embodiments if item
                    ],
                    "tasks": [
                        item for item in tasks if item
                    ],
                    "modalities": [
                        item for item in modalities if item
                    ],
                },
            )

            for item in unresolved:
                self.field_warnings.append({
                    "entity": fact.entity, "page": fact.page, "iri": iri,
                    **item, "quote": fact.quote,
                })

        elif fact.kind == "training":

            self.add_training(
                fact,
                references,
            )

        elif fact.kind in ("result", "table_result"):

            self.add_result(
                fact,
                references,
            )

    def submit(self) -> list[str]:
        """Register evidence and write rows through typed actions."""

        if self.references:

            annotate_and_register(
                self.ctx,
                self.paper.pdf,
                self.references,
            )

        written = []
        touched = []

        # Dry-run every table before beginning row writes. Re-plan at
        # submission because each committed action advances the snapshot.
        for table, class_name in TABLE_CLASSES.items():
            rows = list(self.rows[table].values())
            if rows:
                UpsertObjects().dry_run(self.ctx, {
                    "class_iri": VLA_CLASSES + class_name,
                    "rows": rows,
                })

        for table, class_name in TABLE_CLASSES.items():

            rows = list(
                self.rows[table].values()
            )

            if not rows:
                continue

            params = {
                "class_iri": VLA_CLASSES + class_name,
                "rows": rows,
            }

            action = UpsertObjects()

            plan = action.dry_run(
                self.ctx,
                params,
            )

            action.submit(
                self.ctx,
                params,
                plan,
            )

            written.extend(
                f"{table}/{edit.iri}"
                for edit in plan.row_edits
            )
            touched.extend(f"{table}/{row['iri']}" for row in rows)

        candidates = result_candidates(self.ctx, set(self.rows["results"]))
        return WrittenRows(written, touched=touched, skipped=self.skipped, candidates=candidates,
                           field_warnings=self.field_warnings)


def prepare_extracted_rows(ctx, paper, facts, *, context_resolutions=None) -> RowWriter:
    """Prepare grounded row patches without submitting actions or annotations."""

    writer = RowWriter(ctx, paper)
    writer.facts = list(facts)
    writer.apply_context_resolutions(
        [] if context_resolutions is None else context_resolutions,
    )
    for resolution in writer._inferred_context_resolutions():
        for field, assertion in resolution["fields"].items():
            try:
                writer.apply_context_resolutions([{
                    "fact_key": resolution["fact_key"],
                    "fields": {field: assertion},
                }])
            except (EvidenceError, ResolutionError) as error:
                writer.field_warnings.append({
                    "fact_key": resolution["fact_key"], "field": field,
                    "term": assertion["value"], "page": assertion["page"],
                    "quote": assertion["quote"], "reason": str(error),
                })

    writer.add_paper()

    # Establish models and datasets before creating relationships.
    priority = {
        "model": 0,
        "dataset": 1,
        "benchmark": 2,
        "training": 3,
        "result": 4,
        "table_result": 4,
    }

    def fact_order(fact):
        preferred = fact.kind == "model" and bool(acronym_aliases(fact.entity, fact.quote))
        if fact.kind == "dataset":
            for name in fact.collection:
                try:
                    if writer.terms.resolve(name, DATASETS + "collection/", VLA_DATASETS + "collection/"):
                        preferred = True
                        break
                except ResolutionError:
                    pass
        return priority.get(fact.kind, 5), 0 if preferred else 1

    ordered_facts = sorted(writer.facts, key=fact_order)

    for fact in ordered_facts:

        if fact.kind == "benchmark":
            writer.skipped.append({
                "kind": fact.kind, "entity": fact.entity, "page": fact.page,
                "reason": "Benchmark facts are ontology-only in the current schema",
                "fact": fact.model_dump(mode="json"),
            })
            continue
        try:
            writer.add_fact(fact)

        except (
            ResolutionError,
            EvidenceError,
            TableEvidenceError,
        ) as error:

            writer.skipped.append({
                "kind": fact.kind, "entity": fact.entity, "page": fact.page,
                "reason": str(error), "fact": fact.model_dump(mode="json"),
            })
            logger.warning(
                "Skipped %s fact about %s on page %s: %s",
                fact.kind,
                fact.entity,
                fact.page,
                error,
            )

    return writer


def write_extracted_rows(ctx, paper, facts) -> list[str]:
    """Write supported extracted facts to the lake."""
    return prepare_extracted_rows(ctx, paper, facts).submit()