"""Deterministic context repair regression tests, no API or live lake."""
from types import SimpleNamespace

import pytest

from kdbagent import writer
from kdbagent.context_resolution import missing_fields
from kdbagent.resolution import ResolutionError, ROBOTICS


class Fact(SimpleNamespace):
    def model_copy(self, *, update):
        return Fact(**(vars(self) | update))


class Terms:
    def __init__(self):
        self.labels = {
            'Task A': ROBOTICS + 'tasks/a',
            'Task B': ROBOTICS + 'tasks/b',
            'Benchmark A': ROBOTICS + 'benchmarks/a',
            'Benchmark B': ROBOTICS + 'benchmarks/b',
            'Suite A': ROBOTICS + 'benchmarks/suite-a',
            'Suite B': ROBOTICS + 'benchmarks/suite-b',
            'Robot A': ROBOTICS + 'embodiments/a',
            'Variation A': ROBOTICS + 'perturbations/a',
        }
        self.parents = {self.labels['Suite A']: self.labels['Benchmark A'],
                        self.labels['Suite B']: self.labels['Benchmark B']}

    def resolve(self, value, *prefixes):
        if not value:
            return None
        iri = self.labels.get(value, value)
        if iri in self.labels.values() and any(iri.startswith(p) for p in prefixes):
            return iri
        raise ResolutionError(f'Unknown ontology term: {value!r}')

    def closest_broader(self, iri, *prefixes):
        return {self.parents[iri]} if iri in self.parents else set()

    def is_narrower(self, iri, ancestor):
        return self.parents.get(iri) == ancestor

    def resolve_suite(self, value, benchmark, *prefixes):
        try:
            iri = self.resolve(value, *prefixes)
        except ResolutionError:
            return None
        return iri if self.is_narrower(iri, benchmark) else None

    def match_terms(self, quote, *prefixes):
        return {iri for label, iri in self.labels.items()
                if label in quote and any(iri.startswith(p) for p in prefixes)}


def fact(**kwargs):
    return Fact(**(dict(kind='result', entity='ExampleModel', page=2,
                        quote='ExampleModel scores 53%.', value=53.0,
                        metric='success rate (%)', task='Task A',
                        benchmark='Benchmark A', suite='Suite A',
                        embodiment='Robot A', perturbation=None) | kwargs))


def reviewer(monkeypatch, f):
    w = writer.RowWriter.__new__(writer.RowWriter)
    w.terms = Terms()
    w.paper = SimpleNamespace(pdf='synthetic.pdf', sha256='synthetic')
    w.facts = [f]
    w.context_evidence = {}
    w.applied_context_resolutions = []

    def locate(pdf, sha256, page, quote):
        if quote == 'missing quotation':
            raise writer.EvidenceError('Quote not found')
        return (page, quote)

    monkeypatch.setattr(writer, 'locate_quote_evidence', locate)
    return w


def decision(f, **fields):
    return [{'fact_key': writer.fact_key(f), 'fields': {
        field: {'value': value, 'page': 1, 'quote': quote}
        for field, (value, quote) in fields.items()}}]


def test_normalization_after_term_seed_keeps_evidence(monkeypatch):
    f = fact()
    w = reviewer(monkeypatch, f)
    iri = w.terms.labels['Task A']
    w.apply_context_resolutions(decision(f, task=(iri, 'Task A is evaluated.')))
    assert w.facts[0].task == iri
    assert w.context_evidence[writer.fact_key(f)] == [(1, 'Task A is evaluated.')]


def test_normalization_still_requires_grounded_quote(monkeypatch):
    f = fact()
    w = reviewer(monkeypatch, f)
    with pytest.raises(writer.EvidenceError):
        w.apply_context_resolutions(decision(f, task=(w.terms.labels['Task A'], 'missing quotation')))
    assert w.facts[0] is f
    assert w.applied_context_resolutions == []


def test_established_task_cannot_be_replaced(monkeypatch):
    f = fact()
    w = reviewer(monkeypatch, f)
    with pytest.raises(ResolutionError, match='Refusing to replace resolved'):
        w.apply_context_resolutions(decision(f, task=('Task B', 'Task B is evaluated.')))
    assert w.facts[0] is f


def test_incompatible_suite_can_be_corrected_only_with_benchmark_quote(monkeypatch):
    f = fact(suite='Suite B')
    w = reviewer(monkeypatch, f)
    assert missing_fields(w.terms, f) == ['suite']
    with pytest.raises(ResolutionError, match='Refusing to replace resolved'):
        w.apply_context_resolutions(decision(f, suite=('Suite A', 'Suite A is evaluated.')))
    w.apply_context_resolutions(decision(f, suite=('Suite A', 'Benchmark A includes Suite A.')))
    assert missing_fields(w.terms, w.facts[0]) == []


def test_valid_suite_cannot_be_replaced(monkeypatch):
    f = fact()
    w = reviewer(monkeypatch, f)
    with pytest.raises(ResolutionError, match='Refusing to replace resolved'):
        w.apply_context_resolutions(decision(f, suite=('Suite B', 'Benchmark B includes Suite B.')))


def test_missing_optional_condition_is_not_a_repair_target():
    assert missing_fields(Terms(), fact()) == []


def test_unknown_reported_perturbation_is_a_repair_target():
    assert missing_fields(Terms(), fact(perturbation='unknown variation')) == ['perturbation']


def test_multiple_failures_are_not_hidden_by_first_resolution_error():
    f = fact(task=None, suite='Suite B', perturbation='unknown variation')
    assert set(missing_fields(Terms(), f)) == {'task', 'suite', 'perturbation'}


def test_rejected_decision_leaves_no_partial_audit(monkeypatch):
    f = fact(task=None)
    w = reviewer(monkeypatch, f)
    with pytest.raises(ResolutionError):
        w.apply_context_resolutions(decision(f, task=('Task A', 'Task A is evaluated.'),
                                              embodiment=('Robot A', 'No robot named here.')))
    assert w.facts[0] is f
    assert w.applied_context_resolutions == []
    assert w.context_evidence == {}
