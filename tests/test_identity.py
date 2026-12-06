"""Pure offline tests for conservative evidence-backed identity expansion."""
from kdbagent.identity import acronym_aliases


def test_explicit_expansion():
    quote = "We evaluate the multi-context imitation learning (MCIL) approach."
    assert set(acronym_aliases("multi-context imitation learning (MCIL)", quote)) == {
        "multi-context imitation learning", "MCIL"}
    assert set(acronym_aliases("MCIL", quote)) == {
        "multi-context imitation learning", "multi-context imitation learning (MCIL)"}


def test_compound_expansion_requires_exact_full_name():
    quote = "We evaluate multicontext imitation learning (MCIL)."
    assert acronym_aliases("multicontext imitation learning (MCIL)", quote) == [
        "multicontext imitation learning", "MCIL"]
    assert acronym_aliases("MCIL", quote) == []


def test_no_acronym_guess_without_definition():
    assert acronym_aliases("MCIL", "MCIL is a baseline.") == []
    assert acronym_aliases("Other model", "We evaluate multi-context imitation learning (MCIL).") == []


def test_variants_not_merged():
    assert acronym_aliases("MCIL+", "We evaluate multi-context imitation learning (MCIL).") == []
    assert acronym_aliases("OpenVLA-OFT", "OpenVLA is a baseline.") == []
