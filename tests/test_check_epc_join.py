"""
Tests for src/check_epc_join.py.

The headline test pins the equivalence between check_epc_join.normalise_text
and build_m25_transactions_epc.normalise_epc_text — both must produce the
same address keys, or the M25-wide match-rate gate (check_epc_join.py output)
disagrees with the actual transactions parquet (build_m25_transactions_epc.py
output). A drift between them silently degrades the join.
"""
import pytest

import build_m25_transactions_epc as bmte
import check_epc_join


@pytest.mark.parametrize("input_text", [
    "14 High Street",
    "Flat 2, 14 High Street",
    "APARTMENT 5, 99 Other Road",
    "unit 3 some place",
    "14 high  street ",  # internal double whitespace
    "  ",                # whitespace only
    "",                  # empty
    "Café Road",         # unicode word char
    "St. John's Road",   # punctuation
    "FLAT 2A, KINGS LODGE, 49 HIGH STREET",  # paon+saon style
    "13b   Mulberry  Mews",  # multiple spaces + letter suffix
])
def test_check_epc_join_normalise_text_matches_pipeline_mirror(input_text):
    """The two address normalisers MUST produce byte-identical output.
    A drift here silently degrades the EPC<->PPD match rate the V2-3
    placebo design treats as a fixed input."""
    assert check_epc_join.normalise_text(input_text) == \
        bmte.normalise_epc_text(input_text), input_text


def test_check_epc_join_normalise_text_handles_none_gracefully():
    """A None input must short-circuit to '' (not crash)."""
    assert check_epc_join.normalise_text(None) == ""


def test_check_epc_join_normalise_text_known_outputs():
    """Pin a handful of inputs to their expected normalised forms."""
    cases = [
        ("14 High Street", "14 high street"),
        ("Flat 2, 14 High Street", "flat 2 14 high street"),
        ("APARTMENT 5, 99 Other Road", "flat 5 99 other road"),
        ("Unit 3 Some Place", "flat 3 some place"),
        ("  14  high   street  ", "14 high street"),  # collapse whitespace
        ("", ""),
        ("Café Road", "café road"),  # unicode word char preserved
    ]
    for inp, expected in cases:
        got = check_epc_join.normalise_text(inp)
        assert got == expected, f"{inp!r} -> {got!r}, expected {expected!r}"
