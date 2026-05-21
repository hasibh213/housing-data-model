"""
Tests for src/ppd.py — the V2-0 shared module.

The headline test is the characterization test for match_controls: it pins the
extracted matched-control selector to v1's frozen output in web/data.json, so
that refactoring build_m1.py onto ppd.py is provably behaviour-preserving.
This is the V2-0 regression guard required by the plan-eng-review.
"""
import json
import math
from pathlib import Path

import ppd

ROOT = Path(__file__).resolve().parent.parent
DATA_JSON = ROOT / "web" / "data.json"

# v1 build_m1.py constants — the matched-control selection depends on these.
MATCH_PRICE_YEARS = (2000, 2007)
MATCH_K = 4


def _v1_inputs():
    """Rebuild match_controls' inputs from v1's own web/data.json output.

    web/data.json stores, for every corridor and control outcode, its exact
    lat/lng and its price_history. `dist` is recomputed exactly (same haversine,
    same coords). `pre_price` is the mean 2000-2007 median. The matched_controls
    list recorded on each corridor record is the golden output.
    """
    d = json.loads(DATA_JSON.read_text())
    dist, pre_price = {}, {}
    for rec in d["corridor"] + d["controls"]:
        oc = rec["outcode"]
        dist[oc] = ppd.haversine_km(rec["lat"], rec["lng"], *ppd.CENTRE)
        hist = {int(y): v for y, v in rec["price_history"]}
        window = [v for y, v in hist.items()
                  if MATCH_PRICE_YEARS[0] <= y <= MATCH_PRICE_YEARS[1]]
        pre_price[oc] = sum(window) / len(window)
    pool = [c["outcode"] for c in d["controls"]]
    return d["corridor"], pool, dist, pre_price


def test_match_controls_reproduces_v1():
    """ppd.match_controls must reproduce v1 build_m1.py's matched_controls."""
    corridor, pool, dist, pre_price = _v1_inputs()
    assert len(corridor) == 7, "expected 7 corridor outcodes in web/data.json"
    for rec in corridor:
        got = ppd.match_controls(rec["outcode"], pool, dist, pre_price, MATCH_K)
        assert got == rec["matched_controls"], (
            f"{rec['outcode']}: ppd.match_controls returned {got}, "
            f"v1 recorded {rec['matched_controls']}")


def test_match_controls_returns_k_distinct_from_pool():
    corridor, pool, dist, pre_price = _v1_inputs()
    got = ppd.match_controls(corridor[0]["outcode"], pool, dist, pre_price,
                             MATCH_K)
    assert len(got) == MATCH_K
    assert len(set(got)) == MATCH_K
    assert all(c in pool for c in got)


def test_haversine_zero_distance():
    assert ppd.haversine_km(51.5, -0.1, 51.5, -0.1) == 0.0


def test_haversine_known_distance():
    # Charing Cross to the Greenwich Observatory is roughly 9.5 km.
    d = ppd.haversine_km(51.5074, -0.1278, 51.4769, 0.0005)
    assert 8.0 < d < 11.0


def test_haversine_m_is_km_times_1000():
    km = ppd.haversine_km(51.5, -0.1, 51.6, -0.2)
    m = ppd.haversine_m(51.5, -0.1, 51.6, -0.2)
    assert math.isclose(m, km * 1000.0)


def test_normalise_address_basic():
    assert ppd.normalise_address(paon="14", street="High Street") == \
        "14 high street"


def test_normalise_address_flat_numbers_survive():
    a = ppd.normalise_address(paon="14", saon="Flat 2", street="High Street")
    b = ppd.normalise_address(paon="14", saon="Flat 5", street="High Street")
    assert a != b
    assert a == "flat 2 14 high street"


def test_normalise_address_unit_words_fold_to_flat():
    flat = ppd.normalise_address(paon="14", saon="Flat 3", street="High Street")
    apt = ppd.normalise_address(paon="14", saon="Apartment 3", street="High Street")
    unit = ppd.normalise_address(paon="14", saon="Unit 3", street="High Street")
    assert flat == apt == unit == "flat 3 14 high street"


def test_normalise_address_strips_punctuation():
    assert ppd.normalise_address(paon="14", street="St. John's Road") == \
        "14 st john s road"


def test_normalise_address_handles_empty_fields():
    assert ppd.normalise_address(paon="14", saon="", street="High Street") == \
        "14 high street"
    assert ppd.normalise_address(paon="14", saon=None, street="High Street") == \
        "14 high street"
