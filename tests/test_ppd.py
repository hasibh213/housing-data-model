"""
Tests for src/ppd.py — the V2-0 shared module.

The headline test is the characterization test for match_controls: it pins the
extracted matched-control selector to v1's frozen output in web/data.json, so
that refactoring build_m1.py onto ppd.py is provably behaviour-preserving.
This is the V2-0 regression guard required by /plan-eng-review.

The rest of the suite covers the V2-0 /review hardening:
- outcode_medians input validation (the SQL-injection defence)
- match_controls guards (degenerate-pool / nan-input rejection)
- normalise_address edge cases (empty input, unicode word chars)
"""
import json
import math
from pathlib import Path

import pytest

import ppd

ROOT = Path(__file__).resolve().parent.parent
DATA_JSON = ROOT / "web" / "data.json"

# v1 build_m1.py constants — the matched-control selection depends on these.
MATCH_PRICE_YEARS = (2000, 2007)
MATCH_K = 4


# ----- characterization + helpers -----------------------------------------

def _v1_inputs():
    """Rebuild match_controls' inputs from v1's own web/data.json output.

    web/data.json stores, for every corridor and control outcode, its exact
    lat/lng and its price_history. `dist` is recomputed exactly (same haversine,
    same coords). `pre_price` is the mean 2000-2007 median. The matched_controls
    list recorded on each corridor record is the golden output.

    If web/data.json is absent (e.g. CI clone before build_m1 has run), skip
    rather than FileNotFoundError-ing — the characterization test depends on
    the v1 artifact existing.
    """
    if not DATA_JSON.exists():
        pytest.skip(f"{DATA_JSON.relative_to(ROOT)} not built — "
                    f"run src/build_m1.py first")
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


def _ppd_csv_line(transaction_id="{x}", price="200000",
                  date="2020-01-15 00:00", postcode="SW1A 1AA",
                  property_type="F", old_new="N", ppd_category="A"):
    """Build one row in PPD's 16-column headerless CSV format."""
    return (f"{transaction_id},{price},{date},{postcode},{property_type},"
            f"{old_new},L,10,,Street,,LONDON,DISTRICT,COUNTY,"
            f"{ppd_category},A")


# ----- characterization test (the regression guard) -----------------------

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


# ----- match_controls degenerate-pool guards (V2-0 /review item 2) --------

def test_match_controls_rejects_tiny_pool():
    """pool < max(2, k) must raise — std needs >=2, top-k needs >=k."""
    with pytest.raises(ValueError, match="pool size"):
        ppd.match_controls("T", ["A"],
                           {"T": 5.0, "A": 10.0},
                           {"T": 2e5, "A": 3e5}, k=1)


def test_match_controls_rejects_pool_smaller_than_k():
    with pytest.raises(ValueError, match="pool size"):
        ppd.match_controls("T", ["A", "B"],
                           {"T": 5.0, "A": 10.0, "B": 12.0},
                           {"T": 2e5, "A": 3e5, "B": 4e5}, k=4)


def test_match_controls_rejects_zero_variance_pool():
    """All pool members identical -> std=0 -> div-by-zero. Must raise."""
    with pytest.raises(ValueError, match="zero variance"):
        ppd.match_controls("T", ["A", "B"],
                           {"T": 5.0, "A": 10.0, "B": 10.0},
                           {"T": 2e5, "A": 3e5, "B": 3e5}, k=1)


def test_match_controls_rejects_nan_distance_in_pool():
    with pytest.raises(ValueError, match="non-finite distance"):
        ppd.match_controls("T", ["A", "B"],
                           {"T": 5.0, "A": float("nan"), "B": 10.0},
                           {"T": 2e5, "A": 3e5, "B": 4e5}, k=1)


def test_match_controls_rejects_nan_pre_price_in_pool():
    with pytest.raises(ValueError, match="non-finite pre_price"):
        ppd.match_controls("T", ["A", "B"],
                           {"T": 5.0, "A": 8.0, "B": 10.0},
                           {"T": 2e5, "A": float("nan"), "B": 4e5}, k=1)


def test_match_controls_rejects_non_finite_target():
    with pytest.raises(ValueError, match="non-finite dist or pre_price for target"):
        ppd.match_controls("T", ["A", "B"],
                           {"T": float("inf"), "A": 8.0, "B": 10.0},
                           {"T": 2e5, "A": 3e5, "B": 4e5}, k=1)


# ----- outcode_medians input validation (V2-0 /review item 1) -------------

@pytest.mark.parametrize("bad_outcode", [
    "KT3'); DROP TABLE x; --",  # the SQL injection attempt
    "kt3",                       # lowercase — strict
    "KT",                        # missing digit
    "12",                        # missing letters
    "",                          # empty
    " ",                         # whitespace
    "KT3 4AB",                   # full postcode, not outcode
])
def test_outcode_medians_rejects_malformed_outcode(bad_outcode):
    with pytest.raises(ValueError, match="outward-code shape"):
        ppd.outcode_medians("/nowhere.csv", [bad_outcode], 2000, 2024)


@pytest.mark.parametrize("good_outcode", [
    "E1", "EC1A", "KT3", "SW19", "CR0", "WC2N",
])
def test_outcode_medians_accepts_valid_outcodes(tmp_path, good_outcode):
    """A valid UK outcode passes validation (the scan itself runs on a tiny CSV)."""
    csv = tmp_path / "ppd.csv"
    csv.write_text(_ppd_csv_line(postcode=f"{good_outcode} 1AA") + "\n")
    df = ppd.outcode_medians(str(csv), [good_outcode], 2020, 2020)
    assert df.loc[2020, good_outcode] == 200000


def test_outcode_medians_rejects_non_int_year():
    with pytest.raises(ValueError, match="year_min and year_max"):
        ppd.outcode_medians("/nowhere.csv", ["KT3"], "2000", 2024)
    with pytest.raises(ValueError, match="year_min and year_max"):
        ppd.outcode_medians("/nowhere.csv", ["KT3"], 2000, 2024.0)


def test_outcode_medians_rejects_bad_category():
    with pytest.raises(ValueError, match="category"):
        ppd.outcode_medians("/nowhere.csv", ["KT3"], 2000, 2024, category="X")
    with pytest.raises(ValueError, match="category"):
        ppd.outcode_medians("/nowhere.csv", ["KT3"], 2000, 2024,
                            category="A'; DROP TABLE x; --")


def test_outcode_medians_rejects_bad_old_new():
    with pytest.raises(ValueError, match="old_new"):
        ppd.outcode_medians("/nowhere.csv", ["KT3"], 2000, 2024, old_new="X")


# ----- outcode_medians happy paths ----------------------------------------

def test_outcode_medians_basic(tmp_path):
    csv = tmp_path / "ppd.csv"
    csv.write_text("\n".join([
        _ppd_csv_line(price="200000", date="2020-06-15 00:00", postcode="SW1A 1AA"),
        _ppd_csv_line(price="300000", date="2020-08-15 00:00", postcode="SW1A 1AB"),
        _ppd_csv_line(price="150000", date="2021-01-15 00:00", postcode="KT3 4BB",
                      property_type="T"),
    ]) + "\n")
    df = ppd.outcode_medians(str(csv), ["SW1A", "KT3"], 2020, 2021)
    # 2020 SW1A: median(200k, 300k) = 250k. 2021 KT3: 150k.
    assert df.loc[2020, "SW1A"] == 250000
    assert df.loc[2021, "KT3"] == 150000


def test_outcode_medians_filters_new_builds_by_default(tmp_path):
    csv = tmp_path / "ppd.csv"
    csv.write_text("\n".join([
        _ppd_csv_line(price="200000", postcode="SW1A 1AA", old_new="N"),
        _ppd_csv_line(price="500000", postcode="SW1A 1AB", old_new="Y"),  # filtered
    ]) + "\n")
    df = ppd.outcode_medians(str(csv), ["SW1A"], 2020, 2020)
    assert df.loc[2020, "SW1A"] == 200000  # not (200+500)/2 = 350


def test_outcode_medians_old_new_none_includes_new_builds(tmp_path):
    csv = tmp_path / "ppd.csv"
    csv.write_text("\n".join([
        _ppd_csv_line(price="200000", postcode="SW1A 1AA", old_new="N"),
        _ppd_csv_line(price="400000", postcode="SW1A 1AB", old_new="Y"),
    ]) + "\n")
    df = ppd.outcode_medians(str(csv), ["SW1A"], 2020, 2020, old_new=None)
    assert df.loc[2020, "SW1A"] == 300000  # median(200k, 400k)


# ----- haversine ----------------------------------------------------------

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


# ----- normalise_address --------------------------------------------------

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


def test_normalise_address_all_empty():
    """All-empty input returns the empty string, not None or a crash."""
    assert ppd.normalise_address() == ""
    assert ppd.normalise_address(paon="", saon="", street="") == ""


def test_normalise_address_preserves_unicode_word_chars():
    """Python's \\w is Unicode-aware; accented chars survive normalisation."""
    assert ppd.normalise_address(paon="14", street="Café Road") == "14 café road"
