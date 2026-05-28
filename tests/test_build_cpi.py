"""Tests for V3-0 CPI builder.

The CPI series is the foundation of every V3 real-growth number on the
page. A schema slip in build_cpi.py would silently break the deflator
without breaking validate.py — these tests pin the parsing and YoY math.
"""
import csv
import json
from pathlib import Path
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parent.parent
CPI_CSV = ROOT / "data" / "cpi.csv"

# Import the module under test (src is on sys.path via conftest.py)
from build_cpi import parse_months, write_csv, MIN_YEAR, MONTH_TO_NUM


# ---------- parse_months ---------------------------------------------------

def test_parse_months_happy_path():
    """Returns sorted (year, month, value) tuples from valid input."""
    doc = {"months": [
        {"date": "1995 JAN", "value": "70.0"},
        {"date": "1995 FEB", "value": "70.5"},
        {"date": "1995 MAR", "value": "71.0"},
    ]}
    rows = parse_months(doc)
    assert rows == [(1995, 1, 70.0), (1995, 2, 70.5), (1995, 3, 71.0)]


def test_parse_months_sorts_ascending():
    """Unsorted input emerges sorted by (year, month)."""
    doc = {"months": [
        {"date": "1995 MAR", "value": "71.0"},
        {"date": "1995 JAN", "value": "70.0"},
        {"date": "1995 FEB", "value": "70.5"},
    ]}
    rows = parse_months(doc)
    assert [r[1] for r in rows] == [1, 2, 3]


def test_parse_months_skips_malformed_rows():
    """Bad dates / missing values are skipped, good rows survive."""
    doc = {"months": [
        {"date": "1995 JAN", "value": "70.0"},
        {"date": "INVALID", "value": "71.0"},     # bad date
        {"date": "1995 FEB"},                     # missing value
        {"date": "1995 MAR", "value": "abc"},     # non-numeric
        {"date": "1995 APR", "value": "71.5"},
    ]}
    rows = parse_months(doc)
    assert len(rows) == 2
    assert rows[0] == (1995, 1, 70.0)
    assert rows[1] == (1995, 4, 71.5)


def test_parse_months_empty_input():
    """Empty months list returns empty tuple list (no crash)."""
    assert parse_months({"months": []}) == []
    assert parse_months({}) == []


# ---------- write_csv (YoY growth math) ------------------------------------

def test_write_csv_yoy_growth(tmp_path):
    """YoY growth = (this year value / last year value - 1) * 100."""
    rows = [
        (1995, 1, 100.0),
        (1995, 2, 100.5),
        (1996, 1, 103.0),   # +3.0% YoY from 1995-01
        (1996, 2, 102.5),   # ~+1.99% YoY from 1995-02
    ]
    out = tmp_path / "cpi_test.csv"
    n = write_csv(rows, out, min_year=1995)
    assert n == 4
    with out.open() as f:
        rdr = csv.DictReader(f)
        results = list(rdr)
    assert results[0]["yoy_growth_pct"] == ""          # no prior year
    assert results[1]["yoy_growth_pct"] == ""
    assert float(results[2]["yoy_growth_pct"]) == pytest.approx(3.0, abs=0.01)
    assert float(results[3]["yoy_growth_pct"]) == pytest.approx(1.99, abs=0.01)


def test_write_csv_respects_min_year(tmp_path):
    """Rows before min_year are filtered out."""
    rows = [
        (1990, 1, 60.0),
        (1995, 1, 70.0),
    ]
    out = tmp_path / "cpi_test.csv"
    n = write_csv(rows, out, min_year=1995)
    assert n == 1
    text = out.read_text()
    assert "1990" not in text
    assert "1995-01" in text


# ---------- end-to-end committed snapshot ----------------------------------

def test_committed_csv_exists_and_starts_1995():
    """data/cpi.csv (committed snapshot) covers 1995+ at monthly cadence."""
    if not CPI_CSV.exists():
        pytest.skip("data/cpi.csv not built yet")
    with CPI_CSV.open() as f:
        rdr = csv.DictReader(f)
        rows = list(rdr)
    assert len(rows) >= 360, f"only {len(rows)} months; should be >=360 (30+ years monthly)"
    assert rows[0]["year_month"].startswith("1995-"), \
        f"first row {rows[0]['year_month']} should be 1995-XX"
    # Last row should be within last 12 months (frozen snapshot may lag)
    last_ym = rows[-1]["year_month"]
    last_year = int(last_ym.split("-")[0])
    assert last_year >= 2025, f"last row year {last_year} stale; refresh build_cpi.py"


def test_committed_csv_yoy_in_sensible_range():
    """No nonsense values — UK YoY CPI from 1995 has been in [-5, +15]% bounds."""
    if not CPI_CSV.exists():
        pytest.skip("data/cpi.csv not built yet")
    with CPI_CSV.open() as f:
        rdr = csv.DictReader(f)
        for row in rdr:
            yoy = row["yoy_growth_pct"]
            if yoy == "":
                continue
            v = float(yoy)
            assert -5.0 <= v <= 15.0, \
                f"YoY {v}% for {row['year_month']} outside [-5, +15] sanity range"
