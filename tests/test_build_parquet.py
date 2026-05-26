"""
Tests for src/build_parquet.py — the M25 parquet builder.

Verifies the filter logic and TRY_CAST behaviour against a tiny synthetic
CSV so a regression in the area regex, TRY_CAST contract, or column casting
fails here instead of silently producing a wrong parquet that downstream
pipelines treat as truth.
"""
from pathlib import Path

import duckdb
import pytest

import build_parquet


def _ppd_csv_line(transaction_id="{x}", price="200000",
                  date="2020-01-15 00:00", postcode="SW1A 1AA",
                  property_type="F", old_new="N", ppd_category="A"):
    """Build one row in PPD's 16-column headerless CSV format."""
    return (f"{transaction_id},{price},{date},{postcode},{property_type},"
            f"{old_new},L,10,,Street,,LONDON,DISTRICT,COUNTY,"
            f"{ppd_category},A")


def test_main_filters_to_m25_areas_and_excludes_others(tmp_path, monkeypatch):
    """Only postcode areas in M25_AREAS survive; out-of-M25 areas are dropped."""
    csv = tmp_path / "tiny.csv"
    csv.write_text("\n".join([
        _ppd_csv_line(postcode="SW1A 1AA"),    # SW — M25
        _ppd_csv_line(postcode="KT3 4BB"),     # KT — M25
        _ppd_csv_line(postcode="M1 1AA"),      # M — Manchester, dropped
        _ppd_csv_line(postcode="B1 1AA"),      # B — Birmingham, dropped
        _ppd_csv_line(postcode="RM7 0AA"),     # RM — M25
    ]) + "\n")
    out = tmp_path / "m25.parquet"
    monkeypatch.setattr(build_parquet, "DATA", csv)
    monkeypatch.setattr(build_parquet, "OUT", out)
    build_parquet.main()

    rows = duckdb.sql(f"SELECT area FROM '{out}' ORDER BY area").fetchall()
    areas = {a for (a,) in rows}
    assert areas == {"KT", "RM", "SW"}, areas
    # Manchester and Birmingham must not appear.
    assert "M" not in areas
    assert "B" not in areas


def test_main_try_cast_yields_null_for_malformed_price(tmp_path, monkeypatch):
    """A malformed price column becomes NULL, not an aborted scan."""
    csv = tmp_path / "tiny.csv"
    csv.write_text("\n".join([
        _ppd_csv_line(price="200000", postcode="SW1A 1AA"),
        _ppd_csv_line(price="notanumber", postcode="KT3 4BB"),
        _ppd_csv_line(price="350000", postcode="SW1A 1AC"),
    ]) + "\n")
    out = tmp_path / "m25.parquet"
    monkeypatch.setattr(build_parquet, "DATA", csv)
    monkeypatch.setattr(build_parquet, "OUT", out)
    build_parquet.main()

    nulls = duckdb.sql(
        f"SELECT count(*) FROM '{out}' WHERE price IS NULL"
    ).fetchone()[0]
    assert nulls == 1
    # The two well-formed rows survive with their prices intact.
    valid = duckdb.sql(
        f"SELECT price FROM '{out}' WHERE price IS NOT NULL ORDER BY price"
    ).fetchall()
    assert [p for (p,) in valid] == [200000, 350000]


def test_main_derives_area_and_outcode_from_postcode(tmp_path, monkeypatch):
    """The `area` column is the leading letters; `outcode` is the outward code."""
    csv = tmp_path / "tiny.csv"
    csv.write_text("\n".join([
        _ppd_csv_line(postcode="SW19 1AA"),    # SW / SW19
        _ppd_csv_line(postcode="EC1A 1BB"),    # EC / EC1A
        _ppd_csv_line(postcode="KT3 4AA"),     # KT / KT3
    ]) + "\n")
    out = tmp_path / "m25.parquet"
    monkeypatch.setattr(build_parquet, "DATA", csv)
    monkeypatch.setattr(build_parquet, "OUT", out)
    build_parquet.main()

    rows = duckdb.sql(
        f"SELECT area, outcode FROM '{out}' ORDER BY outcode"
    ).fetchall()
    assert rows == [("EC", "EC1A"), ("KT", "KT3"), ("SW", "SW19")]


def test_main_excludes_rows_with_empty_postcode(tmp_path, monkeypatch):
    """PPD rows with empty postcodes are filtered out by the explicit guard."""
    csv = tmp_path / "tiny.csv"
    csv.write_text("\n".join([
        _ppd_csv_line(postcode="SW1A 1AA"),
        _ppd_csv_line(postcode=""),  # empty postcode, must be excluded
    ]) + "\n")
    out = tmp_path / "m25.parquet"
    monkeypatch.setattr(build_parquet, "DATA", csv)
    monkeypatch.setattr(build_parquet, "OUT", out)
    build_parquet.main()

    rows = duckdb.sql(f"SELECT count(*) FROM '{out}'").fetchone()[0]
    assert rows == 1
