"""
Tests for src/build_m25_transactions_epc.py — the V2-1 finale PPD↔EPC join.

Exercises the join logic on tiny synthetic m25.parquet + m25_epc.parquet
inputs so the per-property aggregation, date-nearest EPC selection, and
£/m² derivation are pinned. A regression here would silently corrupt the
working set V2-2's GBT model trains on.
"""
from pathlib import Path

import duckdb
import pandas as pd
import pytest

import build_m25_transactions_epc as build


def _ppd_parquet(tmp_path, rows):
    """Write a tiny PPD-shaped parquet at tmp_path/m25.parquet."""
    df = pd.DataFrame(rows, columns=[
        "transaction_id", "price", "date", "year", "postcode", "outcode", "area",
        "paon", "saon", "street", "locality", "property_type", "old_new",
        "duration", "ppd_category",
    ])
    p = tmp_path / "m25.parquet"
    duckdb.from_df(df).write_parquet(str(p))
    return p


def _epc_parquet(tmp_path, rows):
    """Write a tiny EPC-shaped parquet at tmp_path/m25_epc.parquet."""
    df = pd.DataFrame(rows, columns=[
        "certificate_number", "address1", "address2", "address3",
        "postcode", "outcode", "area", "uprn",
        "total_floor_area", "current_energy_rating",
        "current_energy_efficiency", "inspection_date", "lodgement_date",
        "property_type", "construction_age_band", "built_form",
        "tenure", "transaction_type",
    ])
    # Cast inspection_date/lodgement_date to date so DuckDB's date_diff works.
    df["inspection_date"] = pd.to_datetime(df["inspection_date"]).dt.date
    df["lodgement_date"] = pd.to_datetime(df["lodgement_date"]).dt.date
    p = tmp_path / "m25_epc.parquet"
    duckdb.from_df(df).write_parquet(str(p))
    return p


def _run(tmp_path, monkeypatch, ppd_rows, epc_rows):
    """Wire monkeypatched paths and run build.main(). Returns the output df."""
    p_ppd = _ppd_parquet(tmp_path, ppd_rows)
    p_epc = _epc_parquet(tmp_path, epc_rows)
    p_out = tmp_path / "m25_transactions_epc.parquet"
    monkeypatch.setattr(build, "M25_PARQUET", p_ppd)
    monkeypatch.setattr(build, "M25_EPC_PARQUET", p_epc)
    monkeypatch.setattr(build, "OUT", p_out)
    build.main()
    return duckdb.sql(f"SELECT * FROM '{p_out}' ORDER BY transaction_id").df()


def test_matched_transaction_gets_epc_features_and_price_per_sqm(tmp_path, monkeypatch):
    """A PPD txn that matches an EPC gets has_epc=True + £/m² + features."""
    ppd_rows = [
        ("{T1}", 400000, "2020-06-15", 2020, "SW1A 1AA", "SW1A", "SW",
         "14", None, "HIGH STREET", "LONDON", "F", "N", "L", "A"),
    ]
    epc_rows = [
        ("0000-0001", "14 High Street", None, None,
         "SW1A 1AA", "SW1A", "SW", "100000001",
         100.0, "C", 72, "2019-08-01", "2019-08-05",
         "Flat", "1900-1929", "Semi-Detached", "owner-occupied", "marketed sale"),
    ]
    df = _run(tmp_path, monkeypatch, ppd_rows, epc_rows)
    assert len(df) == 1
    row = df.iloc[0]
    assert row["has_epc"] is True or row["has_epc"] == True
    assert row["epc_current_energy_rating"] == "C"
    assert row["price_per_sqm"] == 4000.0  # 400000 / 100
    assert row["epc_count"] == 1


def test_unmatched_transaction_keeps_ppd_data_with_nulls_for_epc(tmp_path, monkeypatch):
    """A PPD txn with no EPC match still appears, with NULL EPC features."""
    ppd_rows = [
        ("{T1}", 400000, "2020-06-15", 2020, "SW1A 1AA", "SW1A", "SW",
         "14", None, "HIGH STREET", "LONDON", "F", "N", "L", "A"),
    ]
    # EPC exists for a different property — no match for T1.
    epc_rows = [
        ("0000-0001", "99 Other Road", None, None,
         "SW1A 1AB", "SW1A", "SW", "100000001",
         80.0, "D", 60, "2019-08-01", "2019-08-05",
         "Flat", "1900-1929", "Semi-Detached", "owner-occupied", "marketed sale"),
    ]
    df = _run(tmp_path, monkeypatch, ppd_rows, epc_rows)
    assert len(df) == 1
    row = df.iloc[0]
    assert not row["has_epc"]
    assert pd.isna(row["epc_current_energy_rating"])
    assert pd.isna(row["price_per_sqm"])
    assert row["epc_count"] == 0


def test_multi_epc_uses_median_floor_area_and_flags_disagreement(tmp_path, monkeypatch):
    """Two EPCs for one property: median floor area used; >10% spread flagged."""
    ppd_rows = [
        ("{T1}", 500000, "2022-01-01", 2022, "KT3 4AA", "KT3", "KT",
         "14", None, "HIGH STREET", "LONDON", "F", "N", "L", "A"),
    ]
    # Two EPCs for the same property, floor areas 90 vs 110 -> median 100,
    # disagreement (110-90)/100 = 20%.
    epc_rows = [
        ("0000-0001", "14 High Street", None, None,
         "KT3 4AA", "KT3", "KT", "100000001",
         90.0, "D", 65, "2019-08-01", "2019-08-05",
         "Flat", "1900-1929", "Semi-Detached", "owner-occupied", "marketed sale"),
        ("0000-0002", "14 High Street", None, None,
         "KT3 4AA", "KT3", "KT", "100000001",
         110.0, "C", 72, "2021-06-01", "2021-06-05",
         "Flat", "1900-1929", "Semi-Detached", "owner-occupied", "rental"),
    ]
    df = _run(tmp_path, monkeypatch, ppd_rows, epc_rows)
    row = df.iloc[0]
    assert row["epc_count"] == 2
    assert row["epc_median_floor_area"] == 100.0
    assert row["price_per_sqm"] == 5000.0  # 500000 / 100
    assert row["epc_floor_area_disagreement_pct"] == pytest.approx(0.20)
    assert row["epc_floor_area_disagrees"]  # > 10%


def test_multi_epc_picks_date_nearest_for_features(tmp_path, monkeypatch):
    """When two EPCs match, the one closest in inspection_date wins on features."""
    ppd_rows = [
        ("{T1}", 500000, "2022-01-01", 2022, "KT3 4AA", "KT3", "KT",
         "14", None, "HIGH STREET", "LONDON", "F", "N", "L", "A"),
    ]
    # EPC A: 2015 inspection (7 years before sale), rating D.
    # EPC B: 2021 inspection (7 months before sale, NEAREST), rating B.
    epc_rows = [
        ("EPC-A", "14 High Street", None, None,
         "KT3 4AA", "KT3", "KT", "100000001",
         100.0, "D", 60, "2015-08-01", "2015-08-05",
         "Flat", "1900-1929", "Semi-Detached", "owner-occupied", "marketed sale"),
        ("EPC-B", "14 High Street", None, None,
         "KT3 4AA", "KT3", "KT", "100000001",
         100.0, "B", 85, "2021-06-01", "2021-06-05",
         "Flat", "1900-1929", "Semi-Detached", "owner-occupied", "rental"),
    ]
    df = _run(tmp_path, monkeypatch, ppd_rows, epc_rows)
    row = df.iloc[0]
    assert row["epc_certificate_number"] == "EPC-B"
    assert row["epc_current_energy_rating"] == "B"
    assert row["epc_current_energy_efficiency"] == 85
    # date_diff = sale - inspection. EPC-B's inspection 2021-06-01 vs sale 2022-01-01 = ~214 days.
    assert 200 <= row["epc_date_diff_days"] <= 230


def test_row_count_preserves_ppd_total(tmp_path, monkeypatch):
    """LEFT JOIN contract: output row count == PPD row count, never duplicated."""
    ppd_rows = [
        ("{T1}", 400000, "2020-06-15", 2020, "SW1A 1AA", "SW1A", "SW",
         "14", None, "HIGH STREET", "LONDON", "F", "N", "L", "A"),
        ("{T2}", 600000, "2021-03-10", 2021, "SW1A 1AA", "SW1A", "SW",
         "14", None, "HIGH STREET", "LONDON", "F", "N", "L", "A"),
        ("{T3}", 200000, "2018-09-20", 2018, "KT3 1BB", "KT3", "KT",
         "99", None, "OTHER ROAD", "LONDON", "T", "N", "F", "A"),
    ]
    # 2 EPCs for the SW1A property — must not duplicate the SW1A txns.
    epc_rows = [
        ("EPC-1", "14 High Street", None, None,
         "SW1A 1AA", "SW1A", "SW", "100000001",
         100.0, "C", 72, "2019-01-01", "2019-01-05",
         "Flat", "1900-1929", "Semi-Detached", "owner-occupied", "marketed sale"),
        ("EPC-2", "14 High Street", None, None,
         "SW1A 1AA", "SW1A", "SW", "100000001",
         100.0, "B", 85, "2022-01-01", "2022-01-05",
         "Flat", "1900-1929", "Semi-Detached", "owner-occupied", "rental"),
    ]
    df = _run(tmp_path, monkeypatch, ppd_rows, epc_rows)
    assert len(df) == 3, f"expected 3 PPD rows, got {len(df)}"
    # SW1A txns matched, KT3 unmatched
    by_id = {r["transaction_id"]: r for _, r in df.iterrows()}
    assert by_id["{T1}"]["has_epc"]
    assert by_id["{T2}"]["has_epc"]
    assert not by_id["{T3}"]["has_epc"]


def test_normalisation_matches_ppd_module(tmp_path, monkeypatch):
    """Build's address normalisation must match ppd.normalise_address — the
    M25-wide 68.7 % match-rate gate depends on this contract."""
    import ppd
    # Common PPD shape: "FLAT 2", "14", "HIGH STREET" -> "flat 2 14 high street"
    assert ppd.normalise_address(paon="14", saon="FLAT 2", street="HIGH STREET") \
        == "flat 2 14 high street"
    # EPC mirror: address1 = "Flat 2, 14 High Street" -> same key
    epc_key = build.normalise_epc_text("Flat 2, 14 High Street")
    assert epc_key == "flat 2 14 high street"
