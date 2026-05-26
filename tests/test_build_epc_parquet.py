"""
Tests for src/build_epc_parquet.py — the M25 EPC parquet builder.

Mirrors test_build_parquet.py's pattern: a tiny synthetic EPC CSV exercises
the filter and the TRY_CAST contract so a regression in the area regex,
schema-drift handling, or numeric/date casting fails here instead of silently
producing a wrong parquet that V2-1's £/m² derivation treats as truth.
"""
from pathlib import Path

import duckdb
import pytest

import build_epc_parquet


# EPC certificates CSV header — matches the bulk download. The full file has
# ~40 columns; we exercise the ones the build keeps + a handful of others to
# verify they are dropped rather than carried through.
EPC_HEADER = (
    "certificate_number,address1,address2,address3,postcode,uprn,"
    "current_energy_rating,current_energy_efficiency,total_floor_area,"
    "inspection_date,lodgement_date,property_type,construction_age_band,"
    "built_form,tenure,transaction_type,environment_impact_potential\n"
)


def _epc_csv_line(
    certificate_number="0000-0000-0000-0000-0001",
    # Default address1 deliberately has NO comma — production EPC CSV quotes
    # commas inside fields, our synthetic does not (keep the fixture simple).
    address1="14 High Street", address2="", address3="",
    postcode="SW1A 1AA",
    uprn="100000000001",
    current_energy_rating="C", current_energy_efficiency="72",
    total_floor_area="100.0",
    inspection_date="2023-06-15", lodgement_date="2023-06-20",
    property_type="House", construction_age_band="1900-1929",
    built_form="Semi-Detached", tenure="owner-occupied",
    transaction_type="marketed sale", environment_impact_potential="55",
):
    """Build one row in EPC's CSV format (16-column subset + 1 dropped col)."""
    return (f"{certificate_number},{address1},{address2},{address3},"
            f"{postcode},{uprn},{current_energy_rating},"
            f"{current_energy_efficiency},{total_floor_area},"
            f"{inspection_date},{lodgement_date},{property_type},"
            f"{construction_age_band},{built_form},{tenure},"
            f"{transaction_type},{environment_impact_potential}\n")


def _write_epc(tmp_path, lines):
    """Write one EPC yearly CSV that build_epc_parquet's glob will match."""
    csv = tmp_path / "certificates-2024.csv"
    csv.write_text(EPC_HEADER + "".join(lines))
    return csv


def test_main_filters_to_m25_areas_and_excludes_others(tmp_path, monkeypatch):
    """Only postcode areas in M25_AREAS survive; out-of-M25 areas are dropped."""
    _write_epc(tmp_path, [
        _epc_csv_line(postcode="SW1A 1AA"),    # SW — M25
        _epc_csv_line(postcode="KT3 4BB"),     # KT — M25
        _epc_csv_line(postcode="M1 1AA"),      # M — Manchester, dropped
        _epc_csv_line(postcode="B1 1AA"),      # B — Birmingham, dropped
        _epc_csv_line(postcode="RM7 0AA"),     # RM — M25
    ])
    out = tmp_path / "m25_epc.parquet"
    monkeypatch.setattr(build_epc_parquet, "EPC_GLOB",
                        str(tmp_path / "certificates-*.csv"))
    monkeypatch.setattr(build_epc_parquet, "OUT", out)
    build_epc_parquet.main()

    rows = duckdb.sql(f"SELECT area FROM '{out}' ORDER BY area").fetchall()
    areas = {a for (a,) in rows}
    assert areas == {"KT", "RM", "SW"}, areas
    assert "M" not in areas
    assert "B" not in areas


def test_main_try_cast_yields_null_for_malformed_floor_area(tmp_path, monkeypatch):
    """A malformed total_floor_area becomes NULL, not an aborted scan."""
    _write_epc(tmp_path, [
        _epc_csv_line(total_floor_area="100.0", postcode="SW1A 1AA"),
        _epc_csv_line(total_floor_area="not a number", postcode="KT3 4BB"),
        _epc_csv_line(total_floor_area="75.5", postcode="SW1A 1AC"),
    ])
    out = tmp_path / "m25_epc.parquet"
    monkeypatch.setattr(build_epc_parquet, "EPC_GLOB",
                        str(tmp_path / "certificates-*.csv"))
    monkeypatch.setattr(build_epc_parquet, "OUT", out)
    build_epc_parquet.main()

    nulls = duckdb.sql(
        f"SELECT count(*) FROM '{out}' WHERE total_floor_area IS NULL"
    ).fetchone()[0]
    assert nulls == 1
    valid = duckdb.sql(
        f"SELECT total_floor_area FROM '{out}' "
        f"WHERE total_floor_area IS NOT NULL ORDER BY total_floor_area"
    ).fetchall()
    assert [v for (v,) in valid] == [75.5, 100.0]


def test_main_derives_outcode_and_area_from_postcode(tmp_path, monkeypatch):
    """The `outcode` is the outward code; `area` is the leading letters."""
    _write_epc(tmp_path, [
        _epc_csv_line(postcode="SW19 1AA"),    # SW / SW19
        _epc_csv_line(postcode="EC1A 1BB"),    # EC / EC1A
        _epc_csv_line(postcode="KT3 4AA"),     # KT / KT3
    ])
    out = tmp_path / "m25_epc.parquet"
    monkeypatch.setattr(build_epc_parquet, "EPC_GLOB",
                        str(tmp_path / "certificates-*.csv"))
    monkeypatch.setattr(build_epc_parquet, "OUT", out)
    build_epc_parquet.main()

    rows = duckdb.sql(
        f"SELECT area, outcode FROM '{out}' ORDER BY outcode"
    ).fetchall()
    assert rows == [("EC", "EC1A"), ("KT", "KT3"), ("SW", "SW19")]


def test_main_excludes_rows_with_empty_postcode(tmp_path, monkeypatch):
    """EPC rows with empty postcodes are filtered out by the explicit guard."""
    _write_epc(tmp_path, [
        _epc_csv_line(postcode="SW1A 1AA"),
        _epc_csv_line(postcode=""),
    ])
    out = tmp_path / "m25_epc.parquet"
    monkeypatch.setattr(build_epc_parquet, "EPC_GLOB",
                        str(tmp_path / "certificates-*.csv"))
    monkeypatch.setattr(build_epc_parquet, "OUT", out)
    build_epc_parquet.main()

    rows = duckdb.sql(f"SELECT count(*) FROM '{out}'").fetchone()[0]
    assert rows == 1


def test_main_drops_columns_not_in_narrow_schema(tmp_path, monkeypatch):
    """The build narrows ~40 EPC columns to ~16; the dropped ones do not survive."""
    _write_epc(tmp_path, [_epc_csv_line(postcode="SW1A 1AA")])
    out = tmp_path / "m25_epc.parquet"
    monkeypatch.setattr(build_epc_parquet, "EPC_GLOB",
                        str(tmp_path / "certificates-*.csv"))
    monkeypatch.setattr(build_epc_parquet, "OUT", out)
    build_epc_parquet.main()

    cols = {c[0] for c in duckdb.sql(
        f"DESCRIBE SELECT * FROM '{out}'").fetchall()}
    # In: kept.
    assert "total_floor_area" in cols
    assert "current_energy_rating" in cols
    assert "inspection_date" in cols
    # Out: dropped.
    assert "environment_impact_potential" not in cols
