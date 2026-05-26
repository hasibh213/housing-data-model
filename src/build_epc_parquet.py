#!/usr/bin/env python3
"""
build_epc_parquet.py — milestone V2-1 (EPC track).

A one-time DuckDB pass that filters the EPC bulk-CSV download (15 yearly files,
~55 GB unzipped) to the M25 postcode areas and writes a narrow, typed Parquet
intermediate. Every v2 EPC consumer reads m25_epc.parquet instead of re-scanning
the full bulk — the expensive scan happens once, here.

    data/domestic-csv/certificates-{2012..2026}.csv   (15 files, ~55 GB)
            |
            |  filter: postcode area in the M25 whitelist (same 20 prefixes
            |          as build_parquet.py for PPD; matches the M25 working set)
            |  cast:   total_floor_area -> DOUBLE, current_energy_efficiency -> INT,
            |          inspection_date / lodgement_date -> DATE
            |  narrow: keep only the ~14 columns V2-2's GBT model + the £/m²
            |          derivation actually need; drop the ~25 columns we do not
            v
    data/m25_epc.parquet  (columnar, compressed — the v2 EPC working set)

The schema across the 15 yearly files drifts slightly (new columns appear over
time). `union_by_name=true` handles that; missing columns become NULL in older
files. `all_varchar=true` keeps a single malformed numeric or date from
aborting the whole 30M+-row scan, and TRY_CAST coerces NULL on a bad value —
validate.py and the downstream pipelines handle NULLs explicitly.
"""
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parent.parent
EPC_GLOB = str(ROOT / "data" / "domestic-csv" / "certificates-*.csv")
OUT = ROOT / "data" / "m25_epc.parquet"

# Same 20 areas as build_parquet.py — the EPC working set is the same M25
# footprint as the PPD working set.
M25_AREAS = [
    "E", "EC", "N", "NW", "SE", "SW", "W", "WC",        # inner London
    "BR", "CR", "DA", "EN", "HA", "IG", "KT", "RM",      # outer ring
    "SM", "TW", "UB", "WD",                              # outer ring
]


def main():
    duckdb.sql("PRAGMA disable_progress_bar")
    areas = ", ".join(f"'{a}'" for a in M25_AREAS)
    query = f"""
        COPY (
            SELECT
                certificate_number,
                address1, address2, address3,
                postcode,
                split_part(postcode, ' ', 1)                                AS outcode,
                regexp_extract(split_part(postcode, ' ', 1), '^[A-Z]+')      AS area,
                uprn,
                TRY_CAST(total_floor_area AS DOUBLE)                         AS total_floor_area,
                current_energy_rating,
                TRY_CAST(current_energy_efficiency AS INTEGER)               AS current_energy_efficiency,
                TRY_CAST(inspection_date AS DATE)                            AS inspection_date,
                TRY_CAST(lodgement_date AS DATE)                             AS lodgement_date,
                property_type,
                construction_age_band,
                built_form,
                tenure,
                transaction_type
            FROM read_csv('{EPC_GLOB}',
                          all_varchar = true,
                          union_by_name = true,
                          header = true)
            WHERE regexp_extract(split_part(postcode, ' ', 1), '^[A-Z]+')
                  IN ({areas})
              AND postcode IS NOT NULL AND postcode <> ''
        ) TO '{OUT}' (FORMAT parquet)
    """
    print("Scanning EPC bulk (15 yearly CSVs in data/domestic-csv/) and "
          "filtering to the M25 postcode areas ...")
    duckdb.sql(query)

    n = duckdb.sql(f"SELECT count(*) FROM '{OUT}'").fetchone()[0]
    nulls_fa = duckdb.sql(
        f"SELECT count(*) FROM '{OUT}' WHERE total_floor_area IS NULL"
    ).fetchone()[0]
    nulls_date = duckdb.sql(
        f"SELECT count(*) FROM '{OUT}' WHERE inspection_date IS NULL"
    ).fetchone()[0]
    yr = duckdb.sql(
        f"SELECT min(extract(year FROM inspection_date)), "
        f"       max(extract(year FROM inspection_date)) FROM '{OUT}'"
    ).fetchone()
    size_mb = OUT.stat().st_size / 1e6
    try:
        rel = OUT.relative_to(ROOT)
    except ValueError:
        rel = OUT
    print(f"\nWrote {rel} — {n:,} EPC certificates, "
          f"{int(yr[0])}-{int(yr[1])}, {size_mb:.0f} MB")
    print(f"  null total_floor_area: {nulls_fa:,} ({nulls_fa/n*100:.2f}%)")
    print(f"  null inspection_date:  {nulls_date:,} ({nulls_date/n*100:.2f}%)")

    by_area = duckdb.sql(
        f"SELECT area, count(*) c FROM '{OUT}' GROUP BY 1 ORDER BY 2 DESC"
    ).fetchall()
    print("EPC certs by postcode area:")
    for area, c in by_area:
        print(f"  {area:<4} {c:>11,}")


if __name__ == "__main__":
    main()
