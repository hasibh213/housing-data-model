#!/usr/bin/env python3
"""
build_parquet.py — milestone V2-0.

A one-time DuckDB pass that filters HM Land Registry Price Paid Data to the M25
and writes a typed Parquet intermediate. Every v2 pipeline reads m25.parquet
instead of re-scanning the 5.4 GB CSV — the expensive scan happens once, here.

    data/pp-complete.csv  (5.4 GB, ~31M rows, England & Wales, all-varchar)
            |
            |  filter: postcode area in the M25 whitelist
            |  cast:   price -> BIGINT, date -> DATE, year -> INTEGER
            v
    data/m25.parquet  (columnar, compressed — the v2 working set)

The M25 filter is a postcode-AREA whitelist — the leading letters of the
outward code — not a precise boundary. It is deliberately a little generous:
a few outer areas (WD, parts of EN/DA) spill beyond the motorway. That is fine,
the parquet is an intermediate and later pipelines narrow it with real
coordinates. Erring inclusive avoids clipping genuine M25 areas.

TRY_CAST is used for price/date/year so a single malformed row yields NULLs
rather than aborting the whole 31M-row scan; validate.py and the downstream
pipelines handle any NULLs explicitly.
"""
from pathlib import Path

import duckdb

from ppd import PPD_NAMES

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "pp-complete.csv"
OUT = ROOT / "data" / "m25.parquet"

# Postcode areas (the leading letters of an outward code) overlapping the M25:
# the eight London areas plus the surrounding areas the motorway encloses.
M25_AREAS = [
    "E", "EC", "N", "NW", "SE", "SW", "W", "WC",        # inner London
    "BR", "CR", "DA", "EN", "HA", "IG", "KT", "RM",      # outer ring
    "SM", "TW", "UB", "WD",                              # outer ring
]


def main():
    names = "[" + ", ".join(f"'{n}'" for n in PPD_NAMES) + "]"
    areas = ", ".join(f"'{a}'" for a in M25_AREAS)
    query = f"""
        COPY (
            SELECT
                transaction_id,
                TRY_CAST(price AS BIGINT)                   AS price,
                TRY_CAST(substr(date, 1, 10) AS DATE)       AS date,
                TRY_CAST(substr(date, 1, 4) AS INTEGER)     AS year,
                postcode,
                split_part(postcode, ' ', 1)                AS outcode,
                regexp_extract(split_part(postcode, ' ', 1), '^[A-Z]+') AS area,
                property_type,
                old_new,
                duration,
                paon, saon, street, locality,
                ppd_category
            FROM read_csv('{DATA}', header = false, all_varchar = true,
                          names = {names})
            WHERE regexp_extract(split_part(postcode, ' ', 1), '^[A-Z]+')
                  IN ({areas})
              AND postcode IS NOT NULL AND postcode <> ''
        ) TO '{OUT}' (FORMAT parquet)
    """
    print(f"Scanning {DATA.name} ({DATA.stat().st_size / 1e9:.1f} GB), "
          f"filtering to the M25 postcode areas ...")
    duckdb.sql(query)

    n = duckdb.sql(f"SELECT count(*) FROM '{OUT}'").fetchone()[0]
    yr = duckdb.sql(f"SELECT min(year), max(year) FROM '{OUT}'").fetchone()
    nulls = duckdb.sql(
        f"SELECT count(*) FROM '{OUT}' WHERE price IS NULL OR date IS NULL"
    ).fetchone()[0]
    size_mb = OUT.stat().st_size / 1e6
    # OUT may be monkeypatched outside ROOT in tests; fall back gracefully.
    try:
        rel = OUT.relative_to(ROOT)
    except ValueError:
        rel = OUT
    print(f"\nWrote {rel} — {n:,} rows, {yr[0]}-{yr[1]}, "
          f"{size_mb:.0f} MB ({nulls:,} rows with a null price/date)")

    by_area = duckdb.sql(
        f"SELECT area, count(*) c FROM '{OUT}' GROUP BY 1 ORDER BY 2 DESC"
    ).fetchall()
    print("rows by postcode area:")
    for area, c in by_area:
        print(f"  {area:<4} {c:>11,}")


if __name__ == "__main__":
    main()
