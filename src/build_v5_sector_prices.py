#!/usr/bin/env python3
"""
build_v5_sector_prices.py — V5-4 (data/sector_prices.parquet).

Aggregates PPD mean log-real price per postcode-sector (e.g. "SW3 4") for
each year. ~3,000 sectors in M25 vs 334 outcomes = 10x spatial resolution.
Useful for finer-grained residual surfaces and within-outcome heterogeneity
diagnostics.

Per row: sector, outcode (parent), year, n_txns, mean_log_real,
         median_log_real, p25_log_real, p75_log_real.

Output: data/sector_prices.parquet
"""
import csv
import math
import time
from pathlib import Path

import duckdb
import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import v3

ROOT = Path(__file__).resolve().parent.parent
M25 = ROOT / "data" / "m25.parquet"
CPI = ROOT / "data" / "cpi.csv"
OUT = ROOT / "data" / "sector_prices.parquet"


def main():
    t0 = time.time()
    duckdb.sql("PRAGMA disable_progress_bar")

    print("Step 1: load CPI for log-real deflation")
    cpi = v3.load_cpi(CPI)
    base_cpi = cpi.get((2020, 7))

    print("\nStep 2: extract sector from postcode + aggregate by sector-year")
    # Postcode format: "SW3 4AB" → sector "SW3 4"
    # Use SUBSTR/INSTR in DuckDB
    df = duckdb.sql(f"""
        WITH parsed AS (
            SELECT outcode,
                   -- Sector = outcode + space + first char of incode
                   outcode || ' ' || substr(split_part(postcode, ' ', 2), 1, 1) AS sector,
                   year, month(date) AS month,
                   price,
                   ln(CAST(price AS DOUBLE)) AS log_price
            FROM '{M25}'
            WHERE postcode IS NOT NULL AND outcode IS NOT NULL AND price > 0
              AND year >= 2005
        )
        SELECT outcode, sector, year, month, price, log_price
        FROM parsed
    """).df()
    print(f"  {len(df):,} PPD rows, {df['sector'].nunique():,} unique sectors")

    # Deflate
    log_real = []
    for _, r in df.iterrows():
        c = cpi.get((int(r["year"]), int(r["month"])))
        if c and c > 0:
            log_real.append(float(r["log_price"]) + math.log(base_cpi / c))
        else:
            log_real.append(np.nan)
    df["log_real"] = log_real
    df = df.dropna(subset=["log_real"])

    print("\nStep 3: aggregate per sector-year")
    agg = df.groupby(["outcode", "sector", "year"]).agg(
        n_txns=("price", "size"),
        mean_log_real=("log_real", "mean"),
        median_log_real=("log_real", "median"),
        p25_log_real=("log_real", lambda v: np.percentile(v, 25)),
        p75_log_real=("log_real", lambda v: np.percentile(v, 75)),
    ).reset_index()
    print(f"  {len(agg):,} sector-year rows")

    print("\nStep 4: write parquet")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    agg.to_parquet(OUT, index=False)
    print(f"  wrote {OUT.relative_to(ROOT)}  ({OUT.stat().st_size/1024/1024:.1f} MB)")

    # Stats
    print(f"\n  Sectors with most transactions (2005-2026):")
    by_sector_total = df.groupby("sector").size().sort_values(ascending=False)
    for sector, n in by_sector_total.head(10).items():
        print(f"    {sector:<10}  {n:,} txns")

    print(f"\n  Per-outcome sector counts:")
    sector_per_outcode = agg.groupby("outcode")["sector"].nunique().sort_values(ascending=False)
    print(f"    median sectors per outcode: {sector_per_outcode.median():.0f}")
    print(f"    max sectors in one outcode: {sector_per_outcode.max()} (e.g. {sector_per_outcode.idxmax()})")
    print(f"    total unique sectors: {agg['sector'].nunique():,}")
    print(f"\nDone in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
