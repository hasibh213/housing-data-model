#!/usr/bin/env python3
"""
build_investor_share.py — V4-2 (data/investor_share.csv).

Builds per-outcode-year time series of "investor share of transactions"
using HM Land Registry PPD's ppd_category field.

About the proxy (BE HONEST about what it measures):

  PPD ppd_category = A means a Standard Price Paid entry. This is the
  vast majority of sales — typically an owner-occupier or owner-investor
  buying a residential property.

  PPD ppd_category = B means an Additional Price Paid entry. This
  includes transfers under a power of sale (repossessions), buy-to-let
  where they can be identified, sales to non-private individuals
  (companies), and sales of mixed residential/commercial properties.

  Category B share is therefore a PROXY for investor / non-standard
  transactions — NOT a pure investor measure. Repossessions inflate B
  in distressed-market years; corporate purchases inflate B in areas
  with PRS large-scale investors. Genuine BTL investors are mixed in.

  Cleaner data exists (HMRC SDLT additional-dwelling surcharge receipts
  per region) but is aggregated to local-authority level, not outcode.
  The PPD-derived B share is the best outcode-granular proxy available
  without paid data.

Useful properties of B share for V4:
  - M25-wide share rose from ~7.5% (2014) to ~20% (2019-2024)
    — captures the post-2016 SDLT-surcharge era + post-2020 PRS push
  - Per-outcode variation in B share is real: outer-London commuter
    belt (CR, BR, KT) has higher B share than central residential (W1,
    SW1) — consistent with BTL geography
  - As a feature for V2-2, B-share captures "this outcode has lots of
    non-owner-occupier activity" which is a hedonic-relevant signal

Output: data/investor_share.csv
  outcode,year,n_total,n_category_b,investor_share_pct
  SE1,2014,1234,123,9.97
  ...
"""
import csv
import time
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parent.parent
M25_PARQUET = ROOT / "data" / "m25.parquet"
OUT = ROOT / "data" / "investor_share.csv"

MIN_YEAR = 2014  # PPD category B only useful post-2014 (data quality)
MIN_TXNS_PER_CELL = 5  # need >= 5 transactions to compute a meaningful share


def main():
    t0 = time.time()
    duckdb.sql("PRAGMA disable_progress_bar")

    print(f"Computing per-outcode-year investor share from "
          f"{M25_PARQUET.name} (>= {MIN_YEAR}) ...")
    df = duckdb.sql(f"""
        SELECT outcode,
               year,
               count(*) AS n_total,
               sum(CASE WHEN ppd_category = 'B' THEN 1 ELSE 0 END) AS n_category_b,
               100.0 * sum(CASE WHEN ppd_category = 'B' THEN 1 ELSE 0 END) / count(*)
                   AS investor_share_pct
        FROM '{M25_PARQUET}'
        WHERE year >= {MIN_YEAR}
          AND outcode IS NOT NULL
          AND ppd_category IS NOT NULL
        GROUP BY outcode, year
        HAVING count(*) >= {MIN_TXNS_PER_CELL}
        ORDER BY outcode, year
    """).df()
    print(f"  {len(df):,} (outcode, year) cells")
    print(f"  {df['outcode'].nunique()} unique outcodes")
    print(f"  years: {df['year'].min()} → {df['year'].max()}")

    # M25-wide stats per year for the commit message + STATUS.md
    print(f"\nM25-wide year totals (sanity check):")
    yearly = duckdb.sql(f"""
        SELECT year,
               sum(n_total)::INT AS n_total,
               sum(n_category_b)::INT AS n_b,
               round(100.0 * sum(n_category_b) / sum(n_total), 2) AS pct_b
        FROM df
        GROUP BY year ORDER BY year
    """).df()
    print(yearly.to_string(index=False))

    # Per-outcode summary statistics (mean / range across years)
    print(f"\nPer-outcode investor-share distribution (mean across years):")
    by_oc = (df.groupby("outcode")["investor_share_pct"]
             .mean().sort_values(ascending=False))
    print(f"  top 10 (highest investor share):")
    for oc, v in by_oc.head(10).items():
        print(f"    {oc:6s}  {v:5.1f}%")
    print(f"  bottom 10 (lowest investor share):")
    for oc, v in by_oc.tail(10).items():
        print(f"    {oc:6s}  {v:5.1f}%")

    # Write the CSV
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["outcode", "year", "n_total", "n_category_b",
                    "investor_share_pct"])
        for _, r in df.iterrows():
            w.writerow([r["outcode"], int(r["year"]), int(r["n_total"]),
                        int(r["n_category_b"]),
                        round(float(r["investor_share_pct"]), 2)])
    size_kb = OUT.stat().st_size / 1024
    print(f"\nWrote {OUT.relative_to(ROOT)}  "
          f"({len(df):,} rows, {size_kb:.0f} KB, {time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
