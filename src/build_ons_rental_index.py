#!/usr/bin/env python3
"""
build_ons_rental_index.py — V4-9 (data/rental_index_by_la.csv).

Parses the ONS Price Index of Private Rents (IPHRP) monthly XLSX and
extracts the per-LA rental index time series. ONS publishes this back to
January 2015 for ~370 UK local authorities.

Output: data/rental_index_by_la.csv
  year_month, area_code, area_name, region, rental_index_2023_100,
  monthly_change_pct, annual_change_pct, rental_price_gbp_pcm

Use cases for V4-9 onward:
  - Combine with V2-5 repeat-sales index (sale-price growth per outcode-year)
    to compute rental-vs-sale divergence per LA per year
  - Diverging rental yields = a tradeable signal (yield compression often
    precedes capital-price corrections; yield expansion often precedes
    capital-price recovery)
  - Cross-validate V4-5 finding: did rental prices ALSO drop in
    investor-heavy areas post-Renters'-Rights, or only sale prices?
    Different patterns imply different stories.
"""
import csv
import time
from datetime import datetime
from pathlib import Path

import openpyxl

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "ons_iphrp.xlsx"
OUT = ROOT / "data" / "rental_index_by_la.csv"


def main():
    t0 = time.time()
    print(f"Loading {RAW.name} ({RAW.stat().st_size / 1024 / 1024:.1f} MB) ...")
    wb = openpyxl.load_workbook(RAW, read_only=True, data_only=True)
    ws = wb["Table 1"]
    print(f"  max_row={ws.max_row}, max_col={ws.max_column}")

    # Header on row 3
    headers = None
    rows_out = []
    for i, row in enumerate(ws.iter_rows(min_row=1, values_only=True), 1):
        if i == 3:
            headers = row
            continue
        if i < 4:
            continue
        if not row or row[0] is None:
            continue

        time_period = row[0]
        area_code = row[1]
        area_name = row[2]
        region = row[3]
        index_value = row[4]
        monthly_change = row[5]
        annual_change = row[6]
        rental_price = row[7]

        if isinstance(time_period, datetime):
            ym = time_period.strftime("%Y-%m")
        else:
            ym = str(time_period)

        def safe_float(v):
            if v is None or isinstance(v, str) and v.strip() in ("[x]", "[z]", ""):
                return None
            try:
                return float(v)
            except (ValueError, TypeError):
                return None

        rows_out.append({
            "year_month": ym,
            "area_code": area_code,
            "area_name": area_name,
            "region": region if region != "[z]" else "",
            "rental_index": safe_float(index_value),
            "monthly_change_pct": safe_float(monthly_change),
            "annual_change_pct": safe_float(annual_change),
            "rental_price_gbp_pcm": safe_float(rental_price),
        })

    print(f"  parsed {len(rows_out):,} rows")
    unique_areas = set(r["area_name"] for r in rows_out)
    print(f"  {len(unique_areas)} unique areas")

    # Filter to UK + England + London regions + LAs (skip ward/MSOA level
    # if any; we want LA-level granularity)
    london_areas = set(r["area_name"] for r in rows_out
                       if (r.get("region", "") or "").upper() == "LONDON"
                       or "London" in (r["area_name"] or ""))
    print(f"  {len(london_areas)} London-area areas: "
          f"{sorted(london_areas)[:10]}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[
            "year_month", "area_code", "area_name", "region",
            "rental_index", "monthly_change_pct", "annual_change_pct",
            "rental_price_gbp_pcm"])
        w.writeheader()
        for r in rows_out:
            w.writerow(r)
    size_kb = OUT.stat().st_size / 1024
    print(f"\nWrote {OUT.relative_to(ROOT)}  "
          f"({len(rows_out):,} rows, {size_kb:.0f} KB, {time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
