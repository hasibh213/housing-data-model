#!/usr/bin/env python3
"""
build_v5_epc_features_by_outcode.py — V5-1c (data/epc_features_by_outcode.csv).

Aggregates ALL EPCs per outcode (no point-in-time guard) to produce
outcome-level property-mix features at ~100% coverage. These are stable
characteristics of the housing stock that don't change much over time:

  - median floor area
  - mean current_energy_efficiency
  - share by built_form (Detached, Semi, Mid-Terrace, End-Terrace, Flat)
  - share by construction_age_band (pre-1900, 1900-1929, ..., post-2012)
  - share by property_type (Flat, House, Bungalow, Maisonette, Park)

Since we're not back-applying to individual sales, V2-3's £/m²
contamination concern doesn't apply. We're describing the stock,
not the transaction.

Output: data/epc_features_by_outcode.csv (~334 outcodes, near-100% coverage)
"""
import csv
import time
from collections import Counter
from pathlib import Path

import duckdb
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
M25_EPC = ROOT / "data" / "m25_epc.parquet"
OUT = ROOT / "data" / "epc_features_by_outcode.csv"


def main():
    t0 = time.time()
    duckdb.sql("PRAGMA disable_progress_bar")

    print("Step 1: load all EPCs grouped by outcode")
    df = duckdb.sql(f"""
        SELECT outcode, total_floor_area, current_energy_efficiency,
               built_form, construction_age_band, property_type
        FROM '{M25_EPC}'
        WHERE outcode IS NOT NULL
          AND total_floor_area > 0 AND total_floor_area < 1000
    """).df()
    print(f"  {len(df):,} EPCs across {df['outcode'].nunique()} outcomes")

    print("\nStep 2: aggregate per outcode")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for oc, grp in df.groupby("outcode"):
        n = len(grp)
        row = {
            "outcode": oc,
            "n_epcs": n,
            "median_floor_area_m2": round(grp["total_floor_area"].median(), 1),
            "p25_floor_area_m2": round(grp["total_floor_area"].quantile(0.25), 1),
            "p75_floor_area_m2": round(grp["total_floor_area"].quantile(0.75), 1),
            "mean_energy_efficiency": round(grp["current_energy_efficiency"].mean(), 1),
        }
        # Built form shares
        bf_counts = grp["built_form"].fillna("Unknown").value_counts()
        for bf in ["Detached", "Semi-Detached", "End-Terrace", "Mid-Terrace",
                   "Enclosed End-Terrace", "Enclosed Mid-Terrace"]:
            row[f"share_bf_{bf.lower().replace('-', '_')}"] = round(
                bf_counts.get(bf, 0) / n, 4)
        # Property type shares (flat/house/bungalow/maisonette/park-home)
        pt_counts = grp["property_type"].fillna("Unknown").value_counts()
        for pt in ["Flat", "House", "Bungalow", "Maisonette", "Park home"]:
            row[f"share_pt_{pt.lower().replace(' ', '_')}"] = round(
                pt_counts.get(pt, 0) / n, 4)
        # Age band shares (decoded from "England and Wales: 1900-1929" etc.)
        age_counts = Counter()
        for ab in grp["construction_age_band"].dropna():
            if "before 1900" in ab.lower() or "pre-1900" in ab.lower():
                age_counts["pre_1900"] += 1
            elif "1900-1929" in ab:
                age_counts["1900_1929"] += 1
            elif "1930-1949" in ab:
                age_counts["1930_1949"] += 1
            elif "1950-1966" in ab:
                age_counts["1950_1966"] += 1
            elif "1967-1975" in ab:
                age_counts["1967_1975"] += 1
            elif "1976-1982" in ab:
                age_counts["1976_1982"] += 1
            elif "1983-1990" in ab:
                age_counts["1983_1990"] += 1
            elif "1991-1995" in ab:
                age_counts["1991_1995"] += 1
            elif "1996-2002" in ab:
                age_counts["1996_2002"] += 1
            elif "2003-2006" in ab:
                age_counts["2003_2006"] += 1
            elif "2007-2011" in ab:
                age_counts["2007_2011"] += 1
            elif "2012 onwards" in ab or "post-2012" in ab.lower():
                age_counts["post_2012"] += 1
        for band in ("pre_1900", "1900_1929", "1930_1949", "1950_1966",
                     "1967_1975", "1976_1982", "1983_1990", "1991_1995",
                     "1996_2002", "2003_2006", "2007_2011", "post_2012"):
            row[f"share_age_{band}"] = round(age_counts.get(band, 0) / n, 4)
        rows.append(row)

    print(f"  aggregated {len(rows)} outcomes")

    print("\nStep 3: write CSV")
    fieldnames = list(rows[0].keys()) if rows else []
    with OUT.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    print(f"  wrote {OUT.relative_to(ROOT)}")

    # Stats
    print(f"\n  Outcomes with smallest median floor area:")
    smalls = sorted([(r["outcode"], r["median_floor_area_m2"], r["n_epcs"]) for r in rows],
                    key=lambda x: x[1])
    for oc, fa, n in smalls[:10]:
        print(f"    {oc:<6}  {fa:>5.1f} m²   n={n:,}")
    print(f"\n  Outcomes with largest median floor area:")
    for oc, fa, n in smalls[-10:]:
        print(f"    {oc:<6}  {fa:>5.1f} m²   n={n:,}")
    print(f"\nDone in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
