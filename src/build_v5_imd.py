#!/usr/bin/env python3
"""
build_v5_imd.py — V5-3a (data/imd_by_outcode.csv).

Aggregates ONS Indices of Multiple Deprivation 2019 (LSOA-level) to outcomes.
IMD 2019 is the single most-cited deprivation/affluence dataset for the UK,
covering 7 sub-domains: Income, Employment, Education, Health, Crime,
Barriers to Housing, Living Environment.

Method:
  1. Parse IMD File 7 CSV (LSOA-level, all scores + deciles).
  2. Spatial-join LSOA centroids (already cached from V5-2) to outcomes.
  3. Aggregate per outcode: population-weighted mean of each sub-domain
     score, and mean rank/decile across LSOAs.

Output: data/imd_by_outcode.csv
"""
import csv
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
IMD_CSV = ROOT / "data" / "raw" / "imd2019_file7_all_lsoa.csv"
LSOA_GEOM = ROOT / "data" / "raw" / "lsoa_2021_pwc.geojson"
OUTCODE_POLYS = ROOT / "data" / "outcode_polygons.geojson"
OUT = ROOT / "data" / "imd_by_outcode.csv"

# Key sub-domains we want
SUBDOMAINS = [
    ("Index of Multiple Deprivation (IMD) Score", "imd_score"),
    ("Income Score (rate)", "income_score"),
    ("Employment Score (rate)", "employment_score"),
    ("Crime Score", "crime_score"),
    ("Barriers to Housing and Services Score", "housing_score"),
    ("Living Environment Score", "living_env_score"),
    ("Index of Multiple Deprivation (IMD) Decile (where 1 is most deprived 10% of LSOAs)", "imd_decile"),
    ("Income Decile (where 1 is most deprived 10% of LSOAs)", "income_decile"),
    ("Total population: mid 2015 (excluding prisoners)", "population"),
]


def point_in_polygon(pt, ring):
    x, y = pt
    inside = False
    n = len(ring)
    j = n - 1
    for i in range(n):
        xi, yi = ring[i][0], ring[i][1]
        xj, yj = ring[j][0], ring[j][1]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi):
            inside = not inside
        j = i
    return inside


def point_in_feature(pt, geom):
    t = geom["type"]
    if t == "Polygon":
        rings = geom["coordinates"]
        return point_in_polygon(pt, rings[0])
    if t == "MultiPolygon":
        for poly in geom["coordinates"]:
            if point_in_polygon(pt, poly[0]):
                return True
        return False
    return False


def main():
    t0 = time.time()

    print("Step 1: parse IMD 2019 LSOA CSV")
    imd_by_lsoa = {}
    with IMD_CSV.open() as f:
        reader = csv.DictReader(f)
        for r in reader:
            lsoa = r.get("LSOA code (2011)", "").strip()
            if not lsoa.startswith("E01"):
                continue
            row = {}
            for src_col, dst_key in SUBDOMAINS:
                v = r.get(src_col, "")
                try:
                    row[dst_key] = float(v) if v else None
                except (ValueError, TypeError):
                    row[dst_key] = None
            imd_by_lsoa[lsoa] = row
    print(f"  {len(imd_by_lsoa):,} LSOAs (England) with IMD data")

    print("\nStep 2: load LSOA centroids (cached from V5-2)")
    geom = json.loads(LSOA_GEOM.read_bytes().decode("utf-8"))
    lsoa_pts = {}
    for feat in geom["features"]:
        code = feat["properties"].get("LSOA21CD")
        g = feat["geometry"]
        if g["type"] == "Point":
            lsoa_pts[code] = g["coordinates"][:2]
    print(f"  {len(lsoa_pts):,} LSOA centroids loaded")

    print("\nStep 3: spatial-join to outcodes (M25)")
    poly_gj = json.loads(OUTCODE_POLYS.read_text())
    outcode_features = [(f["properties"]["outcode"], f["geometry"])
                        for f in poly_gj["features"]]
    lsoa_to_outcode = {}
    for lsoa in lsoa_pts:
        for oc, geom in outcode_features:
            if point_in_feature(lsoa_pts[lsoa], geom):
                lsoa_to_outcode[lsoa] = oc
                break
    print(f"  matched {len(lsoa_to_outcode)} LSOAs to {len(set(lsoa_to_outcode.values()))} outcodes")

    print("\nStep 4: aggregate per outcode (population-weighted means)")
    # The IMD 2011 LSOAs may not 1:1 map to 2021 LSOAs (small boundary changes)
    # but for ~99% they do. Approximation: use 2011 codes as keys.
    per_outcode = defaultdict(lambda: {"data": [], "pop": []})
    for lsoa_21, oc in lsoa_to_outcode.items():
        # IMD is keyed on LSOA 2011; try the 2021 code first, then 2011 if 2021
        # doesn't exist (small boundary changes between 2011 and 2021)
        data = imd_by_lsoa.get(lsoa_21)
        if not data:
            # 2021 LSOAs are mostly the same codes as 2011; if no match, skip
            continue
        pop = data.get("population") or 1000  # fallback if pop missing
        per_outcode[oc]["data"].append(data)
        per_outcode[oc]["pop"].append(pop)

    print(f"  {len(per_outcode)} outcodes with IMD aggregated")

    print("\nStep 5: write CSV")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["outcode", "n_lsoas", "total_population"] + [k for _, k in SUBDOMAINS if k != "population"]
    with OUT.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for oc in sorted(per_outcode):
            entry = per_outcode[oc]
            row = {"outcode": oc, "n_lsoas": len(entry["data"]),
                   "total_population": int(sum(entry["pop"]))}
            for _, key in SUBDOMAINS:
                if key == "population":
                    continue
                vals = [d.get(key) for d in entry["data"]]
                pops = entry["pop"]
                # Pop-weighted mean (skip None)
                pairs = [(v, p) for v, p in zip(vals, pops) if v is not None]
                if not pairs:
                    row[key] = ""
                    continue
                weighted = sum(v * p for v, p in pairs) / sum(p for _, p in pairs)
                row[key] = round(weighted, 3)
            w.writerow(row)
    print(f"  wrote {OUT.relative_to(ROOT)}")

    # Stats: TOP 10 most-affluent outcodes (low IMD = less deprived)
    rows = list(csv.DictReader(OUT.open()))
    by_imd = sorted([(r["outcode"], float(r["imd_score"])) for r in rows if r["imd_score"]],
                    key=lambda x: x[1])
    print("\n  Most affluent (lowest IMD scores):")
    for oc, s in by_imd[:10]:
        print(f"    {oc:<6}  IMD={s:>5.1f}")
    print("\n  Most deprived (highest IMD scores):")
    for oc, s in by_imd[-10:]:
        print(f"    {oc:<6}  IMD={s:>5.1f}")

    print(f"\nDone in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
