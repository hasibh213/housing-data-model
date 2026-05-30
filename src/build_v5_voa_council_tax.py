#!/usr/bin/env python3
"""
build_v5_voa_council_tax.py — V5-2 (data/voa_council_tax_by_outcode.csv).

Aggregates VOA Council Tax bands (CTSOP1.1, LSOA-level, free) to outcomes.
Council Tax bands A-H are the legacy proxy for property value at 1991
prices, but the BAND DISTRIBUTION per outcode is still a robust signal
for property mix — useful as a fallback property-mix control for the
75% of transactions without EPC match.

Bands:
  A: <£40k     (1991)  → cheapest
  B: £40-52k
  C: £52-68k
  D: £68-88k
  E: £88-120k
  F: £120-160k
  G: £160-320k
  H: >£320k    (1991) → most expensive

Method:
  1. Parse VOA CTSOP1.1 xlsx, filter to LSOA rows.
  2. Fetch LSOA 2021 boundary centroids from ONS Open Geography.
  3. Spatial join LSOA centroids → outcode polygons (centroid-in-polygon
     containment, same as V4-19 MSOA join).
  4. Per outcode: total properties, count per band, share per band,
     share in 'high' bands (E-H), share in 'low' bands (A-B), median band.

Output: data/voa_council_tax_by_outcode.csv
"""
import csv
import json
import time
import urllib.request
from pathlib import Path

import numpy as np
import openpyxl

ROOT = Path(__file__).resolve().parent.parent
VOA_XLSX = ROOT / "data" / "raw" / "voa_ctsop1.1_2024.xlsx"
LSOA_GEOM_CACHE = ROOT / "data" / "raw" / "lsoa_2021_pwc.geojson"
OUTCODE_POLYS = ROOT / "data" / "outcode_polygons.geojson"
OUT = ROOT / "data" / "voa_council_tax_by_outcode.csv"

# Greater London LSOAs are roughly E01000001 (City of London) to ~E01005180
# (Westminster). Cover with paginated ArcGIS REST queries.
LSOA_URL_TEMPLATE = (
    "https://services1.arcgis.com/ESMARspQHYMw9BZ9/arcgis/rest/services/"
    "LSOA_PopCentroids_EW_2021_V4/FeatureServer/0/query"
    "?where=LSOA21CD+LIKE+%27E01%25%27"
    "&outFields=LSOA21CD"
    "&outSR=4326&f=geojson&resultRecordCount=2000"
    "&resultOffset={offset}"
)


def fetch_lsoa_centroids():
    if LSOA_GEOM_CACHE.exists() and LSOA_GEOM_CACHE.stat().st_size > 100_000:
        print(f"  using cached {LSOA_GEOM_CACHE.name}")
        return json.loads(LSOA_GEOM_CACHE.read_bytes().decode("utf-8"))
    print(f"  fetching LSOA centroids in pages of 2000 ...")
    all_features = []
    offset = 0
    while True:
        url = LSOA_URL_TEMPLATE.format(offset=offset)
        req = urllib.request.Request(url, headers={"User-Agent": "housing-data-model/0.1"})
        with urllib.request.urlopen(req, timeout=120) as r:
            data = json.loads(r.read().decode("utf-8"))
        feats = data.get("features", [])
        all_features.extend(feats)
        exceeded = data.get("properties", {}).get("exceededTransferLimit")
        print(f"    offset={offset}: +{len(feats)} (cumulative {len(all_features)})")
        if not exceeded or not feats:
            break
        offset += len(feats)
    combined = {"type": "FeatureCollection", "features": all_features}
    LSOA_GEOM_CACHE.parent.mkdir(parents=True, exist_ok=True)
    LSOA_GEOM_CACHE.write_bytes(json.dumps(combined).encode("utf-8"))
    return combined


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
        if not point_in_polygon(pt, rings[0]):
            return False
        return True
    if t == "MultiPolygon":
        for poly in geom["coordinates"]:
            if point_in_polygon(pt, poly[0]):
                return True
        return False
    return False


def median_band(counts):
    """Given list of (band_letter, count), return interpolated median band."""
    band_idx = {"A": 1, "B": 2, "C": 3, "D": 4, "E": 5, "F": 6, "G": 7, "H": 8}
    total = sum(c for _, c in counts)
    if total == 0:
        return None
    half = total / 2
    cum = 0
    for b, c in sorted(counts, key=lambda x: band_idx[x[0]]):
        cum += c
        if cum >= half:
            return band_idx[b]
    return None


def main():
    t0 = time.time()

    print("Step 1: parse VOA CTSOP1.1 xlsx (LSOA-level)")
    wb = openpyxl.load_workbook(VOA_XLSX, data_only=True)
    ws = wb["CTSOP1.1_2024"]
    headers = None
    lsoa_rows = []
    for i, row in enumerate(ws.iter_rows(values_only=True)):
        if i == 4:  # row 4 has the lowercase headers
            headers = row
            continue
        if not headers or row[1] != "LSOA":
            continue
        # Columns (0-indexed from header row 4):
        # 1=geography, 2=ba_code, 3=ecode, 4=area_name, 5=band_a, ..., 12=band_h, 13=band_i, 14=all_properties
        lsoa_code = row[3]
        if not lsoa_code or not str(lsoa_code).startswith("E01"):
            continue
        def num(v):
            if v in (None, "-", "..", ""):
                return 0
            return int(v) if isinstance(v, (int, float)) else 0
        lsoa_rows.append({
            "lsoa": lsoa_code,
            "area_name": row[4],
            "band_a": num(row[5]),
            "band_b": num(row[6]),
            "band_c": num(row[7]),
            "band_d": num(row[8]),
            "band_e": num(row[9]),
            "band_f": num(row[10]),
            "band_g": num(row[11]),
            "band_h": num(row[12]),
            "total": num(row[14]),
        })
    print(f"  {len(lsoa_rows)} LSOAs in England with VOA data")

    print("\nStep 2: fetch LSOA 2021 PWC centroids")
    geom = fetch_lsoa_centroids()
    lsoa_pts = {}
    for feat in geom["features"]:
        code = feat["properties"].get("LSOA21CD") or feat["properties"].get("lsoa21cd")
        g = feat["geometry"]
        if g["type"] == "Point":
            lsoa_pts[code] = g["coordinates"][:2]
    print(f"  {len(lsoa_pts)} LSOA centroids loaded")

    print("\nStep 3: spatial-join LSOA centroids → outcode polygons (M25)")
    poly_gj = json.loads(OUTCODE_POLYS.read_text())
    outcode_features = [(f["properties"]["outcode"], f["geometry"])
                        for f in poly_gj["features"]]
    print(f"  {len(outcode_features)} outcode polygons")

    lsoa_to_outcode = {}
    misses = 0
    for lsoa in lsoa_pts:
        pt = lsoa_pts[lsoa]
        hit = None
        for oc, geom in outcode_features:
            if point_in_feature(pt, geom):
                hit = oc
                break
        if hit:
            lsoa_to_outcode[lsoa] = hit
        else:
            misses += 1
    print(f"  matched {len(lsoa_to_outcode)} LSOAs to outcodes ({misses} outside M25)")

    print("\nStep 4: aggregate per outcode")
    per_outcode = {}
    for r in lsoa_rows:
        oc = lsoa_to_outcode.get(r["lsoa"])
        if not oc:
            continue
        agg = per_outcode.setdefault(oc, {
            "band_a": 0, "band_b": 0, "band_c": 0, "band_d": 0,
            "band_e": 0, "band_f": 0, "band_g": 0, "band_h": 0,
            "total": 0, "lsoa_count": 0,
        })
        for b in ("a", "b", "c", "d", "e", "f", "g", "h"):
            agg[f"band_{b}"] += r[f"band_{b}"]
        agg["total"] += r["total"]
        agg["lsoa_count"] += 1

    print(f"  {len(per_outcode)} outcodes with VOA data")

    print("\nStep 5: derive median band + high/low share + write CSV")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    band_letters = ["A", "B", "C", "D", "E", "F", "G", "H"]
    with OUT.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "outcode", "total_properties", "lsoa_count",
            "share_a", "share_b", "share_c", "share_d",
            "share_e", "share_f", "share_g", "share_h",
            "share_low_ab", "share_mid_cd", "share_high_efgh",
            "median_band_idx", "voa_year",
        ])
        for oc in sorted(per_outcode):
            agg = per_outcode[oc]
            total = agg["total"]
            if total == 0:
                continue
            shares = {b: agg[f"band_{b.lower()}"] / total for b in band_letters}
            counts = [(b, agg[f"band_{b.lower()}"]) for b in band_letters]
            med = median_band(counts)
            w.writerow([
                oc, total, agg["lsoa_count"],
                round(shares["A"], 4), round(shares["B"], 4),
                round(shares["C"], 4), round(shares["D"], 4),
                round(shares["E"], 4), round(shares["F"], 4),
                round(shares["G"], 4), round(shares["H"], 4),
                round(shares["A"] + shares["B"], 4),
                round(shares["C"] + shares["D"], 4),
                round(shares["E"] + shares["F"] + shares["G"] + shares["H"], 4),
                med, 2024,
            ])
    print(f"  wrote {OUT.relative_to(ROOT)}")

    # Summary stats
    high_share = [(oc, p["band_g"] + p["band_h"]) for oc, p in per_outcode.items()]
    high_share = [(oc, n / per_outcode[oc]["total"])
                  for oc, n in high_share if per_outcode[oc]["total"] > 0]
    high_share.sort(key=lambda x: x[1], reverse=True)
    print(f"\n  TOP 10 outcodes by share in bands G+H (highest-value):")
    for oc, s in high_share[:10]:
        print(f"    {oc:<6}  {s*100:>5.1f}%   ({per_outcode[oc]['total']:,} properties)")
    print(f"\n  BOTTOM 10 outcodes by share in bands G+H:")
    for oc, s in high_share[-10:]:
        print(f"    {oc:<6}  {s*100:>5.1f}%   ({per_outcode[oc]['total']:,} properties)")

    print(f"\nDone in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
