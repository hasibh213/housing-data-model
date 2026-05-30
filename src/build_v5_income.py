#!/usr/bin/env python3
"""
build_v5_income.py — V5-3c (data/income_by_outcode.csv).

ONS Small Area Income Estimates (financial year ending March 2020).
Total annual household income at MSOA level, aggregated to outcode.

Output: data/income_by_outcode.csv
"""
import csv
import json
import time
from pathlib import Path

import openpyxl

ROOT = Path(__file__).resolve().parent.parent
ONS_XLSX = ROOT / "data" / "raw" / "ons_income_msoa_2020_full.xlsx"
MSOA_GEOM = ROOT / "data" / "raw" / "msoa_2021_bgc.geojson"
OUTCODE_POLYS = ROOT / "data" / "outcode_polygons.geojson"
OUT = ROOT / "data" / "income_by_outcode.csv"


def point_in_polygon(pt, ring):
    x, y = pt
    inside = False
    n = len(ring); j = n - 1
    for i in range(n):
        xi, yi = ring[i][0], ring[i][1]
        xj, yj = ring[j][0], ring[j][1]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi):
            inside = not inside
        j = i
    return inside


def point_in_feature(pt, geom):
    if geom["type"] == "Polygon":
        return point_in_polygon(pt, geom["coordinates"][0])
    if geom["type"] == "MultiPolygon":
        return any(point_in_polygon(pt, poly[0]) for poly in geom["coordinates"])
    return False


def parse_income_sheet(wb, sheet_name, key_col_label):
    ws = wb[sheet_name]
    out = {}
    for i, row in enumerate(ws.iter_rows(values_only=True)):
        if i < 5:
            continue
        if not row[0] or not str(row[0]).startswith("E02"):
            continue
        try:
            out[row[0]] = int(row[6])
        except (ValueError, TypeError):
            pass
    return out


def main():
    t0 = time.time()

    print("Step 1: parse ONS income xlsx (4 sheets: total/net/before/after housing)")
    wb = openpyxl.load_workbook(ONS_XLSX, data_only=True)
    total_income = parse_income_sheet(wb, "Total annual income", "Total annual income (£)")
    net_income_before_hc = parse_income_sheet(wb, "Net income before housing costs", "Net income before housing costs (£)")
    net_income_after_hc = parse_income_sheet(wb, "Net income after housing costs", "Net income after housing costs (£)")
    print(f"  total income MSOAs: {len(total_income)}")
    print(f"  net income before housing MSOAs: {len(net_income_before_hc)}")
    print(f"  net income after housing MSOAs: {len(net_income_after_hc)}")

    print("\nStep 2: load MSOA centroids")
    geom = json.loads(MSOA_GEOM.read_bytes().decode("utf-8"))
    msoa_pts = {}
    for f in geom["features"]:
        code = f["properties"].get("MSOA21CD")
        g = f["geometry"]
        if g["type"] == "Point":
            msoa_pts[code] = g["coordinates"][:2]
    print(f"  {len(msoa_pts)} MSOA centroids")

    print("\nStep 3: spatial join MSOAs → outcodes")
    poly_gj = json.loads(OUTCODE_POLYS.read_text())
    outcode_features = [(f["properties"]["outcode"], f["geometry"]) for f in poly_gj["features"]]
    msoa_to_outcode = {}
    for msoa in msoa_pts:
        for oc, gm in outcode_features:
            if point_in_feature(msoa_pts[msoa], gm):
                msoa_to_outcode[msoa] = oc
                break
    print(f"  matched {len(msoa_to_outcode)} MSOAs to outcodes")

    print("\nStep 4: aggregate income per outcode (mean across MSOAs)")
    per_outcode = {}
    for msoa, oc in msoa_to_outcode.items():
        if msoa not in total_income:
            continue
        agg = per_outcode.setdefault(oc, {"total": [], "before_hc": [], "after_hc": []})
        agg["total"].append(total_income.get(msoa))
        agg["before_hc"].append(net_income_before_hc.get(msoa))
        agg["after_hc"].append(net_income_after_hc.get(msoa))

    print(f"  {len(per_outcode)} outcodes with income data")

    print("\nStep 5: write CSV")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["outcode", "n_msoas",
                    "total_annual_income_mean_gbp",
                    "net_income_before_housing_mean_gbp",
                    "net_income_after_housing_mean_gbp"])
        for oc in sorted(per_outcode):
            agg = per_outcode[oc]
            valid_total = [v for v in agg["total"] if v]
            valid_bhc = [v for v in agg["before_hc"] if v]
            valid_ahc = [v for v in agg["after_hc"] if v]
            w.writerow([
                oc, len(agg["total"]),
                int(sum(valid_total) / len(valid_total)) if valid_total else "",
                int(sum(valid_bhc) / len(valid_bhc)) if valid_bhc else "",
                int(sum(valid_ahc) / len(valid_ahc)) if valid_ahc else "",
            ])
    print(f"  wrote {OUT.relative_to(ROOT)}")

    # Top 10
    rows = list(csv.DictReader(OUT.open()))
    valid_rows = [r for r in rows if r["total_annual_income_mean_gbp"]]
    by_income = sorted(valid_rows, key=lambda r: int(r["total_annual_income_mean_gbp"]), reverse=True)
    print("\n  Top 10 highest-income outcodes (£/yr total household):")
    for r in by_income[:10]:
        print(f"    {r['outcode']:<6}  £{int(r['total_annual_income_mean_gbp']):,}/yr")
    print("\n  Bottom 10 lowest-income outcodes:")
    for r in by_income[-10:]:
        print(f"    {r['outcode']:<6}  £{int(r['total_annual_income_mean_gbp']):,}/yr")

    print(f"\nDone in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
