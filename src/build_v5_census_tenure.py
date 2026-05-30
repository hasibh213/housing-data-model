#!/usr/bin/env python3
"""
build_v5_census_tenure.py — V5-3b (data/census_tenure_by_outcode.csv).

Census 2021 TS054 — tenure of household.
For each outcode (via MSOA spatial join, same as V4-19):
  - share owner-occupier (codes 1, 2 combined)
  - share private rented (codes 6, 7 combined)
  - share social rented (codes 4, 5 combined)
  - share shared ownership (code 3)

Tenure mix is the strongest predictor of how a market behaves to policy
shocks (Renters' Rights affects private rented; SDLT affects owner-occupier
turnover). Currently the model proxies it via V4-2 investor_share (PPD
category B) but that's transaction-level; tenure mix is household-stock.

Output: data/census_tenure_by_outcode.csv
"""
import csv
import io
import json
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "data" / "raw" / "nomis_msoa_tenure_2021.csv"
MSOA_GEOM = ROOT / "data" / "raw" / "msoa_2021_bgc.geojson"  # cached from V4-19
OUTCODE_POLYS = ROOT / "data" / "outcode_polygons.geojson"
OUT = ROOT / "data" / "census_tenure_by_outcode.csv"

# Fetch one region at a time to avoid NOMIS' 25k-row truncation.
# 2013265926 = East, 2013265927 = London, 2013265928 = South East — covers M25.
NOMIS_REGIONS = ["2013265926", "2013265927", "2013265928"]
def nomis_url(region):
    return (
        "https://www.nomisweb.co.uk/api/v01/dataset/NM_2072_1.data.csv"
        f"?date=latest&geography={region}TYPE152"
        "&c2021_tenure_9=0,1,2,3,4,5,6,7&measures=20100"
    )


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


def main():
    t0 = time.time()

    print("Step 1: fetch NOMIS TS054 (MSOA-level, 3 regions covering M25)")
    if CACHE.exists() and CACHE.stat().st_size > 500_000:
        print(f"  cached {CACHE.name}")
        all_lines = CACHE.read_text().splitlines()
    else:
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        all_lines = []
        for region in NOMIS_REGIONS:
            url = nomis_url(region)
            req = urllib.request.Request(url, headers={"User-Agent": "housing-data-model/0.1"})
            with urllib.request.urlopen(req, timeout=120) as r:
                text = r.read().decode("utf-8")
            lines = text.splitlines()
            if all_lines:
                lines = lines[1:]  # strip header on subsequent fetches
            all_lines.extend(lines)
            print(f"  region {region}: +{len(lines)} lines")
        CACHE.write_text("\n".join(all_lines))
        print(f"  total: {len(all_lines)} lines")

    print("\nStep 2: parse")
    reader = csv.DictReader(io.StringIO("\n".join(all_lines)))
    msoa_tenure = {}  # MSOA21CD → {"total", "own_outright", "own_mortgage", ...}
    code_map = {"0": "total", "1": "own_outright", "2": "own_mortgage",
                "3": "shared_ownership", "4": "social_council", "5": "social_other",
                "6": "private_rent_landlord", "7": "private_rent_other"}
    for r in reader:
        msoa = r["GEOGRAPHY_CODE"]
        code = r["C2021_TENURE_9"]
        if code not in code_map:
            continue
        v = float(r["OBS_VALUE"])
        msoa_tenure.setdefault(msoa, {})[code_map[code]] = v
    print(f"  {len(msoa_tenure)} MSOAs with tenure data")

    print("\nStep 3: load MSOA centroids + outcode polygons")
    geom = json.loads(MSOA_GEOM.read_bytes().decode("utf-8"))
    msoa_pts = {}
    for f in geom["features"]:
        code = f["properties"].get("MSOA21CD")
        g = f["geometry"]
        if g["type"] == "Point":
            msoa_pts[code] = g["coordinates"][:2]
    print(f"  {len(msoa_pts)} MSOA centroids loaded")

    poly_gj = json.loads(OUTCODE_POLYS.read_text())
    outcode_features = [(f["properties"]["outcode"], f["geometry"]) for f in poly_gj["features"]]

    print("\nStep 4: spatial-join MSOAs → outcomes")
    msoa_to_outcode = {}
    for msoa in msoa_pts:
        for oc, gm in outcode_features:
            if point_in_feature(msoa_pts[msoa], gm):
                msoa_to_outcode[msoa] = oc
                break
    print(f"  matched {len(msoa_to_outcode)} MSOAs to outcomes")

    print("\nStep 5: aggregate per outcode")
    per_outcode = {}
    for msoa, oc in msoa_to_outcode.items():
        t = msoa_tenure.get(msoa, {})
        if not t:
            continue
        agg = per_outcode.setdefault(oc, {k: 0.0 for k in code_map.values()})
        for k, v in t.items():
            agg[k] += v
    print(f"  {len(per_outcode)} outcomes with tenure aggregated")

    print("\nStep 6: derive shares + write CSV")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "outcode", "total_households",
            "share_owner_occupier", "share_private_rent",
            "share_social_rent", "share_shared_ownership",
        ])
        for oc in sorted(per_outcode):
            t = per_outcode[oc]
            total = t["total"]
            if total == 0:
                continue
            owner = (t["own_outright"] + t["own_mortgage"]) / total
            private = (t["private_rent_landlord"] + t["private_rent_other"]) / total
            social = (t["social_council"] + t["social_other"]) / total
            shared = t["shared_ownership"] / total
            w.writerow([oc, int(total),
                        round(owner, 4), round(private, 4),
                        round(social, 4), round(shared, 4)])
    print(f"  wrote {OUT.relative_to(ROOT)}")

    # Top by private rent share (renter-dominated areas)
    rows = list(csv.DictReader(OUT.open()))
    by_pr = sorted(rows, key=lambda r: float(r["share_private_rent"]), reverse=True)
    print("\n  TOP 10 outcomes by private-rented share:")
    for r in by_pr[:10]:
        print(f"    {r['outcode']:<6}  private={float(r['share_private_rent'])*100:>4.1f}%  "
              f"owner={float(r['share_owner_occupier'])*100:>4.1f}%  social={float(r['share_social_rent'])*100:>4.1f}%")
    print("\n  BOTTOM 10 (owner-dominated):")
    for r in by_pr[-10:]:
        print(f"    {r['outcode']:<6}  private={float(r['share_private_rent'])*100:>4.1f}%  "
              f"owner={float(r['share_owner_occupier'])*100:>4.1f}%  social={float(r['share_social_rent'])*100:>4.1f}%")

    print(f"\nDone in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
