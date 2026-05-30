#!/usr/bin/env python3
"""
build_v5_airbnb.py — V5-5 (data/airbnb_by_outcode.csv).

InsideAirbnb London snapshot 2024-12-11. Computes per-outcode:
  - total listings
  - entire-home count + share (the BTL-replaceable + Renters-Rights-risk slice)
  - private-room count
  - shared-room count
  - active-host count (listings with reviews in last 12 months)
  - median price (per night, USD-equivalent)

High entire-home share = potential investment thesis (these are pure
holiday-lets that could revert to long-term rentals, or already do).

Output: data/airbnb_by_outcode.csv
"""
import csv
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
AIRBNB_CSV = ROOT / "data" / "raw" / "airbnb_london_listings.csv"
OUTCODE_POLYS = ROOT / "data" / "outcode_polygons.geojson"
OUT = ROOT / "data" / "airbnb_by_outcode.csv"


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
    t = geom["type"]
    if t == "Polygon":
        return point_in_polygon(pt, geom["coordinates"][0])
    if t == "MultiPolygon":
        return any(point_in_polygon(pt, p[0]) for p in geom["coordinates"])
    return False


def main():
    t0 = time.time()

    print("Step 1: load outcode polygons")
    poly_gj = json.loads(OUTCODE_POLYS.read_text())
    outcode_features = [(f["properties"]["outcode"], f["geometry"])
                        for f in poly_gj["features"]]
    print(f"  {len(outcode_features)} outcomes")

    # Build a coarse bbox per outcode for prefilter
    def bbox_of(geom):
        coords = []
        if geom["type"] == "Polygon":
            coords = geom["coordinates"][0]
        elif geom["type"] == "MultiPolygon":
            for poly in geom["coordinates"]:
                coords.extend(poly[0])
        if not coords:
            return None
        xs = [c[0] for c in coords]
        ys = [c[1] for c in coords]
        return (min(xs), min(ys), max(xs), max(ys))
    bboxes = [(oc, bbox_of(geom), geom) for oc, geom in outcode_features]
    bboxes = [(oc, bb, g) for oc, bb, g in bboxes if bb]

    print("\nStep 2: stream Airbnb listings + spatial-join")
    per_outcode = {}
    parsed = 0
    matched = 0
    with AIRBNB_CSV.open(encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            parsed += 1
            try:
                lat = float(row["latitude"])
                lng = float(row["longitude"])
            except (ValueError, TypeError, KeyError):
                continue
            pt = (lng, lat)
            hit = None
            for oc, bb, geom in bboxes:
                if not (bb[0] <= lng <= bb[2] and bb[1] <= lat <= bb[3]):
                    continue
                if point_in_feature(pt, geom):
                    hit = oc
                    break
            if not hit:
                continue
            matched += 1
            agg = per_outcode.setdefault(hit, {
                "total": 0, "entire_home": 0, "private_room": 0,
                "shared_room": 0, "hotel_room": 0, "active": 0,
                "prices": [], "n_with_price": 0,
            })
            agg["total"] += 1
            rt = (row.get("room_type") or "").strip()
            if rt == "Entire home/apt":
                agg["entire_home"] += 1
            elif rt == "Private room":
                agg["private_room"] += 1
            elif rt == "Shared room":
                agg["shared_room"] += 1
            elif rt == "Hotel room":
                agg["hotel_room"] += 1
            # 'last_review' field as a proxy for active in last 12 months
            try:
                lr = row.get("last_review", "") or ""
                if lr and lr.startswith("2024"):
                    agg["active"] += 1
            except (ValueError, TypeError):
                pass
            # Price (format: "$123.00")
            pr = (row.get("price") or "").strip()
            if pr.startswith("$"):
                try:
                    p = float(pr.replace("$", "").replace(",", ""))
                    if 5 <= p <= 5000:
                        agg["prices"].append(p)
                        agg["n_with_price"] += 1
                except (ValueError, TypeError):
                    pass
            if parsed % 50000 == 0:
                print(f"    parsed {parsed:,} ({matched:,} matched, {len(per_outcode)} outcomes)")
    print(f"  parsed {parsed:,} listings, matched {matched:,} to {len(per_outcode)} outcomes")

    print("\nStep 3: derive features + write CSV")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "outcode", "n_listings", "n_active_2024",
            "n_entire_home", "share_entire_home",
            "n_private_room", "n_shared_room",
            "median_price_usd_per_night",
            "snapshot_date",
        ])
        for oc in sorted(per_outcode):
            agg = per_outcode[oc]
            total = agg["total"]
            entire = agg["entire_home"]
            share_eh = entire / total if total > 0 else 0
            prices = sorted(agg["prices"])
            med_p = prices[len(prices) // 2] if prices else ""
            w.writerow([
                oc, total, agg["active"], entire,
                round(share_eh, 4),
                agg["private_room"], agg["shared_room"],
                round(med_p, 2) if med_p else "",
                "2024-12-11",
            ])
    print(f"  wrote {OUT.relative_to(ROOT)}")

    # Stats
    by_count = sorted(per_outcode.items(), key=lambda x: x[1]["total"], reverse=True)
    print("\n  Top 10 outcomes by Airbnb listing count:")
    for oc, a in by_count[:10]:
        eh = a["entire_home"]
        total = a["total"]
        print(f"    {oc:<6}  {total:>5} listings  ({eh:>5} entire, {100*eh/total:>4.1f}%)")
    by_density = sorted([(oc, a["entire_home"]) for oc, a in per_outcode.items()
                         if a["total"] >= 50],
                        key=lambda x: x[1], reverse=True)
    print(f"\n  Top 10 by entire-home density (≥50 listings):")
    for oc, eh in by_density[:10]:
        print(f"    {oc:<6}  {eh:>5} entire-home listings")
    print(f"\nDone in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
