#!/usr/bin/env python3
"""
build_v5_pm25.py — V5-7a (data/pm25_by_outcode.csv).

DEFRA PCM model 2023 annual mean PM2.5 at 1km grid resolution.
For each outcome centroid, find the nearest grid cell and assign that
PM2.5 value (µg/m³). WHO guideline is 5 µg/m³; UK legal limit is 20.

Output: data/pm25_by_outcode.csv
"""
import csv
import json
import time
from pathlib import Path

import pyproj

ROOT = Path(__file__).resolve().parent.parent
PM25_CSV = ROOT / "data" / "raw" / "defra_pm25_2023.csv"
CENTROIDS = ROOT / "data" / "outcode_centroids.json"
OUT = ROOT / "data" / "pm25_by_outcode.csv"


def main():
    t0 = time.time()

    print("Step 1: load PM2.5 grid (1km BNG resolution)")
    pm25 = {}  # (x, y) -> value
    with PM25_CSV.open() as f:
        # Skip header rows (first 5)
        for _ in range(5):
            next(f)
        reader = csv.DictReader(f)
        for r in reader:
            try:
                x = int(r["x"])
                y = int(r["y"])
                v = float(r["pm252023g"])
                pm25[(x, y)] = v
            except (ValueError, TypeError, KeyError):
                pass
    print(f"  {len(pm25):,} 1km grid cells loaded")

    print("\nStep 2: load outcode centroids + project to BNG")
    centroids = json.loads(CENTROIDS.read_text())["outcodes"]
    print(f"  {len(centroids)} outcomes")

    transformer = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:27700", always_xy=True)
    oc_bng = {}
    for oc, c in centroids.items():
        x, y = transformer.transform(c["lng"], c["lat"])
        # Round to nearest 1km grid (which centers at e.g. 460500, 1219500 —
        # so add 500 then round to 1000 and subtract 500 to get cell center)
        gx = int(round((x - 500) / 1000) * 1000 + 500)
        gy = int(round((y - 500) / 1000) * 1000 + 500)
        oc_bng[oc] = (gx, gy)

    print("\nStep 3: assign PM2.5 to each outcode (nearest grid cell)")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    matched = 0
    with OUT.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["outcode", "pm25_2023_ugm3", "grid_x_bng", "grid_y_bng", "fallback_search_km"])
        for oc, (gx, gy) in oc_bng.items():
            # Try the exact cell first, then expand search outward
            for radius in range(0, 11):
                hit = None
                if radius == 0 and (gx, gy) in pm25:
                    hit = pm25[(gx, gy)]
                else:
                    for dx in range(-radius, radius + 1):
                        for dy in range(-radius, radius + 1):
                            if abs(dx) != radius and abs(dy) != radius:
                                continue  # only the ring at exactly radius
                            ck = (gx + dx * 1000, gy + dy * 1000)
                            if ck in pm25:
                                hit = pm25[ck]
                                break
                        if hit is not None:
                            break
                if hit is not None:
                    w.writerow([oc, round(hit, 2), gx, gy, radius])
                    matched += 1
                    break
            else:
                w.writerow([oc, "", gx, gy, "n/a"])
    print(f"  matched {matched} of {len(centroids)} outcomes to PM2.5 grid")
    print(f"  wrote {OUT.relative_to(ROOT)}")

    # Stats
    rows = list(csv.DictReader(OUT.open()))
    vals = [(r["outcode"], float(r["pm25_2023_ugm3"])) for r in rows if r["pm25_2023_ugm3"]]
    vals.sort(key=lambda x: x[1], reverse=True)
    print("\n  HIGHEST PM2.5 (worst air):")
    for oc, v in vals[:10]:
        print(f"    {oc:<6}  {v:.2f} µg/m³")
    print("\n  LOWEST PM2.5 (cleanest air):")
    for oc, v in vals[-10:]:
        print(f"    {oc:<6}  {v:.2f} µg/m³")
    print(f"\n  WHO guideline 5 µg/m³; UK legal limit 20 µg/m³")
    print(f"  Mean across all outcomes: {sum(v for _, v in vals)/len(vals):.2f} µg/m³")
    print(f"\nDone in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
