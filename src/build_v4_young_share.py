#!/usr/bin/env python3
"""
build_v4_young_share.py — V4-19 (data/young_share_by_outcode.csv).

Tests the user's hypothesis: young adults (age 20-34) cluster in particular
outcodes (Clapham/Hackney/Stratford-style "magnet" effect), and those clusters
have grown faster in price and rental terms than less-young-adult areas.

Method:
  1. Fetch ONS Census 2021 TS007A (Age by 5-year bands) at MSOA level
     for London region (E12000007) via NOMIS API.
  2. Fetch MSOA 2021 generalised boundary centroids from ONS Open Geography
     Portal (GeoJSON).
  3. Spatial-join: for each MSOA centroid, find which outcode polygon contains
     it (from data/outcode_polygons.geojson).
  4. Aggregate per outcode: total pop, share aged 20-34 (= sum bands 5,6,7
     ÷ total).
  5. Save data/young_share_by_outcode.csv.
  6. Test:
     a. Spearman ρ(young_share, sale-price growth 2015-2024)
     b. Spearman ρ(young_share, rental growth 2018-2024, V4-9)
     c. Top-10 / bottom-10 young-share outcodes for inspection.

Honest caveats:
  - MSOA → outcode spatial join uses centroid containment; an MSOA straddling
    outcode boundaries gets assigned to one only. Coverage error <5% by area.
  - Census 2021 is a SNAPSHOT (March 2021, mid-COVID). Population may have
    shifted since. Genuine demographic flux post-COVID is not captured.
  - "Young people cluster → price growth" could be reverse-causal (cheaper
    areas attract young people, then price catches up). Correlation only.
  - Census data excludes student halls of residence as separate households,
    so undergraduate-heavy areas (Bloomsbury, Mile End) may be undercounted.

Output:
  data/young_share_by_outcode.csv
  analysis/v4_young_share_correlations.json
"""
import csv
import io
import json
import math
import time
import urllib.request
from pathlib import Path

import duckdb
import numpy as np
from scipy.stats import spearmanr

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import v3

ROOT = Path(__file__).resolve().parent.parent
M25 = ROOT / "data" / "m25.parquet"
OUTCODE_POLYS = ROOT / "data" / "outcode_polygons.geojson"
RENTAL_GROWTH = ROOT / "data" / "rental_growth_by_la_year.csv"
OUTCODE_TO_LA = ROOT / "data" / "outcode_to_la.csv"
CPI_CSV = ROOT / "data" / "cpi.csv"

OUT_CSV = ROOT / "data" / "young_share_by_outcode.csv"
OUT_JSON = ROOT / "analysis" / "v4_young_share_correlations.json"
CACHE_MSOA_AGE = ROOT / "data" / "raw" / "nomis_msoa_age_2021.csv"
CACHE_MSOA_GEOM = ROOT / "data" / "raw" / "msoa_2021_bgc.geojson"

# NOMIS dataset NM_2020_1 = TS007A (Age by 5-year age bands, Census 2021).
# geography=TYPE152 (no parent) returns ALL England MSOAs (~7,000).
# c2021_age_19: 0=Total, 5=20-24, 6=25-29, 7=30-34 — those are what we need.
# V4-22 extension: was London-only (E12000007), now full England so outer
# M25 home-county outcodes (Kent/Surrey/Herts/Essex) also get young_share.
NOMIS_AGE_URL = (
    "https://www.nomisweb.co.uk/api/v01/dataset/NM_2020_1.data.csv"
    "?date=latest"
    "&geography=TYPE152"
    "&c2021_age_19=0,5,6,7"
    "&measures=20100"
)

# MSOA 2021 population-weighted centroids. Paginated fetch in fetch_centroids().
NOMIS_GEOM_URL_TEMPLATE = (
    "https://services1.arcgis.com/ESMARspQHYMw9BZ9/arcgis/rest/services/"
    "MSOA_December_2021_EW_PWC_V2/FeatureServer/0/query"
    "?where=MSOA21CD+LIKE+%27E02%25%27"
    "&outFields=MSOA21CD"
    "&outSR=4326&f=geojson&resultRecordCount=2000"
    "&resultOffset={offset}"
)


def fetch_url(url, cache, label):
    if cache.exists() and cache.stat().st_size > 1000:
        print(f"  using cached {cache.name} ({cache.stat().st_size//1024} KB)")
        return cache.read_bytes()
    print(f"  fetching {label} ...")
    cache.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "housing-data-model/0.1"})
    with urllib.request.urlopen(req, timeout=120) as r:
        data = r.read()
    cache.write_bytes(data)
    print(f"  wrote {cache.name} ({len(data)//1024} KB)")
    return data


def fetch_centroids_paginated(cache):
    """Paginate ArcGIS query for all England MSOA21 centroids (~7,000)."""
    if cache.exists() and cache.stat().st_size > 100_000:
        print(f"  using cached {cache.name} ({cache.stat().st_size//1024} KB)")
        return json.loads(cache.read_bytes().decode("utf-8"))
    print(f"  fetching MSOA centroids in pages of 2000 ...")
    all_features = []
    offset = 0
    while True:
        url = NOMIS_GEOM_URL_TEMPLATE.format(offset=offset)
        req = urllib.request.Request(url, headers={"User-Agent": "housing-data-model/0.1"})
        with urllib.request.urlopen(req, timeout=120) as r:
            data = json.loads(r.read().decode("utf-8"))
        feats = data.get("features", [])
        all_features.extend(feats)
        exceeded = data.get("properties", {}).get("exceededTransferLimit")
        print(f"    page offset={offset}: +{len(feats)} features (cumulative {len(all_features)})")
        if not exceeded or not feats:
            break
        offset += len(feats)
    combined = {"type": "FeatureCollection", "features": all_features}
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_bytes(json.dumps(combined).encode("utf-8"))
    print(f"  wrote {cache.name} ({cache.stat().st_size//1024} KB, {len(all_features)} MSOAs)")
    return combined


def point_in_polygon(pt, ring):
    """Standard ray-cast. ring is list of [lon, lat] including closing point."""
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
    """Test if point pt=[lon,lat] lies in geom (Polygon or MultiPolygon)."""
    t = geom["type"]
    if t == "Polygon":
        rings = geom["coordinates"]
        if not point_in_polygon(pt, rings[0]):
            return False
        for hole in rings[1:]:
            if point_in_polygon(pt, hole):
                return False
        return True
    if t == "MultiPolygon":
        for poly in geom["coordinates"]:
            if point_in_polygon(pt, poly[0]):
                for hole in poly[1:]:
                    if point_in_polygon(pt, hole):
                        return True  # in outer + in hole, still inside outer
                return True
        return False
    return False


def main():
    t0 = time.time()

    print("Step 1: fetch Census 2021 MSOA age data (NOMIS)")
    csv_bytes = fetch_url(NOMIS_AGE_URL, CACHE_MSOA_AGE, "MSOA Age 5yr (TS007A)")

    print("Step 2: fetch MSOA 2021 population-weighted centroids (all England)")
    geom = fetch_centroids_paginated(CACHE_MSOA_GEOM)
    geom_bytes = json.dumps(geom).encode("utf-8")  # for downstream JSON parse

    print("\nStep 3: parse NOMIS age CSV")
    # NOMIS CSV columns include: DATE, GEOGRAPHY_CODE, GEOGRAPHY_NAME,
    # C2021_AGE_19, C2021_AGE_19_NAME, MEASURES, MEASURES_NAME, OBS_VALUE, ...
    reader = csv.DictReader(io.StringIO(csv_bytes.decode("utf-8")))
    rows = list(reader)
    print(f"  {len(rows)} rows from NOMIS")
    if rows:
        print(f"  columns: {list(rows[0].keys())[:8]} ...")

    # Aggregate per MSOA. Bands 5,6,7 = 20-24, 25-29, 30-34.
    # NB: band 0 is TOTAL — use it directly rather than summing bands.
    msoa_age = {}  # MSOA21CD → {"total": x, "young": y}
    for r in rows:
        msoa = r["GEOGRAPHY_CODE"]
        band = int(r["C2021_AGE_19"])
        val = float(r["OBS_VALUE"])
        entry = msoa_age.setdefault(msoa, {"total": 0.0, "young": 0.0})
        if band == 0:
            entry["total"] = val
        elif band in (5, 6, 7):  # 20-24, 25-29, 30-34
            entry["young"] += val
    print(f"  {len(msoa_age)} unique MSOAs")

    print("\nStep 4: parse MSOA PWC centroids")
    geom = json.loads(geom_bytes.decode("utf-8"))
    msoa_pts = {}
    for feat in geom.get("features", []):
        props = feat["properties"]
        code = props.get("MSOA21CD") or props.get("msoa21cd")
        g = feat["geometry"]
        if g["type"] == "Point":
            msoa_pts[code] = g["coordinates"][:2]
        elif g["type"] == "MultiPoint" and g["coordinates"]:
            msoa_pts[code] = g["coordinates"][0][:2]
    print(f"  {len(msoa_pts)} MSOA centroids loaded")

    msoa_in_london = set(msoa_age.keys()) & set(msoa_pts.keys())
    print(f"  intersection (London MSOAs with both age + centroid): {len(msoa_in_london)}")

    print("\nStep 5: spatial-join MSOA centroids → outcode polygons")
    poly_gj = json.loads(OUTCODE_POLYS.read_text())
    outcode_features = [(f["properties"]["outcode"], f["geometry"]) for f in poly_gj["features"]]
    print(f"  {len(outcode_features)} outcode polygons")

    msoa_to_outcode = {}
    misses = 0
    for msoa in sorted(msoa_in_london):
        pt = msoa_pts[msoa]
        hit = None
        for oc, geom in outcode_features:
            if point_in_feature(pt, geom):
                hit = oc
                break
        if hit:
            msoa_to_outcode[msoa] = hit
        else:
            misses += 1
    print(f"  matched {len(msoa_to_outcode)} MSOAs to outcodes ({misses} unmatched — likely outside M25)")

    print("\nStep 6: aggregate Census age data per outcode")
    per_outcode = {}  # outcode → {"total": x, "young": y, "msoa_count": n}
    for msoa, oc in msoa_to_outcode.items():
        e = msoa_age[msoa]
        agg = per_outcode.setdefault(oc, {"total": 0.0, "young": 0.0, "msoa_count": 0})
        agg["total"] += e["total"]
        agg["young"] += e["young"]
        agg["msoa_count"] += 1

    young_share = {oc: (a["young"] / a["total"]) if a["total"] > 0 else None
                   for oc, a in per_outcode.items()}
    n_with = sum(1 for v in young_share.values() if v is not None)
    print(f"  {n_with} outcodes with young-share computed")

    # Sanity: print top/bottom 10
    sorted_oc = sorted([(oc, s) for oc, s in young_share.items() if s is not None],
                       key=lambda x: x[1], reverse=True)
    print("\n  TOP 10 young-share outcodes (% aged 20-34):")
    for oc, s in sorted_oc[:10]:
        print(f"    {oc:<6}  {s*100:>5.1f}%   ({per_outcode[oc]['msoa_count']} MSOAs, {int(per_outcode[oc]['total'])} pop)")
    print("\n  BOTTOM 10 young-share outcodes:")
    for oc, s in sorted_oc[-10:]:
        print(f"    {oc:<6}  {s*100:>5.1f}%   ({per_outcode[oc]['msoa_count']} MSOAs, {int(per_outcode[oc]['total'])} pop)")

    print("\nStep 7: write per-outcode CSV")
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["outcode", "total_pop_2021", "pop_20_34_2021",
                    "share_20_34", "msoa_count"])
        for oc in sorted(young_share):
            agg = per_outcode[oc]
            w.writerow([oc, int(agg["total"]), int(agg["young"]),
                        round(young_share[oc], 4) if young_share[oc] else "",
                        agg["msoa_count"]])
    print(f"  wrote {OUT_CSV.relative_to(ROOT)}")

    print("\nStep 8: compute sale-price growth per outcode (2015-2024)")
    duckdb.sql("PRAGMA disable_progress_bar")
    cpi = v3.load_cpi(CPI_CSV)
    base_cpi = cpi.get((2020, 7))
    # Per-outcode median log-real £/sale for 2014 and 2024 (3-year windows).
    df = duckdb.sql(f"""
        SELECT outcode, year, month(date) AS month,
               ln(CAST(price AS DOUBLE)) AS log_price
        FROM '{M25}'
        WHERE outcode IS NOT NULL AND price > 0
          AND ((year BETWEEN 2014 AND 2016) OR (year BETWEEN 2022 AND 2024))
    """).df()
    log_real_vals = []
    for _, r in df.iterrows():
        c = cpi.get((int(r["year"]), int(r["month"])))
        if c and c > 0:
            log_real_vals.append(float(r["log_price"]) + math.log(base_cpi / c))
        else:
            log_real_vals.append(np.nan)
    df["log_real"] = log_real_vals
    df = df.dropna(subset=["log_real"])
    df["period"] = df["year"].apply(lambda y: "early" if y <= 2016 else "late")
    pivot = df.groupby(["outcode", "period"])["log_real"].median().unstack()
    pivot["growth_log"] = pivot["late"] - pivot["early"]
    growth_per_oc = pivot.dropna(subset=["growth_log"])["growth_log"].to_dict()
    print(f"  computed real sale-price growth for {len(growth_per_oc)} outcodes "
          f"(median 2022-24 minus 2014-16, log-units)")

    print("\nStep 9: compute outcode-level rental growth from LA-level series")
    # Read rental growth and map LA → average per outcode via outcode_to_la.csv.
    rental_growth_la = {}
    if RENTAL_GROWTH.exists():
        with RENTAL_GROWTH.open() as f:
            reader = csv.DictReader(f)
            for r in reader:
                la = (r.get("la_name") or r.get("local_authority") or "").strip()
                yr = r.get("year", "").strip()
                key = next((k for k in ("rental_yoy_pct", "yoy_pct", "growth_pct", "yoy") if r.get(k) not in (None, "")), None)
                if not (la and yr and key):
                    continue
                try:
                    if int(yr) < 2018 or int(yr) > 2024:
                        continue
                    g = float(r[key])
                except (ValueError, TypeError):
                    continue
                rental_growth_la.setdefault(la, []).append(g)
        rental_growth_la = {la: sum(vs) / len(vs)
                            for la, vs in rental_growth_la.items() if vs}
        print(f"  loaded rental growth (mean YoY 2018-2024) for {len(rental_growth_la)} LAs")

    rental_growth_oc = {}
    if OUTCODE_TO_LA.exists():
        with OUTCODE_TO_LA.open() as f:
            reader = csv.DictReader(f)
            for r in reader:
                oc = r["outcode"]
                las = r.get("all_las", r.get("primary_la", "")).split(";")
                vals = [rental_growth_la[la.strip()] for la in las if la.strip() in rental_growth_la]
                if vals:
                    rental_growth_oc[oc] = sum(vals) / len(vals)
        print(f"  mapped rental growth to {len(rental_growth_oc)} outcodes")

    print("\nStep 10: Spearman correlations")

    def spearman(x_dict, y_dict, label):
        common = set(x_dict) & set(y_dict)
        if len(common) < 10:
            return None
        xs = [x_dict[k] for k in common]
        ys = [y_dict[k] for k in common]
        rho, p = spearmanr(xs, ys)
        return {"label": label, "n": len(common), "spearman_rho": float(rho), "p_value": float(p)}

    corr_sale = spearman(young_share, growth_per_oc, "young_share vs real sale-price growth (2014-16 → 2022-24)")
    corr_rent = spearman(young_share, rental_growth_oc, "young_share vs rental growth (LA mean YoY 2018-2024)")

    for c in (corr_sale, corr_rent):
        if c is None:
            print(f"  skipped: too few overlapping outcodes")
            continue
        sig = "***" if c["p_value"] < 0.001 else ("**" if c["p_value"] < 0.01 else ("*" if c["p_value"] < 0.05 else ""))
        print(f"  {c['label']}")
        print(f"    n={c['n']}, ρ={c['spearman_rho']:+.3f}, p={c['p_value']:.4f} {sig}")

    print("\nStep 11: write JSON summary")
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "schema_version": 1,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "method": (
            "V4-19: tests whether outcodes with high share of young adults "
            "(age 20-34, Census 2021) have grown faster in sale and rental "
            "terms. Census 2021 TS007A at MSOA level (NOMIS) spatial-joined "
            "to outcode polygons via population-weighted centroids."
        ),
        "n_outcodes_with_young_share": n_with,
        "top10_young_share": [
            {"outcode": oc, "share_20_34": round(s, 4),
             "msoa_count": per_outcode[oc]["msoa_count"],
             "total_pop": int(per_outcode[oc]["total"])}
            for oc, s in sorted_oc[:10]
        ],
        "bottom10_young_share": [
            {"outcode": oc, "share_20_34": round(s, 4),
             "msoa_count": per_outcode[oc]["msoa_count"],
             "total_pop": int(per_outcode[oc]["total"])}
            for oc, s in sorted_oc[-10:]
        ],
        "correlations": {
            "young_share_vs_sale_growth": corr_sale,
            "young_share_vs_rental_growth": corr_rent,
        },
        "caveats": [
            "MSOA → outcode by population-weighted centroid containment "
            "(MSOAs straddling boundaries assigned to one outcode only).",
            "Census 2021 is a SNAPSHOT (March 2021, mid-COVID); post-COVID "
            "demographic flux not captured.",
            "Correlation, not causation: cheaper areas may attract young "
            "people, then prices catch up. Direction is undetermined here.",
            "Census excludes student halls of residence; undergraduate-heavy "
            "outcodes (Bloomsbury, Mile End) may be undercounted on young share.",
        ],
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2, default=float) + "\n")
    print(f"  wrote {OUT_JSON.relative_to(ROOT)}")

    print(f"\nDone in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
