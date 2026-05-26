#!/usr/bin/env python3
"""
build_outcode_centroids.py — V2-2 prerequisite.

V2-2's spatial cross-validation needs a (lat, lng) for every transaction so
verde.BlockKFold can split into geographic blocks. PPD does not carry
coordinates; the design doc calls for "postcode-centroid resolution" but a
postcode→lat/lng table is a 25 MB extra dependency we don't want to ship.

Outcode-centroid resolution is the pragmatic V2-2 spatial unit: ~344 outcodes
across the M25, ~13,000 PPD transactions per outcode on average. That is finer
than the V2-3 placebo design needs and gives verde plenty of blocks.

This script fetches all M25 outcode centroids from postcodes.io and caches
them to data/outcode_centroids.json (committed, gitignore-exempt). The file
is curated geographic data — small, slow to re-derive, and the V2-2 build
should be deterministic against a frozen snapshot, not a live API.

    data/m25.parquet
            |
            |  SELECT DISTINCT outcode
            v
    postcodes.io /outcodes/{outcode} (free, no auth, ~10 req/s)
            |
            v
    data/outcode_centroids.json
"""
import json
import sys
import time
from pathlib import Path

import duckdb
import requests

ROOT = Path(__file__).resolve().parent.parent
M25_PARQUET = ROOT / "data" / "m25.parquet"
OUT = ROOT / "data" / "outcode_centroids.json"

POSTCODES_IO = "https://api.postcodes.io/outcodes/{outcode}"
# Rate budget: postcodes.io tolerates ~10 req/s. Sleep 0.06s between calls
# for a polite ~16 req/s ceiling; the full M25 (~344 outcodes) finishes in
# under 25 seconds.
SLEEP_BETWEEN_CALLS = 0.06
TIMEOUT_SECONDS = 10


def fetch_one(outcode):
    """GET one outcode from postcodes.io. Return None on 404 / network error."""
    url = POSTCODES_IO.format(outcode=outcode)
    try:
        r = requests.get(url, timeout=TIMEOUT_SECONDS)
    except requests.RequestException as e:
        print(f"  WARN {outcode}: network error ({type(e).__name__})")
        return None
    if r.status_code == 404:
        return None
    if r.status_code != 200:
        print(f"  WARN {outcode}: HTTP {r.status_code}")
        return None
    body = r.json()
    if not body.get("result"):
        return None
    res = body["result"]
    # Some outcodes (e.g. brand-new ones) come back with null lat/lng.
    if res.get("latitude") is None or res.get("longitude") is None:
        return None
    return {
        "lat": res["latitude"],
        "lng": res["longitude"],
        "eastings": res.get("eastings"),
        "northings": res.get("northings"),
    }


def main():
    duckdb.sql("PRAGMA disable_progress_bar")

    # Distinct outcodes from the M25 PPD parquet — this is the spatial frame.
    print(f"Loading M25 outcodes from {M25_PARQUET.name} ...")
    outcodes = sorted(r[0] for r in duckdb.sql(
        f"SELECT DISTINCT outcode FROM '{M25_PARQUET}' "
        f"WHERE outcode IS NOT NULL AND outcode <> '' ORDER BY outcode"
    ).fetchall())
    print(f"  {len(outcodes)} distinct outcodes")

    # Reuse the cached file if it already covers every outcode — keeps the
    # build idempotent and avoids API hammering on re-runs.
    cached = {}
    if OUT.exists():
        cached = json.loads(OUT.read_text()).get("outcodes", {})
        already = sum(1 for o in outcodes if o in cached)
        print(f"  cached: {already}/{len(outcodes)} already fetched")

    centroids = dict(cached)
    missing_before = [o for o in outcodes if o not in centroids]
    print(f"  fetching {len(missing_before)} from postcodes.io ...")
    n_ok = 0
    n_fail = 0
    for i, oc in enumerate(missing_before, 1):
        rec = fetch_one(oc)
        if rec is None:
            n_fail += 1
        else:
            centroids[oc] = rec
            n_ok += 1
        if i % 50 == 0 or i == len(missing_before):
            print(f"    {i}/{len(missing_before)}  ok={n_ok}  fail={n_fail}")
        time.sleep(SLEEP_BETWEEN_CALLS)

    # Sanity: London-ish bounding box. A station at (52.5, -2.0) would
    # silently corrupt the spatial CV — surface the outlier here. The box is
    # wider than validate.py's LON_BOX so M25-edge outcodes (DA13, EN11,
    # RM18, TW20) are not flagged as outliers — they are legitimate.
    lat_min, lat_max, lng_min, lng_max = 51.15, 51.85, -0.65, 0.45
    outliers = [
        (oc, c["lat"], c["lng"])
        for oc, c in centroids.items()
        if not (lat_min <= c["lat"] <= lat_max and lng_min <= c["lng"] <= lng_max)
    ]
    if outliers:
        print(f"\n  WARN: {len(outliers)} outcode(s) outside the London box "
              f"{(lat_min, lat_max, lng_min, lng_max)}:")
        for oc, lat, lng in outliers[:8]:
            print(f"    {oc:<5} ({lat}, {lng})")

    payload = {
        "schema_version": 1,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source": "postcodes.io",
        "outcode_count": len(centroids),
        "outcodes": dict(sorted(centroids.items())),
    }
    OUT.write_text(json.dumps(payload, indent=2) + "\n")
    size_kb = OUT.stat().st_size / 1024

    try:
        rel = OUT.relative_to(ROOT)
    except ValueError:
        rel = OUT
    print(f"\nWrote {rel} — {len(centroids)} outcodes, {size_kb:.0f} KB")
    if n_fail > 0:
        print(f"  unresolved: {n_fail} outcodes (no postcodes.io record)")
    return 0 if len(centroids) >= len(outcodes) * 0.95 else 1


if __name__ == "__main__":
    sys.exit(main() or 0)
