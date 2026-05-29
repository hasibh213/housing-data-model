#!/usr/bin/env python3
"""
build_outcode_to_la.py — V4-8 (data/outcode_to_la.csv).

Maps each M25 outcode to its primary Local Authority (LA), using
postcodes.io's /outcodes endpoint. Each outcode can span multiple LAs
(e.g. SW1A spans Wandsworth + Westminster); we record all of them but
flag the PRIMARY as the first one listed (postcodes.io orders by
postcode-share within the outcode).

This unlocks V4-6 planning-permission data for per-outcode use: for
each outcode, look up its primary LA, then look up that LA's annual
planning-permission count.

Output: data/outcode_to_la.csv
  outcode, primary_la, all_las (semicolon-separated)

Implementation notes:
- postcodes.io is free, no API key, rate-limited to ~10 req/sec
- 334 outcodes → ~35s with throttling
- Result is committed as a frozen snapshot — re-run if outcode list changes
"""
import csv
import json
import sys
import time
import urllib.request
import urllib.error
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CENTROIDS = ROOT / "data" / "outcode_centroids.json"
OUT = ROOT / "data" / "outcode_to_la.csv"

POSTCODES_IO = "https://api.postcodes.io/outcodes/{outcode}"
RATE_LIMIT_DELAY_S = 0.1  # ~10 req/sec ceiling


def fetch_la_for_outcode(outcode):
    """Returns (primary_la, all_las) or (None, []) on error."""
    url = POSTCODES_IO.format(outcode=outcode)
    try:
        with urllib.request.urlopen(url, timeout=15) as resp:
            doc = json.loads(resp.read())
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None, []
        raise
    except Exception as e:
        print(f"  {outcode}: fetch failed: {type(e).__name__}", file=sys.stderr)
        return None, []
    if doc.get("status") != 200:
        return None, []
    result = doc.get("result") or {}
    las = result.get("admin_district") or []
    if not las:
        return None, []
    return las[0], las


def main():
    t0 = time.time()
    centroids = json.loads(CENTROIDS.read_text())["outcodes"]
    print(f"Fetching LA for {len(centroids)} outcodes from postcodes.io ...")
    rows = []
    failed = []
    for i, oc in enumerate(sorted(centroids.keys()), 1):
        primary, all_las = fetch_la_for_outcode(oc)
        if primary is None:
            failed.append(oc)
        rows.append({"outcode": oc,
                     "primary_la": primary or "",
                     "all_las": ";".join(all_las)})
        if i % 25 == 0:
            print(f"  {i}/{len(centroids)} processed "
                  f"({len(failed)} failed)")
        time.sleep(RATE_LIMIT_DELAY_S)
    print(f"Total: {len(rows)} outcodes, {len(failed)} failed")
    if failed:
        print(f"Failed outcodes: {failed[:10]}{'...' if len(failed) > 10 else ''}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["outcode", "primary_la", "all_las"])
        w.writeheader()
        w.writerows(rows)
    size_kb = OUT.stat().st_size / 1024
    print(f"\nWrote {OUT.relative_to(ROOT)}  "
          f"({len(rows)} rows, {size_kb:.1f} KB, {time.time()-t0:.1f}s)")

    # Per-LA outcode count summary
    from collections import Counter
    la_counts = Counter(r["primary_la"] for r in rows if r["primary_la"])
    print(f"\nTop 10 LAs by outcode count:")
    for la, n in la_counts.most_common(10):
        print(f"  {la}: {n} outcodes")


if __name__ == "__main__":
    main()
