#!/usr/bin/env python3
"""
build_ofsted_by_outcode.py — V4-4 (data/ofsted_by_outcode.csv).

Aggregates state-school Ofsted ratings to per-outcode summary statistics.

Source: gov.uk Ofsted Management Information snapshot (state-funded schools,
latest inspection per school). Downloaded once and cached at
data/raw/ofsted_state_schools_latest.csv.

About the metric (BE HONEST about what this measures):

  Ofsted grades schools on a 1-4 scale:
    1 = Outstanding
    2 = Good
    3 = Requires improvement
    4 = Inadequate

  For per-outcode aggregation we invert: quality_score = 5 - grade, so
    4 = Outstanding (high score = good area)
    3 = Good
    2 = Requires improvement
    1 = Inadequate

  Per outcode:
    - mean_quality_score = mean across schools (higher = better area)
    - n_schools_outstanding = count of grade-1 schools
    - n_schools_total = count of schools with any rating

  Outcodes with <3 schools rated are excluded (small-n noise).

LIMITATIONS:
  - LATEST inspection only — no historical year-by-year. A true V4-4
    panel would fetch monthly gov.uk snapshots back to 2010 to track
    changes. That's V4-4.1.
  - State-funded schools only — private schools (significant in some
    outcodes like SW7, NW3, NW8) are excluded
  - "Overall effectiveness" was retired in 2024; the column still exists
    but only ~13k of 22k schools have a grade. We supplement with
    "Effectiveness of leadership and management" which has higher coverage
  - Ofsted ratings are not quantitative property-value indicators —
    they're qualitative inspector judgments. A "Good" school can swing
    +/-£100k of premium depending on the area; the same grade means
    different things in different contexts

Use case for V4-onwards:
  - Feature for V2-2 hedonic model. Outcodes with high mean_quality_score
    have a school-driven price premium that V2-2 currently attributes to
    other features (probably location / area FE). Adding this should
    re-attribute and shrink the transport residual in outcodes where
    schools were the real driver.
  - Cross-tabbed with transport residuals, lets us separate
    "transport-driven uplift" from "schools-driven uplift" in places
    like Wimbledon (SW19) which has both.
"""
import csv
import sys
import urllib.request
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "ofsted_state_schools_latest.csv"
OUT = ROOT / "data" / "ofsted_by_outcode.csv"
CENTROIDS = ROOT / "data" / "outcode_centroids.json"

OFSTED_URL = (
    "https://assets.publishing.service.gov.uk/media/"
    "6a06d8adee62840dba48a304/"
    "Management_information_-_state-funded_schools_-_"
    "latest_inspections_as_at_30_Apr_2026.csv"
)

MIN_SCHOOLS_PER_OUTCODE = 3


def ensure_raw():
    """Download Ofsted snapshot if not cached."""
    if RAW.exists():
        return
    RAW.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading Ofsted snapshot to {RAW} ...")
    urllib.request.urlretrieve(OFSTED_URL, RAW)
    print(f"  {RAW.stat().st_size / 1024:.0f} KB downloaded")


def parse_grade(value):
    """Convert Ofsted grade string ('1'..'4') to quality score (4..1)
    where higher = better. Returns None for NULL / 'Not judged'."""
    if not value:
        return None
    v = value.strip()
    if v in ("1", "2", "3", "4"):
        return 5 - int(v)
    return None


def main():
    import json
    t0 = time.time()
    ensure_raw()

    # Load our outcode list so we can filter to M25-only
    m25_outcodes = set(
        json.loads(CENTROIDS.read_text())["outcodes"].keys())
    print(f"M25 outcode count: {len(m25_outcodes)}")

    schools_by_outcode = defaultdict(list)
    with RAW.open(encoding="cp1252") as f:
        rdr = csv.DictReader(f)
        for row in rdr:
            postcode = (row.get("Postcode") or "").strip().upper()
            if not postcode:
                continue
            outcode = postcode.split(" ")[0] if " " in postcode else postcode
            if outcode not in m25_outcodes:
                continue
            # Prefer the new OEIF columns; fall back to ungraded if needed
            grade = parse_grade(row.get("Latest OEIF overall effectiveness"))
            if grade is None:
                grade = parse_grade(
                    row.get("Latest OEIF effectiveness of leadership and management"))
            if grade is None:
                continue
            schools_by_outcode[outcode].append({
                "urn": row.get("URN"),
                "name": row.get("School name"),
                "quality_score": grade,
                "postcode": postcode,
                "phase": row.get("Ofsted phase"),
            })
    print(f"M25 schools with ratings: "
          f"{sum(len(v) for v in schools_by_outcode.values()):,}")
    print(f"Outcodes with at least 1 rated school: {len(schools_by_outcode)}")

    # Aggregate per-outcode
    rows = []
    for oc, schools in sorted(schools_by_outcode.items()):
        if len(schools) < MIN_SCHOOLS_PER_OUTCODE:
            continue
        scores = [s["quality_score"] for s in schools]
        rows.append({
            "outcode": oc,
            "n_schools_total": len(schools),
            "n_schools_outstanding": sum(1 for s in scores if s == 4),
            "n_schools_good_plus": sum(1 for s in scores if s >= 3),
            "n_schools_below_good": sum(1 for s in scores if s <= 2),
            "mean_quality_score": round(sum(scores) / len(scores), 3),
            "pct_outstanding": round(
                100.0 * sum(1 for s in scores if s == 4) / len(scores), 1),
            "pct_good_plus": round(
                100.0 * sum(1 for s in scores if s >= 3) / len(scores), 1),
        })

    print(f"\nOutcodes passing min-schools cutoff (>={MIN_SCHOOLS_PER_OUTCODE}): "
          f"{len(rows)}")
    rows_by_score = sorted(rows, key=lambda r: -r["mean_quality_score"])
    print(f"\nTop 10 outcodes by mean Ofsted quality (4=Outstanding, 1=Inadequate):")
    for r in rows_by_score[:10]:
        print(f"  {r['outcode']:6s}  mean={r['mean_quality_score']:.2f}  "
              f"n={r['n_schools_total']:2d}  "
              f"%outstanding={r['pct_outstanding']:.0f}  "
              f"%good+={r['pct_good_plus']:.0f}")
    print(f"\nBottom 10 outcodes:")
    for r in rows_by_score[-10:]:
        print(f"  {r['outcode']:6s}  mean={r['mean_quality_score']:.2f}  "
              f"n={r['n_schools_total']:2d}  "
              f"%outstanding={r['pct_outstanding']:.0f}  "
              f"%good+={r['pct_good_plus']:.0f}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[
            "outcode", "n_schools_total", "n_schools_outstanding",
            "n_schools_good_plus", "n_schools_below_good",
            "mean_quality_score", "pct_outstanding", "pct_good_plus"])
        w.writeheader()
        for r in rows:
            w.writerow(r)
    size_kb = OUT.stat().st_size / 1024
    print(f"\nWrote {OUT.relative_to(ROOT)}  "
          f"({len(rows)} outcodes, {size_kb:.0f} KB, {time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
