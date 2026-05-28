#!/usr/bin/env python3
"""
build_jobs_weighted_accessibility.py — V4-3 (data/jobs_accessibility.csv).

Replaces V2-4's single-destination "minutes to Charing Cross" metric
with a jobs-weighted composite accessibility score per outcode. Uses the
existing TfL Journey Planner data (V2-4) — no new API calls.

The formula (Hansen 1959, standard in transport accessibility literature
+ UK DfT Wider Economic Impacts guidance):

    A(i) = sum over destinations d of:  jobs(d) / time(i, d)^β

Where:
  - i       = the outcode (origin)
  - d       = each major London employment node (destination)
  - jobs(d) = approximate jobs count at destination
  - time    = peak-hour TfL Journey Planner minutes
  - β       = 1.5 (decay exponent; standard practice for London-scale models)

Result is normalised to 0-100 so the values are comparable on the map.

Jobs counts per destination (sources cited; relative weights matter more
than absolute numbers for ranking purposes):

  charing_cross    150_000  (West End mix + government cluster)
  canary_wharf     150_000  (Canary Wharf Group reported 2024)
  kings_cross       60_000  (Knowledge Quarter: Google, Meta, biotech, UAL)
  liverpool_street 500_000  (City of London Corp resident-employment data,
                             2023; the largest jobs node in the UK)
  paddington        30_000  (Brunel area + offices)
  hammersmith       30_000  (West London cluster + GSK)
  stratford         50_000  (post-Olympic + Westfield + Get Living estate)
  waterloo          75_000  (South Bank cluster)

  TOTAL           1_045_000

These are approximate but match the order-of-magnitude of City of London
Corporation + Canary Wharf Group public reports + ONS Workplace Population
2021. A more rigorous V4-3.1 would fetch ONS WP002 Census 2021 figures
per LSOA and aggregate to destinations.

Limitation: this metric measures ACCESSIBILITY TO LONDON EMPLOYMENT. It
does not capture:
- Local jobs within walking distance of the outcode (suburban jobs)
- Off-peak / weekend accessibility (commuting-only view)
- Specific industry clusters (tech buyer would weight Kings Cross higher)

Output: data/jobs_accessibility.csv  (one row per outcode)
  outcode, accessibility_score, rank_in_m25,
  best_destination, best_destination_minutes
"""
import csv
import json
import math
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
JT_PATH = ROOT / "data" / "outcode_journey_times.json"
OUT = ROOT / "data" / "jobs_accessibility.csv"

# Jobs counts per destination (approximate; see module docstring for sources)
JOBS_BY_DESTINATION = {
    "liverpool_street": 500_000,   # City of London cluster (largest UK)
    "canary_wharf":     150_000,
    "charing_cross":    150_000,   # West End / Government
    "waterloo":          75_000,
    "kings_cross":       60_000,   # Knowledge Quarter (tech + biotech)
    "stratford":         50_000,
    "paddington":        30_000,
    "hammersmith":       30_000,
}

DECAY_BETA = 1.5  # Hansen-style decay exponent (standard transport literature)


def hansen_accessibility(times_min):
    """
    Compute jobs-weighted accessibility for one outcode.

    times_min: dict[destination, minutes] from TfL Journey Planner.

    Returns: (score, best_destination, best_minutes).
    """
    score = 0.0
    best_dest = None
    best_time = float("inf")
    for dest, jobs in JOBS_BY_DESTINATION.items():
        t = times_min.get(dest)
        if t is None or t <= 0:
            continue
        score += jobs / (t ** DECAY_BETA)
        if t < best_time:
            best_time = t
            best_dest = dest
    return score, best_dest, (None if best_time == float("inf") else best_time)


def main():
    t0 = time.time()
    jt = json.loads(JT_PATH.read_text())
    print(f"Journey times: {len(jt['outcodes'])} outcodes × "
          f"{len(jt['destinations'])} destinations")

    raw_scores = {}
    metadata = {}
    for oc, dests in jt["outcodes"].items():
        # Build peak-time dict for this outcode
        times = {}
        for d, info in dests.items():
            t = info.get("peak_min")
            if t is not None:
                times[d] = float(t)
        if not times:
            continue
        score, best_dest, best_t = hansen_accessibility(times)
        raw_scores[oc] = score
        metadata[oc] = (best_dest, best_t)

    # Normalise to 0-100 scale (min-max)
    raw_min = min(raw_scores.values())
    raw_max = max(raw_scores.values())
    normalised = {
        oc: 100.0 * (s - raw_min) / (raw_max - raw_min)
        for oc, s in raw_scores.items()
    }

    # Rank
    ranked = sorted(normalised.items(), key=lambda x: -x[1])

    print(f"\nTop 10 outcodes by jobs-weighted accessibility:")
    for rank, (oc, score) in enumerate(ranked[:10], 1):
        best_d, best_t = metadata[oc]
        print(f"  {rank:2d}. {oc:6s}  score={score:6.2f}  "
              f"best={best_d} ({best_t:.0f} min)")
    print(f"\nBottom 10 outcodes (worst accessibility):")
    for rank, (oc, score) in enumerate(ranked[-10:], len(ranked) - 9):
        best_d, best_t = metadata[oc]
        print(f"  {rank:3d}. {oc:6s}  score={score:6.2f}  "
              f"best={best_d} ({best_t:.0f} min)")

    # Write CSV
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["outcode", "accessibility_score", "rank_in_m25",
                    "best_destination", "best_destination_minutes"])
        for rank, (oc, score) in enumerate(ranked, 1):
            best_d, best_t = metadata[oc]
            w.writerow([oc, round(score, 2), rank, best_d, round(best_t, 1)])
    size_kb = OUT.stat().st_size / 1024
    print(f"\nWrote {OUT.relative_to(ROOT)}  "
          f"({len(normalised)} outcodes, {size_kb:.0f} KB, {time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
