#!/usr/bin/env python3
"""
build_planning_permissions.py — V4-6 (data/planning_permissions_by_la.csv).

Aggregates UK planning permission grants per Local Planning Authority per
year. Source: gov.uk PS2 dataset (district planning application statistics).

Supply-pressure proxy: LAs granting many planning permissions are
expanding housing stock, which should put downward pressure on prices
all else equal. V2-2 currently has no supply-pressure feature; this
fills that gap (at LA level, not outcode level — see limitations).

LIMITATIONS:
  - LA-level granularity, not outcode-level. A single LA (e.g. Croydon)
    contains many outcodes. Mapping LA→outcode requires an outcode-to-LA
    crosswalk, which is doable but deferred to V4-6.1. For now we
    publish the LA-level dataset and document the gap.
  - "Total granted" includes all planning decisions, not just residential
    units. A V4-6.1 refinement would split out residential-only (PS2 has
    those columns; the parsing is more involved).
  - PPD-LA mapping is fuzzy in central London (City of London is its own
    LA but most LA-PPD work uses borough postcodes); kept simple here.

Output: data/planning_permissions_by_la.csv
  region, lpa_name, lpa_code, year, total_granted, total_decisions, grant_rate
"""
import csv
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "planning_ps2.csv"
OUT = ROOT / "data" / "planning_permissions_by_la.csv"

# Greater London + M25 commuter belt LAs. The M25 is a rough motorway ring;
# this is the canonical "Greater London + adjacent" list used by TfL and ONS
# for transport planning. About 35 LAs in scope.
M25_LAS = {
    # 33 London boroughs + City of London
    "Camden", "Greenwich", "Hackney", "Hammersmith and Fulham", "Islington",
    "Kensington and Chelsea", "Lambeth", "Lewisham", "Southwark",
    "Tower Hamlets", "Wandsworth", "Westminster", "City of London",
    "Barking and Dagenham", "Barnet", "Bexley", "Brent", "Bromley",
    "Croydon", "Ealing", "Enfield", "Haringey", "Harrow", "Havering",
    "Hillingdon", "Hounslow", "Kingston upon Thames", "Merton", "Newham",
    "Redbridge", "Richmond upon Thames", "Sutton", "Waltham Forest",
    # M25-adjacent commuter LAs (heavy commuter flow into London)
    "Dartford", "Gravesham", "Sevenoaks", "Tonbridge and Malling",
    "Tandridge", "Reigate and Banstead", "Mole Valley", "Epsom and Ewell",
    "Elmbridge", "Surrey Heath", "Spelthorne", "Runnymede",
    "Three Rivers", "Watford", "Hertsmere", "Welwyn Hatfield",
    "Broxbourne", "Epping Forest", "Brentwood", "Thurrock",
    # Plus a few more on the M25 fringe
    "Castle Point", "Basildon", "Slough", "Windsor and Maidenhead",
}


def main():
    t0 = time.time()
    print(f"Reading {RAW.name} ({RAW.stat().st_size / 1024 / 1024:.1f} MB) ...")

    by_la_year = defaultdict(lambda: {"decisions": 0, "granted": 0, "region": "", "lpa_code": ""})

    with RAW.open(encoding="cp1252") as f:
        rdr = csv.reader(f)
        # Skip first 2 metadata rows + 1 header row = 3 rows
        for _ in range(3):
            next(rdr)
        for row in rdr:
            if len(row) < 7:
                continue
            region = row[0]
            lpa_name = row[1]
            lpa_code = row[2]
            quarter = row[3]
            if lpa_name not in M25_LAS:
                continue
            try:
                total_decisions = int(row[4])
                total_granted = int(row[5])
            except (ValueError, IndexError):
                continue
            try:
                year = int(quarter.split()[0])  # "2024 Q3" -> 2024
            except ValueError:
                continue
            if year < 2010:
                continue
            k = (lpa_name, year)
            by_la_year[k]["decisions"] += total_decisions
            by_la_year[k]["granted"] += total_granted
            by_la_year[k]["region"] = region
            by_la_year[k]["lpa_code"] = lpa_code

    print(f"  parsed {len(by_la_year):,} (LPA, year) cells across "
          f"{len(set(k[0] for k in by_la_year))} M25 LAs")

    # Sort + write
    rows = []
    for (lpa, year), v in sorted(by_la_year.items()):
        rows.append({
            "region": v["region"],
            "lpa_name": lpa,
            "lpa_code": v["lpa_code"],
            "year": year,
            "total_granted": v["granted"],
            "total_decisions": v["decisions"],
            "grant_rate_pct": round(
                100.0 * v["granted"] / v["decisions"], 1)
                if v["decisions"] else 0.0,
        })

    # Sanity: M25-wide totals by year
    print("\nM25 totals by year (all granted permissions across all M25 LAs):")
    by_year = defaultdict(int)
    for r in rows:
        by_year[r["year"]] += r["total_granted"]
    for y in sorted(by_year):
        print(f"  {y}: {by_year[y]:,} granted permissions across M25")

    print("\nTop 10 LAs by total grants 2020-2024:")
    by_la = defaultdict(int)
    for r in rows:
        if 2020 <= r["year"] <= 2024:
            by_la[r["lpa_name"]] += r["total_granted"]
    for lpa, n in sorted(by_la.items(), key=lambda x: -x[1])[:10]:
        print(f"  {lpa}: {n:,}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[
            "region", "lpa_name", "lpa_code", "year",
            "total_granted", "total_decisions", "grant_rate_pct"])
        w.writeheader()
        w.writerows(rows)
    size_kb = OUT.stat().st_size / 1024
    print(f"\nWrote {OUT.relative_to(ROOT)}  "
          f"({len(rows)} rows, {size_kb:.0f} KB, {time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
