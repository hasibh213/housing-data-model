#!/usr/bin/env python3
"""
Milestone 4 — the time-scrubber data pipeline.

Assembles web/m4_data.json for the time-machine map: ~25 London areas with
25 years of price history, plus an infrastructure timeline.

Each area's median price is indexed to its year-2000 value (2000 = 100). Then,
for each year, every area is scored RELATIVE to the cross-area median that
year. Relative index above 1.0 means the area pulled ahead of the pack;
below 1.0 means it fell behind. Indexing to a common base and then taking the
yearly relative position strips out general inflation, so scrubbing the slider
shows the race between areas — not just everything going up together.

The areas are the ones earlier milestones already studied: the Crossrail 2
Epsom corridor, the Elizabeth Line and Overground areas, and a set of controls.
"""

import json
from datetime import datetime, timezone
from pathlib import Path

import duckdb

# --- config ---------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "pp-complete.csv"
OUT = ROOT / "web" / "m4_data.json"
YEAR_MIN, YEAR_MAX = 2000, 2024
BASE_YEAR = 2000

# (outcode, name, group, lat, lng). group drives marker styling.
AREAS = [
    # Crossrail 2 Epsom corridor (Milestone 1)
    ("SW19", "Wimbledon", "corridor", 51.42419, -0.20284),
    ("SW20", "Raynes Park", "corridor", 51.41093, -0.22781),
    ("KT3", "Motspur Park", "corridor", 51.39965, -0.25766),
    ("KT4", "Worcester Park", "corridor", 51.37839, -0.24305),
    ("KT17", "Stoneleigh", "corridor", 51.34128, -0.24938),
    ("KT19", "West Ewell", "corridor", 51.35272, -0.27081),
    ("KT18", "Epsom", "corridor", 51.31596, -0.26328),
    # Elizabeth Line areas (Milestone 2)
    ("SE2", "Abbey Wood", "elizabeth", 51.48990, 0.11618),
    ("E7", "Forest Gate", "elizabeth", 51.54713, 0.02749),
    ("E12", "Manor Park", "elizabeth", 51.55073, 0.05308),
    ("IG3", "Seven Kings", "elizabeth", 51.56333, 0.10292),
    ("RM2", "Gidea Park", "elizabeth", 51.58433, 0.20343),
    ("UB1", "Southall", "elizabeth", 51.51535, -0.37375),
    # East London Line Overground areas (Milestone 2)
    ("SE23", "Forest Hill", "ell", 51.44147, -0.04910),
    ("SE26", "Sydenham", "ell", 51.42777, -0.05453),
    # Controls / contrast
    ("DA17", "Belvedere", "control", 51.48648, 0.14878),
    ("SM1", "Sutton", "control", 51.36707, -0.19282),
    ("CR0", "Croydon", "control", 51.37324, -0.07794),
    ("N8", "Hornsey", "control", 51.58322, -0.11955),
    ("SE9", "Eltham", "control", 51.44510, 0.05492),
    ("HA0", "Wembley", "control", 51.55107, -0.30530),
    ("TW3", "Hounslow", "control", 51.46827, -0.36398),
    ("BR1", "Bromley", "control", 51.41203, 0.02093),
    ("E11", "Leytonstone", "control", 51.56871, 0.01360),
    ("NW2", "Cricklewood", "control", 51.55829, -0.22016),
]

# Infrastructure events the slider passes.
TIMELINE = [
    (2008, "Crossrail Act — Elizabeth Line legal go-ahead"),
    (2010, "East London Line Overground extension opens"),
    (2015, "Crossrail 2 route safeguarding consultation"),
    (2021, "Bakerloo line extension route safeguarded"),
    (2022, "Elizabeth Line opens"),
    (2024, "DLR Thamesmead extension funding approved"),
]

PPD_NAMES = [
    "transaction_id", "price", "date", "postcode", "property_type",
    "old_new", "duration", "paon", "saon", "street", "locality",
    "town", "district", "county", "ppd_category", "record_status",
]

# --- query ----------------------------------------------------------------
outcode_sql = ", ".join(f"'{o}'" for o, *_ in AREAS)
names_sql = "[" + ", ".join(f"'{n}'" for n in PPD_NAMES) + "]"
query = f"""
SELECT
    CAST(substr(date, 1, 4) AS INTEGER)   AS year,
    split_part(postcode, ' ', 1)          AS outcode,
    median(CAST(price AS BIGINT))         AS median_price
FROM read_csv('{DATA}', header = false, all_varchar = true, names = {names_sql})
WHERE split_part(postcode, ' ', 1) IN ({outcode_sql})
  AND ppd_category = 'A'
  AND old_new = 'N'
  AND CAST(substr(date, 1, 4) AS INTEGER) BETWEEN {YEAR_MIN} AND {YEAR_MAX}
GROUP BY 1, 2
ORDER BY 1, 2
"""
print(f"Scanning {DATA.name} ({DATA.stat().st_size / 1e9:.1f} GB) with DuckDB ...")
price = duckdb.sql(query).df().pivot(index="year", columns="outcode",
                                     values="median_price")

# --- index each area to 2000 = 100 ---------------------------------------
years = list(range(YEAR_MIN, YEAR_MAX + 1))
index = {}  # outcode -> {year: index}
for outcode, *_ in AREAS:
    base = price[outcode].get(BASE_YEAR)
    if base is None or base != base:                 # fall back to first year
        base = price[outcode].dropna().iloc[0]
    index[outcode] = {y: float(price[outcode].get(y, float("nan")) / base * 100)
                      for y in years}

# --- per-year relative index (area index / cross-area median index) ------
relative = {o: {} for o, *_ in AREAS}
for y in years:
    vals = sorted(v for o in index if (v := index[o][y]) == v)
    med = vals[len(vals) // 2] if vals else 100.0
    for o in index:
        iv = index[o][y]
        relative[o][y] = round(iv / med, 4) if iv == iv and med else None

# --- assemble -------------------------------------------------------------
areas_out = []
for outcode, name, group, lat, lng in AREAS:
    areas_out.append({
        "outcode": outcode, "name": name, "group": group,
        "lat": lat, "lng": lng,
        "index": [[y, round(index[outcode][y], 1)] for y in years
                  if index[outcode][y] == index[outcode][y]],
        "relative": [[y, relative[outcode][y]] for y in years
                     if relative[outcode][y] is not None],
        "median": [[y, int(price[outcode].get(y))] for y in years
                   if price[outcode].get(y) == price[outcode].get(y)],
    })

out = {
    "meta": {
        "generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "title": "M25 housing — the time machine",
        "year_min": YEAR_MIN, "year_max": YEAR_MAX, "base_year": BASE_YEAR,
        "method": ("Each area's median price indexed to 2000 = 100, then scored "
                   "each year relative to the cross-area median. Above 1.0 = "
                   "pulled ahead of the pack; below = fell behind."),
    },
    "areas": areas_out,
    "timeline": [{"year": y, "label": lbl} for y, lbl in TIMELINE],
}
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(out, separators=(",", ":")))

# --- summary --------------------------------------------------------------
print(f"\n{len(areas_out)} areas, {YEAR_MIN}-{YEAR_MAX}.")
print(f"\n{'area':<16} {'group':<10} {'rel 2000':>9} {'rel 2014':>9} {'rel 2024':>9}")
for a in sorted(areas_out, key=lambda a: -dict(a["relative"]).get(YEAR_MAX, 0)):
    r = dict(a["relative"])
    print(f"{a['name']:<16} {a['group']:<10} "
          f"{r.get(2000, 0):>9.3f} {r.get(2014, 0):>9.3f} {r.get(2024, 0):>9.3f}")
print(f"\nWrote {OUT.relative_to(ROOT)} ({OUT.stat().st_size / 1024:.0f} KB)")
