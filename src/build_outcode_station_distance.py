#!/usr/bin/env python3
"""
build_outcode_station_distance.py — V2-4-lite prerequisite.

The design-doc V2-4 (journey-time isochrones via r5py + GTFS + OSM) is blocked
by data acquisition: there is no reliable no-auth path to a London GTFS feed,
and the TfL Open Data Portal's sign-up is currently buggy. V2-4-lite is the
pragmatic substitute: compute haversine distance from every outcode centroid
to its nearest major rail hub. Coarser than journey-time, but captures the
'transport-proximity' signal that V2-3's placebo result said the model was
missing.

The station list is hand-curated rather than fetched live so the V2-2 build
stays deterministic against a frozen snapshot — same reproducibility rationale
as data/outcode_centroids.json and data/events.json.

    data/m25.parquet         (M25 outcodes via distinct query)
    data/outcode_centroids.json
            |
            |  haversine_km(outcode_centroid, every station) -> min per outcode
            v
    data/outcode_station_distance.json  {outcode: {nearest, dist_km}}
"""
import json
import time
from pathlib import Path

import duckdb

import ppd  # haversine_km

ROOT = Path(__file__).resolve().parent.parent
CENTROIDS = ROOT / "data" / "outcode_centroids.json"
OUT = ROOT / "data" / "outcode_station_distance.json"

# ~70 major London rail hubs, hand-curated. Coverage criteria:
#   - All Zone-1 Tube terminals + major Zone-1 interchanges
#   - Elizabeth Line central + outer stations (Crossrail event was V2-1's
#     biggest single intervention; we want fine resolution near these)
#   - Major Overground hubs (East London Line, North London Line, orbital)
#   - DLR new-station outcomes (Lewisham, Woolwich Arsenal, etc.)
#   - One major Tube/Rail interchange per M25 postcode area, so every outcode
#     has a credible nearest-hub even at the M25 edge
#
# Coordinates are from public-domain sources to ~5 decimal places (~1 m).
# Not every London station — the model's spatial polynomial + area FE already
# capture broad spatial trend; this set surfaces the SPECIFIC transport-
# infrastructure signal.
STATIONS = [
    # Zone-1 Tube / National Rail terminals (16)
    ("Bank / Monument",          51.51350, -0.08830),
    ("Charing Cross",            51.50740, -0.12810),
    ("Embankment",               51.50740, -0.12260),
    ("Euston",                   51.52820, -0.13370),
    ("Fenchurch Street",         51.51170, -0.07910),
    ("Holborn",                  51.51740, -0.11990),
    ("King's Cross St Pancras",  51.53080, -0.12380),
    ("Leicester Square",         51.51130, -0.12810),
    ("Liverpool Street",         51.51810, -0.08140),
    ("London Bridge",            51.50500, -0.08650),
    ("Marylebone",               51.52260, -0.16350),
    ("Oxford Circus",            51.51510, -0.14130),
    ("Paddington",               51.51540, -0.17550),
    ("Piccadilly Circus",        51.50980, -0.13420),
    ("Victoria",                 51.49650, -0.14440),
    ("Waterloo",                 51.50310, -0.11320),

    # Elizabeth Line central + key Zone-2 stations (12)
    ("Bond Street",              51.51420, -0.14940),
    ("Tottenham Court Road",     51.51650, -0.13080),
    ("Farringdon",               51.52030, -0.10530),
    ("Whitechapel",              51.51930, -0.06170),
    ("Canary Wharf",             51.50510, -0.01900),
    ("Custom House",             51.50930,  0.02650),
    ("Woolwich (Elizabeth Line)",51.49020,  0.06970),
    ("Abbey Wood",               51.49060,  0.12080),
    ("Forest Gate",              51.54950,  0.02440),
    ("Manor Park",               51.55190,  0.04630),
    ("Seven Kings",              51.56370,  0.09540),
    ("Gidea Park",               51.58370,  0.20300),

    # JLE + outer SE/E stations (8)
    ("Canada Water",             51.49830, -0.05000),
    ("Bermondsey",               51.49790, -0.06390),
    ("North Greenwich",          51.50050,  0.00400),
    ("Canning Town",             51.51470,  0.00830),
    ("West Ham",                 51.52850,  0.00570),
    ("Stratford",                51.54160, -0.00350),
    ("Lewisham (DLR/Rail)",      51.46550, -0.01360),
    ("Woolwich Arsenal (DLR)",   51.49000,  0.07010),

    # Major Overground/N London hubs (8)
    ("Highbury & Islington",     51.54620, -0.10370),
    ("Camden Town",              51.53920, -0.14260),
    ("Finsbury Park",            51.56410, -0.10620),
    ("Walthamstow Central",      51.58290, -0.01920),
    ("Tottenham Hale",           51.58820, -0.05980),
    ("Wood Green",               51.59750, -0.10970),
    ("Dalston Junction",         51.54540, -0.07580),
    ("Hackney Central",          51.54720, -0.05601),

    # NW / W London hubs (8)
    ("Wembley Central",          51.55300, -0.29610),
    ("Wembley Park",             51.56350, -0.27950),
    ("Edgware",                  51.61370, -0.27450),
    ("Stanmore",                 51.61930, -0.30270),
    ("Harrow-on-the-Hill",       51.57930, -0.33730),
    ("Ealing Broadway",          51.51520, -0.30180),
    ("Hammersmith",              51.49280, -0.22370),
    ("Shepherd's Bush",          51.50360, -0.22180),

    # SW / S London hubs (10)
    ("Clapham Junction",         51.46410, -0.17010),
    ("Vauxhall",                 51.48560, -0.12470),
    ("Wimbledon",                51.42140, -0.20650),
    ("Putney",                   51.46050, -0.21600),
    ("Richmond",                 51.46320, -0.30140),
    ("Twickenham",               51.44990, -0.33060),
    ("Kingston",                 51.41290, -0.30070),
    ("Sutton",                   51.35930, -0.19000),
    ("East Croydon",             51.37530, -0.09280),
    ("Streatham",                51.42500, -0.13190),

    # SE London + Kent edge (7)
    ("Greenwich",                51.47740, -0.01460),
    ("Crystal Palace",           51.41800, -0.07500),
    ("Forest Hill",              51.43930, -0.05330),
    ("Bromley South",            51.40010,  0.01790),
    ("Bexleyheath",              51.45840,  0.14210),
    ("Sidcup",                   51.42660,  0.10350),
    ("Charlton",                 51.48650,  0.03190),

    # E / NE / Essex edge (5)
    ("Ilford",                   51.55860,  0.07000),
    ("Barking",                  51.53960,  0.08140),
    ("Romford",                  51.57550,  0.18300),
    ("Upminster",                51.55890,  0.25110),
    ("Loughton",                 51.64140,  0.05521),

    # West / Heathrow corridor (3)
    ("Hounslow Central",         51.47100, -0.36690),
    ("Heathrow Terminals 2 & 3", 51.47130, -0.45240),
    ("Uxbridge",                 51.54620, -0.47780),

    # Outer N / Hertfordshire edge (3)
    ("Watford Junction",         51.66280, -0.39570),
    ("Cockfosters",              51.65170, -0.14990),
    ("Epping",                   51.69380,  0.11380),
]


def main():
    duckdb.sql("PRAGMA disable_progress_bar")
    t0 = time.time()

    centroids = json.loads(CENTROIDS.read_text())["outcodes"]
    print(f"Outcodes: {len(centroids)}   Stations: {len(STATIONS)}")

    # For each outcode, find the nearest station.
    out = {}
    dist_values = []
    for outcode, c in centroids.items():
        best_name, best_dist = None, float("inf")
        for name, lat, lng in STATIONS:
            d = ppd.haversine_km(c["lat"], c["lng"], lat, lng)
            if d < best_dist:
                best_name, best_dist = name, d
        out[outcode] = {
            "nearest": best_name,
            "dist_km": round(best_dist, 4),
        }
        dist_values.append(best_dist)

    # Sanity: at least one outcode close to a station, none absurdly far.
    near = sorted(dist_values)
    print(f"  dist_km distribution: "
          f"min={near[0]:.2f}  median={near[len(near)//2]:.2f}  "
          f"p90={near[int(len(near)*0.9)]:.2f}  max={near[-1]:.2f}")
    if near[-1] > 20:
        far = sorted(out.items(), key=lambda kv: -kv[1]["dist_km"])[:5]
        print(f"  WARN: farthest outcodes (might need more stations in the list):")
        for oc, rec in far:
            print(f"    {oc:<5}  {rec['dist_km']:.2f} km  "
                  f"-> {rec['nearest']!r}")

    payload = {
        "schema_version": 1,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source": "hand-curated London rail-hub list (V2-4-lite)",
        "station_count": len(STATIONS),
        "outcode_count": len(out),
        "outcodes": dict(sorted(out.items())),
    }
    OUT.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nWrote {OUT.relative_to(ROOT)} — "
          f"{OUT.stat().st_size/1024:.0f} KB  ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
