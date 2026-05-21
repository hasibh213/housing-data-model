#!/usr/bin/env python3
"""
Milestone 3 — the M25-wide potential-uplift map.

Milestones 1 and 2 showed that *measuring* what the market has already priced
in is confounded and does not scale: the inner/outer London cycle and local
gentrification swamp the signal. Doing that across thousands of hexes would be
thousands of times the noise.

So Milestone 3 is not a measurement. It is a forward model. The M25 is tiled
with H3 hexagons; each hex is coloured by the modelled price uplift it would
gain from announced transport infrastructure nearby:

  * new-station projects (HS2 Old Oak Common, the DLR Thamesmead extension,
    the Old Kent Road stations on the Bakerloo extension) apply the published
    Nationwide distance-decay premium
  * service-upgrade points (Crossrail 2's Epsom branch, the Bakerloo upgrade
    at New Cross Gate and Lewisham) apply the Abbey Wood service-upgrade premium

A hex's potential uplift is the strongest single nearby project. Because this
is a forward geometric model it has two big advantages over a measurement
model: it sidesteps the confounders entirely, and it needs no historical
station data at all.

Each project also carries a credibility, from "under construction" down to
"shelved". potential x credibility = an honest expected uplift. The gap
between a high potential and a low credibility is exactly the long-term play
the whole project set out to find.

The Sutton Link tram is excluded: it was cancelled in 2023, so it has no
potential uplift to model.
"""

import json
import math
from datetime import datetime, timezone
from pathlib import Path

import h3
import numpy as np

# --- config ---------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "web" / "m3_data.json"

H3_RES = 8                 # ~0.74 km2 per hex, ~2000+ hexes for the M25
RANGE_M = 1800.0           # a project's influence reaches zero at this distance
U_NEWSTATION = 0.080       # premium 500 m from a new station (Nationwide)
U_SERVICE = 0.110          # service-upgrade premium (Abbey Wood midpoint)

# Nationwide distance-decay reference points: metres -> premium.
DECAY_POINTS = [(500, 0.080), (750, 0.056), (1000, 0.035)]

# Approximate M25 boundary ring (lat, lng).
M25_RING = [
    (51.69, -0.18), (51.69, 0.01), (51.62, 0.27), (51.47, 0.26),
    (51.40, 0.17), (51.28, 0.05), (51.25, -0.10), (51.27, -0.32),
    (51.32, -0.42), (51.40, -0.55), (51.55, -0.50), (51.66, -0.35),
]

# Credibility by project status — the "will it actually happen" axis.
CREDIBILITY = {
    "under construction": 0.95,
    "funded": 0.85,
    "safeguarded": 0.40,
    "shelved": 0.15,
}

# Announced infrastructure. Proposed-station coordinates are approximate.
INFRASTRUCTURE = [
    {"name": "Old Oak Common", "project": "HS2 / Old Oak Common interchange",
     "type": "new-station", "status": "under construction",
     "lat": 51.5310, "lng": -0.2490, "approximate": False},
    {"name": "Beckton Riverside", "project": "DLR Thamesmead extension",
     "type": "new-station", "status": "funded",
     "lat": 51.5085, "lng": 0.0760, "approximate": True},
    {"name": "Thamesmead", "project": "DLR Thamesmead extension",
     "type": "new-station", "status": "funded",
     "lat": 51.5045, "lng": 0.1130, "approximate": True},
    {"name": "Old Kent Road 1", "project": "Bakerloo line extension",
     "type": "new-station", "status": "safeguarded",
     "lat": 51.4905, "lng": -0.0775, "approximate": True},
    {"name": "Old Kent Road 2", "project": "Bakerloo line extension",
     "type": "new-station", "status": "safeguarded",
     "lat": 51.4820, "lng": -0.0635, "approximate": True},
    {"name": "New Cross Gate", "project": "Bakerloo line extension",
     "type": "service-upgrade", "status": "safeguarded",
     "lat": 51.4753, "lng": -0.0404, "approximate": False},
    {"name": "Lewisham", "project": "Bakerloo line extension",
     "type": "service-upgrade", "status": "safeguarded",
     "lat": 51.4657, "lng": -0.0142, "approximate": False},
    # Crossrail 2 Epsom branch — the Milestone 1 corridor, service-upgrade.
    {"name": "Wimbledon", "project": "Crossrail 2 (Epsom branch)",
     "type": "service-upgrade", "status": "shelved",
     "lat": 51.42419, "lng": -0.20284, "approximate": False},
    {"name": "Raynes Park", "project": "Crossrail 2 (Epsom branch)",
     "type": "service-upgrade", "status": "shelved",
     "lat": 51.41093, "lng": -0.22781, "approximate": False},
    {"name": "Motspur Park", "project": "Crossrail 2 (Epsom branch)",
     "type": "service-upgrade", "status": "shelved",
     "lat": 51.39965, "lng": -0.25766, "approximate": False},
    {"name": "Worcester Park", "project": "Crossrail 2 (Epsom branch)",
     "type": "service-upgrade", "status": "shelved",
     "lat": 51.37839, "lng": -0.24305, "approximate": False},
    {"name": "Stoneleigh", "project": "Crossrail 2 (Epsom branch)",
     "type": "service-upgrade", "status": "shelved",
     "lat": 51.34128, "lng": -0.24938, "approximate": False},
    {"name": "Ewell West", "project": "Crossrail 2 (Epsom branch)",
     "type": "service-upgrade", "status": "shelved",
     "lat": 51.35272, "lng": -0.27081, "approximate": False},
    {"name": "Epsom", "project": "Crossrail 2 (Epsom branch)",
     "type": "service-upgrade", "status": "shelved",
     "lat": 51.31596, "lng": -0.26328, "approximate": False},
]


def haversine_m(lat1, lng1, lat2, lng2):
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lng2 - lng1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


# --- distance-decay function ---------------------------------------------
# Fit premium(d) = A * exp(-B * d) to the Nationwide reference points.
_ds = np.array([d for d, _ in DECAY_POINTS])
_ps = np.array([p for _, p in DECAY_POINTS])
_slope, _intercept = np.polyfit(_ds, np.log(_ps), 1)
DECAY_A, DECAY_B = math.exp(_intercept), -_slope
_AT_500 = DECAY_A * math.exp(-DECAY_B * 500.0)


def uplift(distance_m, peak_at_500):
    """Premium at a given distance, scaled so 500 m equals peak_at_500.
    Held flat inside 500 m, zero beyond RANGE_M."""
    if distance_m >= RANGE_M:
        return 0.0
    raw = DECAY_A * math.exp(-DECAY_B * max(distance_m, 500.0))
    return raw * (peak_at_500 / _AT_500)


# --- generate hexes and score them ---------------------------------------
cells = list(h3.polygon_to_cells(h3.LatLngPoly(M25_RING), H3_RES))
print(f"M25 tiled with {len(cells)} H3 res-{H3_RES} hexes")

hexes = []
for cell in cells:
    clat, clng = h3.cell_to_latlng(cell)
    best, driver = 0.0, None
    for node in INFRASTRUCTURE:
        peak = U_SERVICE if node["type"] == "service-upgrade" else U_NEWSTATION
        contrib = uplift(haversine_m(clat, clng, node["lat"], node["lng"]), peak)
        if contrib > best:
            best, driver = contrib, node

    ring = [[round(lng, 5), round(lat, 5)]
            for lat, lng in h3.cell_to_boundary(cell)]
    ring.append(ring[0])  # close the polygon

    rec = {"h3": cell, "boundary": ring, "potential_uplift": round(best, 4)}
    if driver:
        cred = CREDIBILITY[driver["status"]]
        rec.update({
            "driver": driver["project"],
            "driver_status": driver["status"],
            "credibility": cred,
            "expected_uplift": round(best * cred, 4),
        })
    else:
        rec.update({"driver": None, "driver_status": None,
                    "credibility": 0.0, "expected_uplift": 0.0})
    hexes.append(rec)

# --- summary --------------------------------------------------------------
lit = [h for h in hexes if h["potential_uplift"] > 0]
by_project = {}
for h in lit:
    by_project.setdefault(h["driver"], []).append(h["potential_uplift"])

print(f"\n{len(lit)} of {len(hexes)} hexes have potential uplift from "
      f"announced infrastructure.\n")
print(f"{'project':<36} {'hexes':>6} {'max uplift':>11} {'status':<18}")
status_of = {n["project"]: n["status"] for n in INFRASTRUCTURE}
for proj in sorted(by_project, key=lambda p: -max(by_project[p])):
    vals = by_project[proj]
    print(f"{proj:<36} {len(vals):>6} {max(vals) * 100:>10.1f}% "
          f"{status_of[proj]:<18}")

# --- emit -----------------------------------------------------------------
out = {
    "meta": {
        "generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "title": "M25 — potential uplift from announced transport infrastructure",
        "h3_resolution": H3_RES,
        "method": ("Forward geometric model. Each hex is scored by the strongest "
                   "nearby announced project: new stations apply the Nationwide "
                   "distance-decay premium, service upgrades apply the Abbey Wood "
                   "premium. potential x credibility = expected uplift."),
        "u_newstation": U_NEWSTATION,
        "u_service": U_SERVICE,
        "credibility_legend": CREDIBILITY,
        "note": ("Potential uplift is what an area would gain if the project is "
                 "built. It is not a measurement of current prices. Proposed "
                 "station coordinates are approximate."),
    },
    "hexes": hexes,
    "infrastructure": [
        {**n, "credibility": CREDIBILITY[n["status"]]} for n in INFRASTRUCTURE
    ],
}
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(out, separators=(",", ":")))
print(f"\nWrote {OUT.relative_to(ROOT)} ({OUT.stat().st_size / 1024:.0f} KB)")
