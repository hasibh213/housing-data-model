#!/usr/bin/env python3
"""
Milestone 2 — the lag model.

The Abbey Wood assignment found, for one event, that a transport upgrade is
priced in as a discrete step years before opening, then decays if the opening
slips. Milestone 2 asks: does that generalise?

It runs the Abbey Wood method across more transport upgrades:

  Elizabeth Line (opened 2022, Crossrail Act 2008) at 6 existing-station areas
  East London Line Overground extension (opened 2010, funded ~2005) at 2 areas

The Northern Line Extension to Battersea is deliberately excluded: Nine Elms is
a regeneration megaproject, so the tube effect cannot be separated from it.

For each treated area:
  * matched controls are drawn from a never-upgraded London pool, by actual
    geographic proximity and pre-period price (a difference-in-differences design)
  * ratio = treated median / matched-control mean median
  * abnormal premium = ratio - pre-period baseline ratio
  * the onset year is the first sustained breach above pre-period noise
  * peak magnitude, peak year, and decay-since-peak are recorded
  * lag = opening year - onset year

Output: a lag distribution. How many years before opening the step fires, how
big it is, how much it decays. Honest about a thin, mostly single-event sample.
"""

import json
import math
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import numpy as np

# --- config ---------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "pp-complete.csv"
OUT_JSON = ROOT / "analysis" / "m2_lag.json"
OUT_CHART = ROOT / "analysis" / "m2_lag_distribution.png"

YEAR_MIN, YEAR_MAX = 1995, 2024
MATCH_K = 5            # matched controls per treated area
GEO_PREFILTER = 11     # nearest-by-distance shortlist before price matching

# Events. Each treated area: (outcode, name, lat, lng).
EVENTS = {
    "Elizabeth Line": {
        "opening": 2022, "scheme_year": 2008, "pre_period": (2000, 2007),
        "areas": [
            ("SE2", "Abbey Wood", 51.48990, 0.11618),
            ("E7", "Forest Gate", 51.54713, 0.02749),
            ("E12", "Manor Park", 51.55073, 0.05308),
            ("IG3", "Seven Kings", 51.56333, 0.10292),
            ("RM2", "Gidea Park", 51.58433, 0.20343),
            ("UB1", "Southall", 51.51535, -0.37375),
        ],
    },
    "East London Line extension": {
        "opening": 2010, "scheme_year": 2005, "pre_period": (1996, 2003),
        "areas": [
            ("SE23", "Forest Hill", 51.44147, -0.04910),
            ("SE26", "Sydenham", 51.42777, -0.05453),
        ],
    },
}

# Never-upgraded London outcodes — the control pool. (outcode, lat, lng)
CONTROL_POOL = [
    ("N8", 51.58322, -0.11955), ("N12", 51.61491, -0.17761),
    ("N14", 51.63442, -0.13091), ("NW2", 51.55829, -0.22016),
    ("NW9", 51.58824, -0.25480), ("E6", 51.52657, 0.05381),
    ("E11", 51.56871, 0.01360), ("E18", 51.59278, 0.02504),
    ("IG2", 51.57619, 0.08157), ("SE9", 51.44510, 0.05492),
    ("SE12", 51.44458, 0.01989), ("SE3", 51.46905, 0.02021),
    ("BR1", 51.41203, 0.02093), ("SW16", 51.42127, -0.12925),
    ("SM4", 51.39301, -0.19966), ("SM5", 51.36867, -0.16880),
    ("CR0", 51.37324, -0.07794), ("HA0", 51.55107, -0.30530),
    ("TW3", 51.46827, -0.36398), ("UB5", 51.54311, -0.37652),
    ("DA7", 51.46565, 0.14616), ("DA16", 51.46484, 0.10622),
    ("DA8", 51.47576, 0.17560), ("DA17", 51.48648, 0.14878),
    ("RM9", 51.54037, 0.13444), ("IG8", 51.60919, 0.03700),
    ("UB6", 51.53919, -0.34036), ("TW7", 51.47291, -0.33598),
    ("SE6", 51.43851, -0.01649), ("SE13", 51.45964, -0.00966),
]

PPD_NAMES = [
    "transaction_id", "price", "date", "postcode", "property_type",
    "old_new", "duration", "paon", "saon", "street", "locality",
    "town", "district", "county", "ppd_category", "record_status",
]


def haversine_km(lat1, lng1, lat2, lng2):
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lng2 - lng1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


# --- query ----------------------------------------------------------------
control_geo = {oc: (lat, lng) for oc, lat, lng in CONTROL_POOL}
treated = [(ev, oc, nm, lat, lng) for ev, cfg in EVENTS.items()
           for oc, nm, lat, lng in cfg["areas"]]
all_outcodes = [t[1] for t in treated] + list(control_geo)
outcode_sql = ", ".join(f"'{o}'" for o in all_outcodes)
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


# --- helpers --------------------------------------------------------------
def match_controls(lat, lng, pre0, pre1):
    """Geographically nearest, then price-nearest, controls for a treated area."""
    treated_pre = float(price.loc[pre0:pre1, t_oc].mean())
    by_dist = sorted(control_geo,
                     key=lambda c: haversine_km(lat, lng, *control_geo[c]))
    shortlist = by_dist[:GEO_PREFILTER]
    by_price = sorted(shortlist, key=lambda c: abs(
        float(price.loc[pre0:pre1, c].mean()) - treated_pre))
    return by_price[:MATCH_K], treated_pre


def trend_quality(slope, sd):
    if abs(slope) <= 0.005 and sd <= 0.045:
        return "strong"
    if abs(slope) <= 0.010 and sd <= 0.080:
        return "moderate"
    return "weak"


def detect_onset(abnormal, pre_end, sigma_pre):
    """First post-pre-period year the abnormal premium sustainably breaks out."""
    threshold = max(2 * sigma_pre, 0.03)
    for y in range(pre_end + 1, YEAR_MAX + 1):
        v = abnormal.get(y)
        if v is None or v != v or v <= threshold:
            continue
        window = [abnormal.get(yy) for yy in range(y, y + 3)]
        window = [w for w in window if w is not None and w == w]
        if window and sum(window) / len(window) > threshold:
            return y
    return None


# --- per treated area -----------------------------------------------------
records = []
print(f"\n{'event':<14} {'outcode':<6} {'area':<14} {'trends':<9} "
      f"{'onset':>6} {'lag':>5} {'peak%':>7} {'decay%':>8}")
for event, t_oc, t_name, t_lat, t_lng in treated:
    cfg = EVENTS[event]
    pre0, pre1 = cfg["pre_period"]
    opening = cfg["opening"]

    matched, treated_pre = match_controls(t_lat, t_lng, pre0, pre1)
    control_mean = price[matched].mean(axis=1)
    ratio = price[t_oc] / control_mean

    pre = ratio.loc[pre0:pre1]
    slope = float(np.polyfit(pre.index.astype(float), pre.values, 1)[0])
    sigma_pre = float(pre.std())
    trends = trend_quality(slope, sigma_pre)
    baseline = float(pre.mean())

    abnormal = (ratio - baseline).dropna()
    onset = detect_onset(abnormal, pre1, sigma_pre)
    post = abnormal.loc[pre1 + 1:]
    peak_mag = float(post.max())
    peak_year = int(post.idxmax())
    current = float(abnormal.get(YEAR_MAX, float("nan")))
    decay = peak_mag - current
    lag_to_opening = (opening - onset) if onset else None

    records.append({
        "event": event, "outcode": t_oc, "name": t_name,
        "lat": t_lat, "lng": t_lng,
        "opening": opening, "scheme_year": cfg["scheme_year"],
        "matched_controls": matched,
        "parallel_trends": trends,
        "baseline_ratio": round(baseline, 4),
        "onset_year": onset,
        "lag_to_opening": lag_to_opening,
        "lag_after_scheme": (onset - cfg["scheme_year"]) if onset else None,
        "peak_magnitude": round(peak_mag, 4),
        "peak_year": peak_year,
        "current_abnormal": round(current, 4),
        "decay": round(decay, 4),
        "abnormal_series": [[int(y), round(float(v), 4)]
                            for y, v in abnormal.items()],
    })
    print(f"{event:<14} {t_oc:<6} {t_name:<14} {trends:<9} "
          f"{str(onset):>6} {str(lag_to_opening):>5} "
          f"{peak_mag * 100:>+7.1f} {decay * 100:>+8.1f}")

# --- aggregate ------------------------------------------------------------
def stats(values):
    v = [x for x in values if x is not None]
    if not v:
        return None
    return {"n": len(v), "mean": round(float(np.mean(v)), 2),
            "min": min(v), "max": max(v), "std": round(float(np.std(v)), 2)}


usable = [r for r in records if r["onset_year"] and r["parallel_trends"] != "weak"]
el = [r for r in records if r["event"] == "Elizabeth Line"]
aggregate = {
    "lag_to_opening_all": stats([r["lag_to_opening"] for r in records]),
    "lag_to_opening_usable": stats([r["lag_to_opening"] for r in usable]),
    "lag_to_opening_elizabeth": stats([r["lag_to_opening"] for r in el]),
    "peak_magnitude_all": stats([r["peak_magnitude"] for r in records]),
    "decay_all": stats([r["decay"] for r in records]),
    "n_treated": len(records),
    "n_usable": len(usable),
}

OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
OUT_JSON.write_text(json.dumps({
    "meta": {
        "generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "title": "Milestone 2 — transport lag model",
        "method": ("Matched-control difference-in-differences per treated area; "
                   "onset = first sustained abnormal-premium breakout. Thin "
                   "sample, mostly one event — a first measurement."),
        "events": {k: {"opening": v["opening"], "scheme_year": v["scheme_year"]}
                   for k, v in EVENTS.items()},
    },
    "areas": records,
    "aggregate": aggregate,
}, indent=2))

la = aggregate["lag_to_opening_all"]
print(f"\nLag to opening (all {la['n']}): mean {la['mean']}y, "
      f"range {la['min']}-{la['max']}y, std {la['std']}y")
lu = aggregate["lag_to_opening_usable"]
if lu:
    print(f"Lag to opening (usable {lu['n']}): mean {lu['mean']}y, "
          f"range {lu['min']}-{lu['max']}y")
pk = aggregate["peak_magnitude_all"]
print(f"Peak premium: mean {pk['mean'] * 100:+.1f}%, "
      f"range {pk['min'] * 100:+.1f}% to {pk['max'] * 100:+.1f}%")
print(f"Wrote {OUT_JSON.relative_to(ROOT)}")

# --- chart ----------------------------------------------------------------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6.2),
                               gridspec_kw={"width_ratios": [1.7, 1]})
fig.suptitle("Milestone 2 — when transport upgrades get priced in",
             fontsize=15, fontweight="bold")

el_colours = ["#c1121f", "#e8542f", "#f3893d", "#d4a017", "#9a3b1b", "#e0617a"]
ell_colours = ["#1d5a8a", "#3b8fb5"]
ei, li = 0, 0
for r in records:
    xs = [y - r["opening"] for y, _ in r["abnormal_series"]]
    ys = [v * 100 for _, v in r["abnormal_series"]]
    if r["event"] == "Elizabeth Line":
        c = el_colours[ei]; ei += 1
    else:
        c = ell_colours[li]; li += 1
    style = "-" if r["parallel_trends"] != "weak" else ":"
    ax1.plot(xs, ys, style, color=c, lw=2, label=f"{r['name']} ({r['outcode']})")
    if r["onset_year"]:
        ox = r["onset_year"] - r["opening"]
        oy = dict(r["abnormal_series"]).get(r["onset_year"], 0) * 100
        ax1.plot(ox, oy, "o", color=c, ms=7, mec="white", mew=1.3)
ax1.axvline(0, color="black", lw=1.2, alpha=0.6)
ax1.text(0.3, ax1.get_ylim()[1] * 0.96, "opening", fontsize=9, alpha=0.7)
ax1.axhline(0, color="grey", lw=0.8, alpha=0.5)
ax1.set_xlabel("Years relative to opening")
ax1.set_ylabel("Abnormal premium vs matched controls (%)")
ax1.legend(fontsize=8, loc="upper left")
ax1.grid(alpha=0.25)
ax1.set_title("Each dot is the detected price-step onset", fontsize=10)

lagged = [r for r in records if r["lag_to_opening"] is not None]
lagged.sort(key=lambda r: r["lag_to_opening"])
ypos = range(len(lagged))
for i, r in enumerate(lagged):
    c = "#c1121f" if r["event"] == "Elizabeth Line" else "#1d5a8a"
    ax2.plot([0, r["lag_to_opening"]], [i, i], color=c, lw=2, alpha=0.5)
    ax2.plot(r["lag_to_opening"], i, "o", color=c, ms=9)
if la:
    ax2.axvline(la["mean"], color="black", ls="--", lw=1.2,
                label=f"mean {la['mean']}y")
ax2.set_yticks(list(ypos))
ax2.set_yticklabels([f"{r['name']}" for r in lagged], fontsize=9)
ax2.set_xlabel("Years before opening the step began")
ax2.set_title("Lag distribution", fontsize=10)
ax2.legend(fontsize=9)
ax2.grid(alpha=0.25, axis="x")
ax2.invert_xaxis()

fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig(OUT_CHART, dpi=150)
print(f"Wrote {OUT_CHART.relative_to(ROOT)}")
