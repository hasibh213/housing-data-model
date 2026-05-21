#!/usr/bin/env python3
"""
Milestone 1 data pipeline — matched-control difference-in-differences.

Builds web/data.json from HM Land Registry Price Paid Data.

THE CONFOUNDER. A naive comparison of the Crossrail 2 Epsom corridor to a fixed
control set is swamped by the inner/outer London price cycle. Inner outcodes
(Wimbledon) and outer outcodes (Epsom) sit on opposite sides of that cycle, so
any fixed control mismeasures the corridor.

THE FIX. For each corridor outcode, build a control basket from non-Crossrail-2
outcodes matched on (a) distance to central London — the confounder axis — and
(b) pre-2008 price level. Matched controls sit on the same side of the cycle,
so it cancels. Parallel trends are then checked: if a corridor outcode and its
matched controls tracked each other across the pre-period (2000-2012) the
difference-in-differences is valid; if not, the outcode is flagged unmeasurable.

THE MODEL.
    ratio            = corridor outcode median / matched-control mean median
    relative_premium = mean ratio(2022-2024) - mean ratio(2000-2012)
    potential uplift = U   (the headline, corridor-wide)

U is the service-upgrade premium, 0.08 to 0.14, from the Abbey Wood Elizabeth
Line analogue (assignment/). Used raw as an upper bound for Epsom.

WHY potential uplift is NOT "U - relative_premium". The design doc's first cut
subtracted relative_premium from U. That is wrong. Crossrail 2 is unfunded, and
the Abbey Wood finding showed a transport re-rating only fires once a project is
credible. So no Crossrail premium has been priced in anywhere on the corridor.
relative_premium therefore measures non-Crossrail richness (New Malden being a
desirable area), not Crossrail anticipation. It is reported as a separate
entry-price signal, not subtracted from U.

THE READOUT. The cleanest unrealized plays are corridor outcodes that are
measurable (parallel trends hold) AND priced in line with their peers (low
relative_premium) — you get the full Crossrail option without paying an
existing-premium tax.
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
OUT = ROOT / "web" / "data.json"

CENTRE = (51.5074, -0.1278)        # Charing Cross — the conventional centre of London
YEAR_MIN, YEAR_MAX = 2000, 2024
PRE_PERIOD = (2000, 2012)          # before Crossrail 2 became a live scheme
POST_PERIOD = (2022, 2024)         # recent, well after
MATCH_PRICE_YEARS = (2000, 2007)   # pre-treatment price level, used for matching
U_LOW, U_HIGH = 0.08, 0.14         # service-upgrade premium, from Abbey Wood
ASSUMED_OPENING = 2040             # Crossrail 2 is unfunded; explicit placeholder
MATCH_K = 4                        # control-basket size per corridor outcode
PRICED_UP_THRESHOLD = 0.06         # relative_premium above which an outcode is "priced-up"

# Crossrail 2 SW branch: the existing SWR Wimbledon-to-Epsom stations.
CORRIDOR = [
    ("SW19", "Wimbledon", 51.42419, -0.20284),
    ("SW20", "Raynes Park", 51.41093, -0.22781),
    ("KT3", "New Malden / Motspur Park", 51.39965, -0.25766),
    ("KT4", "Worcester Park", 51.37839, -0.24305),
    ("KT17", "Stoneleigh / Ewell", 51.34128, -0.24938),
    ("KT19", "West Ewell", 51.35272, -0.27081),
    ("KT18", "Epsom", 51.31596, -0.26328),
]

# Non-Crossrail-2 outcodes in S/SW London and N Surrey, spanning the corridor's
# distance range. The pool from which matched controls are drawn.
CONTROL_POOL = [
    ("SW16", "Streatham", 51.42127, -0.12925),
    ("CR4", "Mitcham", 51.40439, -0.15914),
    ("SM4", "Morden", 51.39301, -0.19966),
    ("CR0", "Croydon", 51.37324, -0.07794),
    ("SM1", "Sutton", 51.36707, -0.19282),
    ("SM5", "Carshalton", 51.36867, -0.16880),
    ("SM6", "Wallington", 51.36168, -0.14466),
    ("SM2", "Cheam / Belmont", 51.35179, -0.19879),
    ("CR8", "Purley", 51.33183, -0.11440),
    ("SM7", "Banstead", 51.32298, -0.20136),
    ("CR5", "Coulsdon", 51.31098, -0.14132),
    ("KT20", "Tadworth", 51.28649, -0.23113),
    ("CR3", "Caterham", 51.28834, -0.08257),
    ("CR6", "Warlingham", 51.30939, -0.05295),
]

PPD_NAMES = [
    "transaction_id", "price", "date", "postcode", "property_type",
    "old_new", "duration", "paon", "saon", "street", "locality",
    "town", "district", "county", "ppd_category", "record_status",
]


def haversine_km(lat1, lng1, lat2, lng2):
    """Great-circle distance in kilometres."""
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lng2 - lng1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


# --- query ----------------------------------------------------------------
geo = {oc: (lat, lng, name) for oc, name, lat, lng in CORRIDOR + CONTROL_POOL}
all_outcodes = list(geo)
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
raw = duckdb.sql(query).df()
price = raw.pivot(index="year", columns="outcode", values="median_price")

# --- per-outcode characteristics -----------------------------------------
dist = {oc: haversine_km(lat, lng, *CENTRE) for oc, (lat, lng, _) in geo.items()}
pre_price = {oc: float(price[oc].loc[MATCH_PRICE_YEARS[0]:MATCH_PRICE_YEARS[1]].mean())
             for oc in all_outcodes}

pool = [oc for oc, *_ in CONTROL_POOL]
d_vals = np.array([dist[oc] for oc in pool])
p_vals = np.array([pre_price[oc] for oc in pool])
d_mean, d_std = d_vals.mean(), d_vals.std()
p_mean, p_std = p_vals.mean(), p_vals.std()


def z(oc):
    """Standardised (distance-to-centre, pre-2008 price) for matching."""
    return (dist[oc] - d_mean) / d_std, (pre_price[oc] - p_mean) / p_std


def history(oc):
    s = price[oc].dropna()
    return [[int(y), int(v)] for y, v in s.items()]


def quality(slope, sd):
    """Parallel-trends verdict from the pre-period ratio behaviour."""
    if abs(slope) <= 0.004 and sd <= 0.040:
        return "strong"
    if abs(slope) <= 0.009 and sd <= 0.075:
        return "moderate"
    return "weak"


# --- per corridor outcode: match, ratio, diff-in-diff --------------------
corridor_records = []
print(f"\n{'outcode':<6} {'area':<26} {'km':>5} {'matched controls':<22} "
      f"{'slope':>8} {'std':>6} {'trends':<9} {'rel.prem':>9}  play")
for outcode, name, lat, lng in CORRIDOR:
    zd, zp = z(outcode)
    scored = sorted(pool, key=lambda c: math.hypot(z(c)[0] - zd, z(c)[1] - zp))
    matched = scored[:MATCH_K]

    control_mean = price[matched].mean(axis=1)
    ratio = price[outcode] / control_mean

    pre = ratio.loc[PRE_PERIOD[0]:PRE_PERIOD[1]]
    post = ratio.loc[POST_PERIOD[0]:POST_PERIOD[1]]
    slope = float(np.polyfit(pre.index.astype(float), pre.values, 1)[0])
    pre_sd = float(pre.std())
    trends = quality(slope, pre_sd)

    ratio_pre = float(pre.mean())
    ratio_post = float(post.mean())
    relative_premium = ratio_post - ratio_pre   # vs matched peers, not Crossrail

    # The CR2 potential uplift is the full U corridor-wide; see module docstring.
    if trends == "weak":
        play = "unmeasurable"
    elif relative_premium > PRICED_UP_THRESHOLD:
        play = "priced-up"
    else:
        play = "clean"

    corridor_records.append({
        "outcode": outcode, "name": name, "lat": lat, "lng": lng,
        "median_2024": int(price[outcode].get(YEAR_MAX)),
        "dist_to_centre_km": round(dist[outcode], 1),
        "matched_controls": matched,
        "ratio_pre": round(ratio_pre, 4),
        "ratio_post": round(ratio_post, 4),
        "pre_trend_slope": round(slope, 5),
        "pre_trend_std": round(pre_sd, 4),
        "parallel_trends": trends,
        "relative_premium": round(relative_premium, 4),
        "potential_low": U_LOW,
        "potential_high": U_HIGH,
        "play_quality": play,
        "ratio_series": [[int(y), round(float(v), 4)]
                         for y, v in ratio.dropna().items()],
        "price_history": history(outcode),
    })
    print(f"{outcode:<6} {name:<26} {dist[outcode]:>5.1f} "
          f"{','.join(matched):<22} {slope:>+8.4f} {pre_sd:>6.3f} {trends:<9} "
          f"{relative_premium:>+9.3f}  {play}")

# --- control pool ---------------------------------------------------------
control_records = []
for outcode, name, lat, lng in CONTROL_POOL:
    m24 = price[outcode].get(YEAR_MAX)
    control_records.append({
        "outcode": outcode, "name": name, "lat": lat, "lng": lng,
        "dist_to_centre_km": round(dist[outcode], 1),
        "median_2024": int(m24) if m24 == m24 else None,
        "price_history": history(outcode),
    })

# --- emit -----------------------------------------------------------------
out = {
    "meta": {
        "generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "title": "Epsom corridor — unrealized Crossrail 2 uplift",
        "data_source": "HM Land Registry Price Paid Data, existing homes, category A",
        "data_years": [YEAR_MIN, YEAR_MAX],
        "pre_period": list(PRE_PERIOD),
        "post_period": list(POST_PERIOD),
        "assumed_cr2_opening_year": ASSUMED_OPENING,
        "U_low": U_LOW, "U_high": U_HIGH,
        "U_note": ("Potential Crossrail 2 uplift, corridor-wide. Service-upgrade "
                   "premium from the Abbey Wood Elizabeth Line analogue, used raw "
                   "as an upper bound for Epsom. Crossrail 2 is unfunded, so by "
                   "the Abbey Wood finding none of it is priced in yet."),
        "method": ("Matched-control difference-in-differences. Each corridor "
                   "outcode is matched to the 4 non-Crossrail-2 outcodes closest "
                   "in distance-to-centre and pre-2008 price. relative_premium = "
                   "mean ratio(2022-2024) - mean ratio(2000-2012); it measures "
                   "richness vs peers, NOT Crossrail anticipation. Parallel trends "
                   "are checked on the pre-period."),
        "centre_point": "Charing Cross",
        "match_k": MATCH_K,
        "priced_up_threshold": PRICED_UP_THRESHOLD,
        "play_quality_legend": {
            "clean": "On the corridor, measurable, priced in line with peers — "
                     "full Crossrail 2 upside ahead at a fair entry price.",
            "priced-up": "On the corridor, measurable, but already trading above "
                         "matched peers for non-Crossrail reasons.",
            "unmeasurable": "Parallel trends do not hold — price data cannot "
                            "cleanly assess this outcode at M1.",
        },
    },
    "corridor": corridor_records,
    "controls": control_records,
}
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(out, indent=2))

tally = {q: sum(1 for r in corridor_records if r["play_quality"] == q)
         for q in ("clean", "priced-up", "unmeasurable")}
clean = [r["name"] for r in corridor_records if r["play_quality"] == "clean"]
print(f"\nPlay quality: {tally['clean']} clean, {tally['priced-up']} priced-up, "
      f"{tally['unmeasurable']} unmeasurable")
print(f"Cleanest unrealized plays: {', '.join(clean)}")
print(f"Wrote {OUT.relative_to(ROOT)} ({OUT.stat().st_size / 1024:.0f} KB)")
