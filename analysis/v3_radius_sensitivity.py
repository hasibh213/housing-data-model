#!/usr/bin/env python3
"""
v3_radius_sensitivity.py — outside-voice T6 sanity check.

V2's `treated_outcomes` field in events.json was a V1 hand-curated list,
notionally "within 1km of treated stations" but never validated against an
actual haversine cutoff. V2-3's pooled placebo result (+£721/m² treated vs
+£248/m² matched control) sits on top of that definition.

Question: would the V2-3 result survive perturbing the radius from 1km to
500m / 1.5km / 2km?

This script re-runs the V2-3 placebo at each radius. For each radius R,
treated outcodes are derived dynamically: an outcode is treated by event E
if its centroid is within R km of ANY of event E's treated_stations. Then
the same K-nearest-neighbour matching + bootstrap CI pipeline runs.

Output: analysis/v3_radius_sensitivity.json with per-radius numbers and a
pass/fail flag for "V2-3 is bandwidth-stable" (defined as: max ±30% swing
in treated_mean_residual between R=0.5 and R=2.0).

V3-0 critical path: if this script reports bandwidth-fragile, V3 needs to
rethink before V3-1 builds on a fragile foundation.
"""
import json
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PREDICTIONS = ROOT / "data" / "v2_predictions.parquet"
TXNS_EPC = ROOT / "data" / "m25_transactions_epc.parquet"
CENTROIDS = ROOT / "data" / "outcode_centroids.json"
EVENTS = ROOT / "data" / "events.json"
OUT = ROOT / "analysis" / "v3_radius_sensitivity.json"

RADII_KM = [0.5, 1.0, 1.5, 2.0]
K_PLACEBO = 20
BOOTSTRAP_N = 1000
BOOTSTRAP_SEED = 42
BANDWIDTH_STABLE_THRESHOLD = 0.30  # ±30% swing flags bandwidth-fragile


def haversine_km(lat1, lng1, lat2, lng2):
    """Great-circle distance in km. Vectorised over arrays."""
    R = 6371.0088
    lat1, lng1, lat2, lng2 = map(np.radians, [lat1, lng1, lat2, lng2])
    dlat = lat2 - lat1
    dlng = lng2 - lng1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlng / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))


def treated_outcodes_for_radius(events, centroids, radius_km):
    """
    For each event, derive treated outcodes via haversine: outcode is treated
    if its centroid is within `radius_km` of ANY of the event's treated_stations.

    Returns: dict[event_id, set[outcode]].
    """
    treated_per_event = {}
    oc_codes = np.array(list(centroids.keys()))
    oc_lats = np.array([centroids[k]["lat"] for k in oc_codes])
    oc_lngs = np.array([centroids[k]["lng"] for k in oc_codes])

    for ev in events:
        treated = set()
        for st in ev["treated_stations"]:
            d = haversine_km(st["lat"], st["lng"], oc_lats, oc_lngs)
            within = oc_codes[d <= radius_km]
            treated.update(within.tolist())
        treated_per_event[ev["id"]] = treated
    return treated_per_event


def pool_treated(preds, events, treated_per_event):
    """
    Pool treated transactions across events: outcode in event's treated set AND
    year >= event's opening year.

    Returns: DataFrame of treated transactions + set of all treated outcodes.
    """
    treated_mask = pd.Series(False, index=preds.index)
    all_treated_oc = set()
    per_event_n = {}
    for ev in events:
        ocs = treated_per_event[ev["id"]]
        all_treated_oc.update(ocs)
        opening_year = int(ev["dates"]["opening"][:4])
        ev_mask = preds["outcode"].isin(ocs) & (preds["year"] >= opening_year)
        treated_mask = treated_mask | ev_mask
        per_event_n[ev["id"]] = int(ev_mask.sum())
    return preds[treated_mask], all_treated_oc, per_event_n


def matched_placebo_residual(preds, txns, treated_df, treated_outcodes,
                              candidate_outcodes, centroids):
    """
    For each treated outcode, find the K most-similar candidate placebo outcodes
    by z-scored Euclidean distance over 4 axes: baseline_price_log, pct_flat,
    mean_age, epc_match_rate. Pool them as the placebo set.

    treated_df is preds already filtered to (outcode in event treated AND
    year >= opening_year). NaN residuals are dropped within this function.

    Returns: (treated_mean, placebo_mean, placebo_ci_lo, placebo_ci_hi,
              n_treated_txns, n_placebo_txns).
    """
    # ----- per-outcode features for matching -----
    # baseline_price_log: log of mean PPD £ in the outcode (raw, no model)
    # pct_flat: share of property_type == "F"
    # mean_age: mean of EPC construction-age decade
    # epc_match_rate: share of has_epc == True
    g = txns.groupby("outcode")
    # EPC age-band values come in three forms: "England and Wales: 1930-1949",
    # "1930-1949" (no prefix), and integer-year strings ("2015"). Plus garbage
    # (letter codes, far-future years). Map known forms, return NaN for the rest.
    age_band_to_yr = {
        "before 1900": 1880, "1900-1929": 1915, "1930-1949": 1940,
        "1950-1966": 1958, "1967-1975": 1971, "1976-1982": 1979,
        "1983-1990": 1986, "1991-1995": 1993, "1996-2002": 1999,
        "2003-2006": 2004, "2007-2011": 2009, "2007 onwards": 2015,
        "2012 onwards": 2018, "2012-2021": 2016, "2022 onwards": 2023,
    }
    def parse_age(v):
        if pd.isna(v):
            return float("nan")
        s = str(v).strip()
        # Strip prefix
        if s.startswith("England and Wales: "):
            s = s[len("England and Wales: "):]
        # Try mapping
        if s in age_band_to_yr:
            return age_band_to_yr[s]
        # Try integer year
        try:
            y = int(s)
            if 1700 <= y <= 2050:
                return y
        except ValueError:
            pass
        return float("nan")

    feat = pd.DataFrame({
        "pct_flat":         g["property_type"].apply(lambda s: (s == "F").mean()),
        "mean_age":         g["epc_construction_age_band"].apply(
                                lambda s: pd.Series(s.map(parse_age)).mean()),
        "epc_match_rate":   g["has_epc"].apply(lambda s: s.mean()),
    })
    # baseline_price_log from preds (which has price_per_sqm)
    bp = preds.groupby("outcode")["price_per_sqm"].mean().rename("baseline_price_log")
    feat["baseline_price_log"] = np.log(bp + 1)
    feat = feat.dropna()

    # z-score
    mu = feat.mean()
    sigma = feat.std(ddof=0).replace(0, 1.0)
    feat_z = (feat - mu) / sigma

    # For each treated outcode, find K nearest non-treated outcodes
    treated_in = feat_z.index[feat_z.index.isin(treated_outcodes)]
    candidates_in = feat_z.index[feat_z.index.isin(candidate_outcodes)]
    treated_centroid = feat_z.loc[treated_in].mean()

    # K nearest by Euclidean distance from treated_centroid
    diffs = feat_z.loc[candidates_in] - treated_centroid
    dists = np.sqrt((diffs ** 2).sum(axis=1))
    placebo_oc = dists.nsmallest(K_PLACEBO).index.tolist()

    # Treated residuals: from treated_df (already post-opening filtered); drop NaN
    treated_resids = treated_df["residual"].dropna().values

    # Placebo residuals: any year for placebo outcodes (V2-3 design); drop NaN
    placebo_subset = preds[preds["outcode"].isin(placebo_oc)]["residual"].dropna()
    placebo_resids = placebo_subset.values

    if len(treated_resids) == 0 or len(placebo_resids) == 0:
        return float("nan"), float("nan"), float("nan"), float("nan"), 0, 0

    # Cluster-bootstrap on outcodes for the placebo CI
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    # Pre-index placebo residuals by outcode for fast lookup in the loop
    placebo_by_oc = {
        oc: preds[preds["outcode"] == oc]["residual"].dropna().values
        for oc in placebo_oc
    }
    pl_means = []
    for _ in range(BOOTSTRAP_N):
        bs_oc = rng.choice(placebo_oc, size=len(placebo_oc), replace=True)
        bs_resid = np.concatenate([placebo_by_oc[oc] for oc in bs_oc if len(placebo_by_oc[oc])])
        pl_means.append(bs_resid.mean() if len(bs_resid) else np.nan)
    pl_means = np.array(pl_means)
    pl_means = pl_means[~np.isnan(pl_means)]
    return (
        float(treated_resids.mean()),
        float(placebo_resids.mean()),
        float(np.percentile(pl_means, 2.5)),
        float(np.percentile(pl_means, 97.5)),
        int(len(treated_resids)),
        int(len(placebo_resids)),
    )


def main():
    t0 = time.time()
    duckdb.sql("PRAGMA disable_progress_bar")

    preds = duckdb.sql(f"""
        SELECT transaction_id, outcode, year, price_per_sqm, residual
        FROM '{PREDICTIONS}'
    """).df()
    txns = duckdb.sql(f"""
        SELECT outcode, year, property_type, epc_construction_age_band, has_epc
        FROM '{TXNS_EPC}'
    """).df()
    centroids = json.loads(CENTROIDS.read_text())["outcodes"]
    events = json.loads(EVENTS.read_text())["events"]

    print(f"Predictions: {len(preds):,}  Txns: {len(txns):,}  Outcodes: {len(centroids)}  Events: {len(events)}")
    print()

    results = {}
    for R in RADII_KM:
        print(f"=== Radius {R} km ===")
        treated_per_event = treated_outcodes_for_radius(events, centroids, R)
        for evid, ocs in treated_per_event.items():
            print(f"  {evid:30s} -> {len(ocs)} treated outcodes")
        treated_df, all_treated_oc, per_event_n = pool_treated(preds, events, treated_per_event)
        all_oc = set(preds["outcode"].unique())
        candidate_oc = all_oc - all_treated_oc
        print(f"  Pooled treated: {len(treated_df):,} txns / {len(all_treated_oc)} outcodes; candidates: {len(candidate_oc)}")

        tm, pm, ci_lo, ci_hi, n_tx_treat, n_tx_pl = matched_placebo_residual(
            preds, txns, treated_df, all_treated_oc, candidate_oc, centroids)
        results[f"{R}km"] = {
            "radius_km": R,
            "n_treated_outcodes": len(all_treated_oc),
            "n_treated_txns": n_tx_treat,
            "n_placebo_txns": n_tx_pl,
            "treated_mean_residual": round(tm, 1),
            "placebo_mean_residual": round(pm, 1),
            "placebo_ci_95": [round(ci_lo, 1), round(ci_hi, 1)],
        }
        print(f"  treated: +£{tm:.1f}/m²  placebo: +£{pm:.1f}/m²  CI [£{ci_lo:.1f}, £{ci_hi:.1f}]\n")

    # Bandwidth-stability check
    treated_values = [r["treated_mean_residual"] for r in results.values()]
    base_1km = results["1.0km"]["treated_mean_residual"]
    max_swing_pct = max(abs(v - base_1km) / abs(base_1km) for v in treated_values) if base_1km else float("nan")
    bandwidth_stable = max_swing_pct <= BANDWIDTH_STABLE_THRESHOLD

    summary = {
        "schema_version": 1,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "radii_km": RADII_KM,
        "per_radius": results,
        "bandwidth_stable": bool(bandwidth_stable),
        "max_swing_from_1km_pct": round(float(max_swing_pct) * 100, 1),
        "stability_threshold_pct": BANDWIDTH_STABLE_THRESHOLD * 100,
        "verdict": (
            "BANDWIDTH-STABLE: V2-3 result survives radius perturbation; V3 can build on this."
            if bandwidth_stable else
            "BANDWIDTH-FRAGILE: V2-3 result is sensitive to the 1km radius choice. "
            "Either downgrade V2-3 verdict, or use distance-decay weighting in V3."
        ),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nWrote {OUT.relative_to(ROOT)}  ({time.time() - t0:.1f}s)")
    print(f"\n{'='*60}\nVERDICT: {summary['verdict']}\nmax swing from 1km: ±{summary['max_swing_from_1km_pct']}%  (threshold ±{summary['stability_threshold_pct']}%)\n{'='*60}")


if __name__ == "__main__":
    main()
