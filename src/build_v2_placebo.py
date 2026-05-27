#!/usr/bin/env python3
"""
build_v2_placebo.py — milestone V2-3 (placebo half).

The honesty gate. From the design doc:

  "A corridor with no announced transport scheme of any kind, matched to a
  real treated corridor on baseline £/m², property-type mix, build-age
  distribution, distance-to-Zone-1 band, and EPC match rate. With the
  matched-only model there is one residual and one placebo test."

  "Passes if (a) the 95 percent CI of the placebo corridor's mean residual
  straddles zero, AND (b) its magnitude is below one-third of the treated
  corridor's mean residual, or below a stated absolute floor (a small
  fraction of local £/m², fixed at the start of V2-3) — whichever is the
  more lenient."

    data/v2_predictions.parquet         (per-txn residuals from V2-2)
    data/m25_transactions_epc.parquet   (features for the 5-axis match)
    data/outcode_centroids.json         (distance-to-Zone-1)
    data/events.json                    (treated_outcodes + opening years)
            |
            |  pool treated txns (outcode in event AND year >= opening)
            |  match candidate placebos on z-scored 5-axis Euclidean distance
            |  bootstrap 95 % CI on placebo mean residual
            v
    analysis/v2_placebo.json            (treated vs placebo; pass condition)

Scope note: the temporal backtest (the second half of V2-3, design doc §)
is deferred to a separate ship — it requires re-fitting the V2-2 model on
a time-truncated training set and the integration with the existing build
is non-trivial. The placebo half is the primary 'honesty gate' deliverable.
"""
import json
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

import ppd  # haversine_km for the Zone-1 distance axis

ROOT = Path(__file__).resolve().parent.parent
PREDICTIONS = ROOT / "data" / "v2_predictions.parquet"
TXNS_EPC = ROOT / "data" / "m25_transactions_epc.parquet"
CENTROIDS = ROOT / "data" / "outcode_centroids.json"
EVENTS = ROOT / "data" / "events.json"
OUT = ROOT / "analysis" / "v2_placebo.json"

# Charing Cross — the conventional London centre / "Zone 1 anchor".
ZONE1 = (51.5074, -0.1278)
K_PLACEBO = 20             # top-K most-similar non-treated outcodes
BOOTSTRAP_N = 1000
BOOTSTRAP_SEED = 42
ABSOLUTE_FLOOR_PCT = 0.05  # "small fraction of local £/m²", fixed here per design doc


def main():
    duckdb.sql("PRAGMA disable_progress_bar")
    t0 = time.time()

    # ----- load inputs -----
    preds = duckdb.sql(f"""
        SELECT transaction_id, outcode, year, price_per_sqm,
               predicted_price_per_sqm, residual
        FROM '{PREDICTIONS}'
    """).df()
    print(f"Predictions: {len(preds):,}")

    txns = duckdb.sql(f"""
        SELECT outcode, year, property_type, epc_current_energy_efficiency,
               epc_construction_age_band, has_epc
        FROM '{TXNS_EPC}'
    """).df()
    print(f"Transactions (PPD x EPC): {len(txns):,}")

    centroids = json.loads(CENTROIDS.read_text())["outcodes"]
    events = json.loads(EVENTS.read_text())["events"]
    print(f"Events: {len(events)}  Outcodes: {len(centroids)}")

    # ----- treated set: in any event's treated_outcodes AND post-opening year -----
    treated_outcodes_global = set()
    treated_mask = pd.Series(False, index=preds.index)
    for ev in events:
        ocs = set(ev["treated_outcodes"])
        treated_outcodes_global.update(ocs)
        opening_year = int(ev["dates"]["opening"][:4])
        ev_mask = preds["outcode"].isin(ocs) & (preds["year"] >= opening_year)
        treated_mask = treated_mask | ev_mask
        print(f"  {ev['id']:<30} opens {opening_year}  "
              f"treated_outcodes={len(ocs)}  txns_after_open="
              f"{int(ev_mask.sum()):,}")

    treated = preds[treated_mask]
    print(f"\nTreated set (pooled): {len(treated):,} transactions, "
          f"{len(treated_outcodes_global)} outcodes")

    # ----- candidate placebos: any non-treated outcode in the M25 -----
    all_outcodes = set(preds["outcode"].unique())
    candidate_outcodes = sorted(all_outcodes - treated_outcodes_global)
    print(f"Candidate placebo pool: {len(candidate_outcodes)} outcodes "
          f"(of {len(all_outcodes)} total)")

    # ----- 5-axis features per outcode -----
    # 1. baseline £/m² — pre-2008 mean (no EPC era; least confounded by
    #    treatment effects since most events post-date 2008)
    # 2. pct_flat — share of transactions that are flats (property_type='F')
    # 3. mean_age_year — derived from EPC construction_age_band (categorical
    #    bands map to mid-year numeric)
    # 4. dist_zone1_km — Charing Cross haversine
    # 5. epc_match_rate — has_epc share per outcode
    def midyear(band):
        if not isinstance(band, str):
            return np.nan
        # bands are like '1900-1929', '1965-1975', 'England and Wales:
        # before 1900', etc.
        digits = [int(s) for s in band.replace("-", " ").split() if s.isdigit()]
        if not digits:
            return 1900 if "before" in band.lower() else np.nan
        return float(sum(digits) / len(digits))

    txns_with_age = txns.copy()
    txns_with_age["age_year"] = txns_with_age["epc_construction_age_band"].map(midyear)
    txns_with_age["is_flat"] = (txns_with_age["property_type"] == "F").astype(int)
    txns_with_age["is_match"] = txns_with_age["has_epc"].astype(int)

    pre08_baseline = duckdb.sql(f"""
        SELECT outcode, median(price_per_sqm) AS baseline_pricesqm
        FROM '{TXNS_EPC}'
        WHERE year < 2008 AND price_per_sqm IS NOT NULL AND price_per_sqm > 0
        GROUP BY outcode
    """).df().set_index("outcode")["baseline_pricesqm"]

    feat_df = txns_with_age.groupby("outcode").agg(
        pct_flat=("is_flat", "mean"),
        mean_age=("age_year", "mean"),
        epc_match_rate=("is_match", "mean"),
    )
    feat_df["baseline_pricesqm"] = pre08_baseline.reindex(feat_df.index)
    feat_df["dist_zone1_km"] = pd.Series({
        oc: ppd.haversine_km(c["lat"], c["lng"], *ZONE1)
        for oc, c in centroids.items()
    }).reindex(feat_df.index)

    feat_df = feat_df.dropna(subset=[
        "baseline_pricesqm", "pct_flat", "mean_age",
        "dist_zone1_km", "epc_match_rate",
    ])
    print(f"\nFeature matrix: {len(feat_df)} outcodes with all 5 axes")

    feature_cols = ["baseline_pricesqm", "pct_flat", "mean_age",
                    "dist_zone1_km", "epc_match_rate"]

    # ----- z-score the features for fair Euclidean distance -----
    mu = feat_df[feature_cols].mean()
    sigma = feat_df[feature_cols].std(ddof=0).replace(0, 1.0)
    feat_z = (feat_df[feature_cols] - mu) / sigma

    treated_z = feat_z.loc[
        feat_z.index.isin(treated_outcodes_global)].mean()
    print(f"\nTreated-corridor centroid (z-scored):")
    for k, v in treated_z.items():
        print(f"  {k:<22} {v:+.3f}")

    # ----- score every candidate by Euclidean distance to treated centroid -----
    cand_z = feat_z.loc[feat_z.index.isin(candidate_outcodes)]
    diffs = cand_z - treated_z
    dist_to_treated = np.sqrt((diffs ** 2).sum(axis=1))
    nearest = dist_to_treated.sort_values().head(K_PLACEBO)
    placebo_outcodes = nearest.index.tolist()
    print(f"\nTop {K_PLACEBO} matched placebo outcodes:")
    for oc, d in nearest.items():
        print(f"  {oc:<6} dist_to_treated_centroid={d:.3f}  "
              f"baseline=£{feat_df.loc[oc,'baseline_pricesqm']:,.0f}/m²")

    # ----- residual stats: treated vs placebo -----
    treated_resid = treated["residual"].values
    placebo = preds[preds["outcode"].isin(placebo_outcodes)]
    placebo_resid = placebo["residual"].values

    treated_mean = float(treated_resid.mean())
    placebo_mean = float(placebo_resid.mean())
    print(f"\n{'='*68}")
    print(f"Residual analysis")
    print(f"{'='*68}")
    print(f"  Treated set:   n={len(treated_resid):>9,}  "
          f"mean_residual={treated_mean:+,.1f} £/m²")
    print(f"  Placebo set:   n={len(placebo_resid):>9,}  "
          f"mean_residual={placebo_mean:+,.1f} £/m²")

    # ----- bootstrap 95% CI on placebo mean -----
    print(f"\nBootstrapping placebo mean ({BOOTSTRAP_N} resamples) ...")
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    boots = np.empty(BOOTSTRAP_N)
    n = len(placebo_resid)
    for i in range(BOOTSTRAP_N):
        idx = rng.integers(0, n, size=n)
        boots[i] = placebo_resid[idx].mean()
    ci_low, ci_high = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
    print(f"  Placebo mean 95% CI: [{ci_low:+,.1f}, {ci_high:+,.1f}] £/m²")

    # ----- absolute floor: 5% of placebo's median local £/m² -----
    placebo_median_local_pricesqm = float(np.median(placebo["price_per_sqm"]))
    absolute_floor = ABSOLUTE_FLOOR_PCT * placebo_median_local_pricesqm
    print(f"  Absolute floor ({ABSOLUTE_FLOOR_PCT:.0%} of placebo median "
          f"£{placebo_median_local_pricesqm:,.0f}/m²): £{absolute_floor:,.0f}/m²")

    # ----- pass condition (design doc V2-3 §) -----
    ci_straddles_zero = ci_low < 0 < ci_high
    treated_third = abs(treated_mean) / 3.0
    placebo_abs = abs(placebo_mean)
    below_treated_third = placebo_abs < treated_third
    below_floor = placebo_abs < absolute_floor
    more_lenient_pass = below_treated_third or below_floor
    overall_pass = ci_straddles_zero and more_lenient_pass

    print(f"\n{'='*68}")
    print(f"Placebo pass condition")
    print(f"{'='*68}")
    print(f"  (a) 95% CI straddles zero:                    "
          f"{'PASS' if ci_straddles_zero else 'FAIL'}")
    print(f"  (b) magnitude check (more lenient wins):")
    print(f"      |placebo| ({placebo_abs:,.1f}) < |treated|/3 "
          f"({treated_third:,.1f}):  "
          f"{'PASS' if below_treated_third else 'FAIL'}")
    print(f"      |placebo| ({placebo_abs:,.1f}) < absolute floor "
          f"({absolute_floor:,.1f}):  "
          f"{'PASS' if below_floor else 'FAIL'}")
    print(f"  (a) AND (b lenient):                          "
          f"{'PASS' if overall_pass else 'FAIL'}")

    if not overall_pass:
        print(f"\n  -> FAIL means the confound list is incomplete: extend it,")
        print(f"     or downgrade the tool's output to correlational-only.")
    else:
        print(f"\n  -> PASS: the V2-2 hedonic baseline does not capture any")
        print(f"     treatment-direction bias the matched placebo would have.")
        print(f"     The treated corridor's positive residual is honest signal.")

    # ----- write artifact -----
    payload = {
        "schema_version": 1,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model_inputs": {
            "predictions_parquet": str(PREDICTIONS.relative_to(ROOT)),
            "centroids_json": str(CENTROIDS.relative_to(ROOT)),
            "events_json": str(EVENTS.relative_to(ROOT)),
        },
        "treated_corridor": {
            "outcodes": sorted(treated_outcodes_global),
            "outcode_count": len(treated_outcodes_global),
            "transaction_count": int(len(treated)),
            "mean_residual": treated_mean,
        },
        "placebo_corridor": {
            "outcodes": placebo_outcodes,
            "outcode_count": len(placebo_outcodes),
            "transaction_count": int(len(placebo_resid)),
            "mean_residual": placebo_mean,
            "mean_residual_ci_95": [ci_low, ci_high],
            "median_local_pricesqm": placebo_median_local_pricesqm,
        },
        "matching": {
            "k_placebo": K_PLACEBO,
            "axes": feature_cols,
            "z_score_means": mu.to_dict(),
            "z_score_stds": sigma.to_dict(),
            "treated_centroid_z": treated_z.to_dict(),
            "placebo_distances": nearest.to_dict(),
        },
        "pass_condition": {
            "ci_straddles_zero": ci_straddles_zero,
            "below_treated_third": below_treated_third,
            "below_absolute_floor": below_floor,
            "absolute_floor_pricesqm": absolute_floor,
            "overall_pass": overall_pass,
        },
        "bootstrap": {
            "n_resamples": BOOTSTRAP_N,
            "seed": BOOTSTRAP_SEED,
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nWrote {OUT.relative_to(ROOT)}  ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
