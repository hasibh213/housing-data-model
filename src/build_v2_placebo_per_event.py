#!/usr/bin/env python3
"""
build_v2_placebo_per_event.py — Phase A polish following the V2-3 /review.

The original build_v2_placebo.py pools all 8 events into one 'treated' set
and runs a single placebo test against one matched-control pool. That hides
genuine heterogeneity: JLE (opened 1999, 27 years of post-event data) and
Elizabeth Line through-running (opened 2023, < 4 years) are not the same
statistical object. Per-event placebo asks whether the cleaner unit of
analysis (each event has its own treated corridor + its own matched controls)
tells the same story.

For each event in data/events.json:
  1. Treated set: transactions in this event's treated_outcodes after opening.
  2. Candidate placebos: outcodes NOT in ANY event's treated_outcodes (same
     pool as the pooled placebo — keeps the 'no announced transport scheme'
     definition consistent).
  3. Match on the 4-axis feature space (baseline_price_log, pct_flat,
     mean_age, epc_match_rate) — same axes as build_v2_placebo.py.
  4. K=20 nearest placebos to this event's treated centroid.
  5. Cluster bootstrap on outcodes for the placebo CI (~20 effective n,
     not the row count).
  6. Pass condition per event: CI straddles zero AND (b1 OR b2) magnitude
     AND treated direction positive.

Output: analysis/v2_placebo_per_event.json with one record per event +
a meta-summary (how many events pass).

V3-0 T6 refactor (2026-05-28): EventPanel now loaded via src/v3.py
(`v3.EventPanel.load`). The Event dataclass replaces dict access (so
`ev.treated_outcodes` instead of `ev["treated_outcodes"]`). Currently-
pending V3 events (Crossrail 2, Bakerloo southern extension) are
EXCLUDED from V2-3 per-event analysis — they exist only in the V3-2
dashboard. With the exclusion, the V2-3 per-event meta-summary
(3/8 pass overall) is unchanged, as pinned by validate.py.
"""
import json
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

import v3

ROOT = Path(__file__).resolve().parent.parent
PREDICTIONS = ROOT / "data" / "v2_predictions.parquet"
TXNS_EPC = ROOT / "data" / "m25_transactions_epc.parquet"
M25_PARQUET = ROOT / "data" / "m25.parquet"
CENTROIDS = ROOT / "data" / "outcode_centroids.json"
EVENTS = ROOT / "data" / "events.json"
OUT = ROOT / "analysis" / "v2_placebo_per_event.json"

K_PLACEBO_PER_EVENT = 20
BOOTSTRAP_N = 1000
BOOTSTRAP_SEED = 42
ABSOLUTE_FLOOR_PCT = 0.05
# Events with very few treated outcodes give cluster bootstraps with tiny
# effective sample size. We still compute them but flag the limitation.
MIN_TREATED_OUTCODES_FOR_FULL_TEST = 3


def midyear(band):
    if not isinstance(band, str):
        return np.nan
    digits = [int(s) for s in band.replace("-", " ").split() if s.isdigit()]
    if not digits:
        return 1900 if "before" in band.lower() else np.nan
    return float(sum(digits) / len(digits))


def build_outcode_features(txns, centroids):
    """Per-outcode 4-axis feature DataFrame, z-scored for fair Euclidean
    distance. Mirrors build_v2_placebo.py's matching feature space exactly
    (same axes, same source data) so the per-event matching is the same
    semantic match as the pooled version, just with one event at a time."""
    duckdb.sql("PRAGMA disable_progress_bar")
    txns = txns.copy()
    txns["age_year"] = txns["epc_construction_age_band"].map(midyear)
    txns["is_flat"] = (txns["property_type"] == "F").astype(int)
    txns["is_match"] = txns["has_epc"].astype(int)

    pre08_baseline = duckdb.sql(f"""
        SELECT outcode,
               ln(median(CAST(price AS DOUBLE))) AS baseline_price_log
        FROM '{M25_PARQUET}'
        WHERE year < 2008 AND price IS NOT NULL AND price > 0
        GROUP BY outcode
    """).df().set_index("outcode")["baseline_price_log"]

    feat_df = txns.groupby("outcode").agg(
        pct_flat=("is_flat", "mean"),
        mean_age=("age_year", "mean"),
        epc_match_rate=("is_match", "mean"),
    )
    feat_df["baseline_price_log"] = pre08_baseline.reindex(feat_df.index)
    feat_df = feat_df.dropna(subset=[
        "baseline_price_log", "pct_flat", "mean_age", "epc_match_rate"])
    feature_cols = ["baseline_price_log", "pct_flat", "mean_age",
                    "epc_match_rate"]

    mu = feat_df[feature_cols].mean()
    sigma = feat_df[feature_cols].std(ddof=0).replace(0, 1.0)
    feat_z = (feat_df[feature_cols] - mu) / sigma
    return feat_df, feat_z, feature_cols, mu, sigma


def cluster_bootstrap_ci(residual_groups, n_resamples, seed):
    """Cluster bootstrap on outcomes — each cluster is a list of residuals
    sharing an outcode. Returns (ci_low, ci_high) as 2.5/97.5 percentiles."""
    rng = np.random.default_rng(seed)
    cluster_keys = list(residual_groups.keys())
    n_clusters = len(cluster_keys)
    if n_clusters == 0:
        return float("nan"), float("nan")
    boots = np.empty(n_resamples)
    for i in range(n_resamples):
        sampled = rng.choice(n_clusters, size=n_clusters, replace=True)
        pooled = np.concatenate([
            residual_groups[cluster_keys[k]] for k in sampled])
        boots[i] = pooled.mean()
    return (float(np.percentile(boots, 2.5)),
            float(np.percentile(boots, 97.5)))


def analyse_event(event, preds, feat_z, all_treated_globally,
                  candidate_pool_outcodes):
    """Run the placebo analysis for one event. Returns a dict with all the
    numbers + the pass condition.

    `event` is a v3.Event dataclass instance (V3-0 T6 refactor).
    """
    ocs = set(event.treated_outcodes)
    opening_year = event.opening_year
    treated_mask = (preds["outcode"].isin(ocs)
                    & (preds["year"] >= opening_year))
    treated = preds[treated_mask]
    treated_resid = treated["residual"].values

    # This event's treated-corridor centroid in z-space — note this is the
    # mean over THIS event's outcodes only, not the global treated pool.
    this_treated_z = feat_z.loc[
        feat_z.index.isin(ocs)].mean()

    # Match: K=20 nearest candidates (outcodes outside ANY event's treated set).
    cand_z = feat_z.loc[feat_z.index.isin(candidate_pool_outcodes)]
    diffs = cand_z - this_treated_z
    dist = np.sqrt((diffs ** 2).sum(axis=1))
    nearest = dist.sort_values().head(K_PLACEBO_PER_EVENT)
    placebo_outcodes = nearest.index.tolist()

    placebo = preds[preds["outcode"].isin(placebo_outcodes)]
    placebo_resid = placebo["residual"].values

    n_treated_outcodes = treated["outcode"].nunique() if len(treated) else 0
    treated_mean = (float(treated_resid.mean())
                    if len(treated_resid) else float("nan"))
    placebo_mean = (float(placebo_resid.mean())
                    if len(placebo_resid) else float("nan"))

    # Cluster bootstrap on PLACEBO outcodes.
    placebo_groups = {oc: grp["residual"].values
                      for oc, grp in placebo.groupby("outcode")}
    ci_low, ci_high = cluster_bootstrap_ci(
        placebo_groups, BOOTSTRAP_N, BOOTSTRAP_SEED)

    placebo_median_local_pricesqm = (
        float(np.median(placebo["price_per_sqm"]))
        if len(placebo) else float("nan"))
    absolute_floor = ABSOLUTE_FLOOR_PCT * placebo_median_local_pricesqm

    # Pass condition (same as pooled placebo).
    ci_straddles_zero = bool(np.isfinite(ci_low) and np.isfinite(ci_high)
                             and ci_low < 0 < ci_high)
    below_treated_third = abs(placebo_mean) < abs(treated_mean) / 3.0
    below_floor = abs(placebo_mean) < absolute_floor
    direction_ok = treated_mean > 0
    overall_pass = (ci_straddles_zero
                    and (below_treated_third or below_floor)
                    and direction_ok)

    # Sample-size flag.
    if n_treated_outcodes < MIN_TREATED_OUTCODES_FOR_FULL_TEST:
        flagged = (f"only {n_treated_outcodes} treated outcode(s) — cluster "
                   f"bootstrap effective n is tiny; treat result as illustrative")
    else:
        flagged = None

    return {
        "id": event.id,
        "name": event.name,
        "kind": event.kind,
        "opening_date": event.opening_date,
        "treated_outcode_count": int(n_treated_outcodes),
        "treated_transaction_count": int(len(treated_resid)),
        "treated_mean_residual": treated_mean,
        "placebo_outcodes": placebo_outcodes,
        "placebo_transaction_count": int(len(placebo_resid)),
        "placebo_mean_residual": placebo_mean,
        "placebo_ci_95_cluster": [ci_low, ci_high],
        "absolute_floor_pricesqm": absolute_floor,
        "pass_condition": {
            "ci_straddles_zero": ci_straddles_zero,
            "below_treated_third": below_treated_third,
            "below_absolute_floor": below_floor,
            "treated_direction_ok": direction_ok,
            "overall_pass": overall_pass,
        },
        "sample_size_caveat": flagged,
    }


def main():
    duckdb.sql("PRAGMA disable_progress_bar")
    t0 = time.time()

    print(f"Loading {PREDICTIONS.name} ...")
    preds = duckdb.sql(f"""
        SELECT transaction_id, outcode, year, price_per_sqm,
               predicted_price_per_sqm, residual
        FROM '{PREDICTIONS}'
    """).df()
    txns = duckdb.sql(f"""
        SELECT outcode, year, property_type, epc_construction_age_band, has_epc
        FROM '{TXNS_EPC}'
    """).df()
    centroids = json.loads(CENTROIDS.read_text())["outcodes"]
    # V3-0 T6: use EventPanel; exclude currently-pending events from V2-3
    # per-event analysis (they're for V3 dashboard only). This preserves the
    # V2-3 result (3/8 pass overall) since the new pending events have
    # opening dates in 2030/2033 with zero post-opening txns.
    panel = v3.EventPanel.load(EVENTS)
    events = [e for e in panel.all() if not e.currently_pending]
    print(f"Predictions: {len(preds):,}  Events: {len(events)} "
          f"(excluding {sum(1 for e in panel.all() if e.currently_pending)} "
          f"currently-pending)")

    # ----- shared feature matrix -----
    print("Building 4-axis feature matrix (z-scored) ...")
    feat_df, feat_z, _feature_cols, _mu, _sigma = build_outcode_features(
        txns, centroids)

    # ----- candidate placebo pool: NOT in ANY event's treated set -----
    all_treated_globally = set()
    for ev in events:
        all_treated_globally.update(ev.treated_outcodes)
    all_outcodes = set(preds["outcode"].unique())
    candidate_pool = sorted(all_outcodes - all_treated_globally)
    print(f"  candidate pool size: {len(candidate_pool)} outcodes "
          f"(of {len(all_outcodes)} total, excludes {len(all_treated_globally)} "
          f"globally-treated)")

    # ----- per-event analysis -----
    print(f"\n{'='*80}")
    print(f"{'event':<35} {'tr_outcodes':>11} {'treated':>12} {'placebo':>12} "
          f"{'CI_low':>10} {'CI_high':>10}  pass?")
    print(f"{'-'*80}")
    results = []
    for ev in events:
        r = analyse_event(ev, preds, feat_z, all_treated_globally,
                          candidate_pool)
        ci_low, ci_high = r["placebo_ci_95_cluster"]
        pass_str = "PASS" if r["pass_condition"]["overall_pass"] else "FAIL"
        flag_str = "  *" if r["sample_size_caveat"] else ""
        print(f"{r['id']:<35} {r['treated_outcode_count']:>11} "
              f"{r['treated_mean_residual']:>+11,.0f}  "
              f"{r['placebo_mean_residual']:>+11,.0f}  "
              f"{ci_low:>+9,.0f}  {ci_high:>+9,.0f}  "
              f"{pass_str}{flag_str}")
        results.append(r)
    print(f"{'='*80}")
    print("  * = small-sample caveat (<3 treated outcodes)")

    # ----- meta summary -----
    n_events = len(results)
    n_pass = sum(1 for r in results if r["pass_condition"]["overall_pass"])
    n_pass_strict = sum(
        1 for r in results
        if r["pass_condition"]["overall_pass"]
        and not r["sample_size_caveat"])
    n_failed_ci = sum(
        1 for r in results
        if not r["pass_condition"]["ci_straddles_zero"])
    n_failed_direction = sum(
        1 for r in results
        if not r["pass_condition"]["treated_direction_ok"])
    print(f"\nMeta-summary:")
    print(f"  events analysed:                       {n_events}")
    print(f"  events passing overall:                {n_pass} / {n_events}")
    print(f"  events passing without sample caveat:  {n_pass_strict} / {n_events}")
    print(f"  events failing CI-straddle:            {n_failed_ci}")
    print(f"  events with wrong-direction treated:   {n_failed_direction}")

    payload = {
        "schema_version": 1,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "matching": {
            "axes": ["baseline_price_log", "pct_flat", "mean_age",
                     "epc_match_rate"],
            "k_placebo_per_event": K_PLACEBO_PER_EVENT,
            "candidate_pool_size": len(candidate_pool),
        },
        "bootstrap": {
            "method": "cluster_outcode",
            "n_resamples": BOOTSTRAP_N,
            "seed": BOOTSTRAP_SEED,
        },
        "absolute_floor_pct_of_local_pricesqm": ABSOLUTE_FLOOR_PCT,
        "meta_summary": {
            "n_events": n_events,
            "n_pass_overall": n_pass,
            "n_pass_without_sample_caveat": n_pass_strict,
            "n_failed_ci": n_failed_ci,
            "n_failed_direction": n_failed_direction,
        },
        "events": results,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nWrote {OUT.relative_to(ROOT)}  ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
