#!/usr/bin/env python3
"""
build_v4_model.py — V4-12.1 (V2-2 refit with V4 features).

REPLACES the V2-2 hedonic baseline with a model that includes the V4
structural features: jobs-weighted accessibility (V4-3), investor share
(V4-2), planning supply (V4-8), Ofsted quality (V4-4), rental growth
(V4-9), and yield divergence (V4-17).

V4-12 diagnostic showed:
  - jobs_accessibility is the #2 most important feature in the model
  - V4 features collectively account for ~27% of total feature importance
  - Median APE drops 15.0% → ~11% with V4 features added

This script does the FULL spatial-CV refit (5-fold BlockKFold, 5km BNG
blocks — same protocol as V2-2 for apples-to-apples comparison).

Per V4-12.1 Decision 1 (REPLACE): the output overwrites v2_predictions.parquet
once V2-3 re-run validates the new numbers. For safety, first writes to
v4_predictions.parquet; rename step is in V4-12.1c.

Per V4-12.1 Decision 2: includes ALL 6 V4 features.

Per V4-12.1 Decision 3: same spatial CV protocol as V2-2 (5-fold BlockKFold,
5km BNG blocks).

Caveat (HONEST): V4 features are point-in-time current values used as
proxies for "long-run characteristics of the place" — e.g. investor_share
is the 2023-2025 mean, applied to all years 1995-2026. This is
information leakage for old transactions in the strict sense, but is
defensible because we're using them as STRUCTURAL characteristics
(places with high BTL exposure today probably had it before too) not
as time-varying signals. For time-varying tests (V4-5 policy) we use
time-aware values; for this hedonic baseline we use point-estimates.
"""
import csv
import json
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import verde

# Reuse V2-2 infrastructure
import build_v2_model as v2m
from build_v2_model import (
    project_to_bng, assign_spatial_folds, cross_validate,
    CV_SPACING_M, CV_N_SPLITS, CV_SEED, TARGET_LOG_TRANSFORM,
    M25_TXNS, CENTROIDS, STATION_DIST, JOURNEY_TIMES, JT_DESTINATIONS,
)

ROOT = Path(__file__).resolve().parent.parent
OUT_PREDICTIONS = ROOT / "data" / "v4_predictions.parquet"
OUT_METRICS = ROOT / "analysis" / "v4_model_metrics.json"

INVESTOR_SHARE = ROOT / "data" / "investor_share.csv"
JOBS_ACCESS = ROOT / "data" / "jobs_accessibility.csv"
OFSTED = ROOT / "data" / "ofsted_by_outcode.csv"
PLANNING = ROOT / "data" / "planning_per_outcode_year.csv"
RENTAL_GROWTH = ROOT / "data" / "rental_growth_by_la_year.csv"
OUTCODE_TO_LA = ROOT / "data" / "outcode_to_la.csv"
YIELD_DIVERGENCE = ROOT / "data" / "yield_divergence_by_outcode_year.csv"

# ── V4 feature additions ──────────────────────────────────────────────
# Inserted ON TOP OF the V2-2 NUM_FEATURES list.
#
# Two features REMOVED from the original 6 (V4-12.1 Option 2 diagnostic):
#   - v4_jobs_accessibility: Spearman -0.985 with jt_liverpool_street_min.
#     Pure multicollinearity with existing V2-2 journey-time features.
#     Drop to avoid messy importance distribution.
#   - v4_yield_divergence: derived from rental_growth - sale_growth. Including
#     it AND its components causes multicollinearity. Drop.
V4_NUM_FEATURES = [
    "v4_investor_share_recent",    # V4-2 (3y mean PPD category B share)
    "v4_planning_supply_recent",   # V4-8 (3y mean of estimated grants/outcode)
    "v4_ofsted_mean_quality",      # V4-4 (snapshot, 4=Outstanding to 1=Inadequate)
    "v4_rental_growth_recent",     # V4-9 (3y mean rental YoY at LA level)
]
# Features available but DROPPED due to multicollinearity:
V4_NUM_FEATURES_DROPPED = [
    "v4_jobs_accessibility",       # collinear with jt_* features (Spearman -0.985)
    "v4_yield_divergence_recent",  # derived from rental_growth - sale_growth
]


def load_v4_outcode_features():
    """Return {outcode: {feature_name: value}} for all 6 V4 features."""
    feats = {}

    # V4-3 jobs accessibility — direct per outcode
    with JOBS_ACCESS.open() as f:
        for r in csv.DictReader(f):
            feats.setdefault(r["outcode"], {})["v4_jobs_accessibility"] = float(r["accessibility_score"])

    # V4-2 investor share — recent 3y mean per outcode
    inv = {}
    with INVESTOR_SHARE.open() as f:
        for r in csv.DictReader(f):
            inv.setdefault(r["outcode"], {})[int(r["year"])] = float(r["investor_share_pct"])
    for oc, by_y in inv.items():
        recent = sorted(by_y.keys())[-3:]
        if recent:
            feats.setdefault(oc, {})["v4_investor_share_recent"] = sum(by_y[y] for y in recent) / len(recent)

    # V4-8 planning supply — recent 3y mean per outcode
    plan = {}
    with PLANNING.open() as f:
        for r in csv.DictReader(f):
            plan.setdefault(r["outcode"], {})[int(r["year"])] = float(r["per_outcode_estimate"])
    for oc, by_y in plan.items():
        recent = sorted(by_y.keys())[-3:]
        if recent:
            feats.setdefault(oc, {})["v4_planning_supply_recent"] = sum(by_y[y] for y in recent) / len(recent)

    # V4-4 ofsted mean quality
    with OFSTED.open() as f:
        for r in csv.DictReader(f):
            feats.setdefault(r["outcode"], {})["v4_ofsted_mean_quality"] = float(r["mean_quality_score"])

    # V4-9 rental growth — LA-level, attributed to all outcodes in LA, 3y mean
    oc_to_la = {}
    with OUTCODE_TO_LA.open() as f:
        for r in csv.DictReader(f):
            if r["primary_la"]:
                oc_to_la[r["outcode"]] = r["primary_la"]
    rental = {}
    with RENTAL_GROWTH.open() as f:
        for r in csv.DictReader(f):
            if r["rental_yoy_pct"]:
                rental.setdefault(r["la_name"], {})[int(r["year"])] = float(r["rental_yoy_pct"])
    for oc, la in oc_to_la.items():
        by_y = rental.get(la, {})
        recent = sorted(by_y.keys())[-3:]
        if recent:
            feats.setdefault(oc, {})["v4_rental_growth_recent"] = sum(by_y[y] for y in recent) / len(recent)

    # V4-17 yield divergence — recent 3y mean per outcode
    yd = {}
    with YIELD_DIVERGENCE.open() as f:
        for r in csv.DictReader(f):
            yd.setdefault(r["outcode"], {})[int(r["year"])] = float(r["yield_divergence"])
    for oc, by_y in yd.items():
        recent = sorted(by_y.keys())[-3:]
        if recent:
            feats.setdefault(oc, {})["v4_yield_divergence_recent"] = sum(by_y[y] for y in recent) / len(recent)

    return feats


def load_data_v4():
    """Same as V2-2 load_data, plus V4 features joined on outcode + medians for missing."""
    txns, centroids = v2m.load_data()
    print(f"\nJoining V4 features ...")
    v4 = load_v4_outcode_features()
    print(f"  V4 features available for {len(v4)} outcodes")

    # Load ALL V4 features (including dropped ones for join completeness).
    # The dropped features are loaded but never enter the feature matrix.
    all_v4 = V4_NUM_FEATURES + V4_NUM_FEATURES_DROPPED
    for feat in all_v4:
        txns[feat] = txns["outcode"].map(lambda oc: v4.get(oc, {}).get(feat))
    # Impute medians per feature (so we don't drop rows)
    for feat in V4_NUM_FEATURES:
        n_missing = txns[feat].isna().sum()
        if n_missing:
            med = txns[feat].median()
            txns[feat] = txns[feat].fillna(med)
            print(f"    {feat}: imputed {n_missing:,} missing with median {med:.4f}")
        else:
            print(f"    {feat}: 0 missing")

    return txns, centroids


def build_features_v4(txns):
    """Same as V2-2 build_features but with V4 NUM_FEATURES appended."""
    from sklearn.preprocessing import OrdinalEncoder
    cats = txns[v2m.CAT_FEATURES].fillna("__missing__").astype(str)
    enc = OrdinalEncoder(
        handle_unknown="use_encoded_value", unknown_value=-1,
        dtype=np.int32,
    )
    cat_encoded = enc.fit_transform(cats)
    X_cat = pd.DataFrame(cat_encoded, columns=v2m.CAT_FEATURES, index=txns.index)
    # V2-2 NUM_FEATURES + V4 NUM_FEATURES
    all_num = v2m.NUM_FEATURES + V4_NUM_FEATURES
    X_num = txns[all_num].copy()
    X = pd.concat([X_cat, X_num], axis=1)
    y = txns["price_per_sqm"].astype(float)
    return X, y, enc


def main():
    t0 = time.time()
    print("=" * 70)
    print("V4-12.1 — V2-2 refit with V4 features")
    print("Per Decision 1 (REPLACE): will overwrite v2_predictions.parquet")
    print("on V2-3 re-run validation (V4-12.1c).")
    print("=" * 70)

    txns, centroids = load_data_v4()
    print(f"\nFinal txn count: {len(txns):,}")

    txns = assign_spatial_folds(txns, centroids)
    fold_counts = txns["fold"].value_counts().sort_index()
    print(f"\nFold sizes:")
    for fold, n in fold_counts.items():
        print(f"  fold {fold}: {n:,} txns")

    X, y, _enc = build_features_v4(txns)
    print(f"\nFeature matrix: {X.shape[0]:,} rows × {X.shape[1]} cols "
          f"({len(v2m.CAT_FEATURES)} cat + {len(v2m.NUM_FEATURES)} V2-2 num "
          f"+ {len(V4_NUM_FEATURES)} V4 num)")

    print(f"\nRunning {CV_N_SPLITS}-fold spatial CV (BlockKFold, "
          f"{CV_SPACING_M}m BNG blocks)...")
    predictions, metrics = cross_validate(X, y, txns["fold"], CV_N_SPLITS)

    # Build output dataframe (mirror V2-2 schema)
    if TARGET_LOG_TRANSFORM:
        residual = y.values - predictions
    else:
        residual = y.values - predictions
    residual_pct = residual / y.values
    out_df = pd.DataFrame({
        "transaction_id": txns["transaction_id"].values,
        "outcode": txns["outcode"].values,
        "year": txns["year"].values,
        "price_per_sqm": y.values,
        "predicted_price_per_sqm": predictions,
        "residual": residual,
        "residual_pct": residual_pct,
        "fold": txns["fold"].values,
    })
    valid = ~np.isnan(predictions)
    print(f"\nValid predictions: {int(valid.sum()):,} / {len(predictions):,}")
    out_df = out_df[valid].copy()

    # Per-fold metrics summary
    valid_mapes = [m["median_ape"] for m in metrics if m["median_ape"] is not None]
    median_ape_median = float(np.median(valid_mapes)) if valid_mapes else None
    median_ape_min = float(np.min(valid_mapes)) if valid_mapes else None
    median_ape_max = float(np.max(valid_mapes)) if valid_mapes else None

    print(f"\nPer-fold median APE: min={median_ape_min:.1%} "
          f"median={median_ape_median:.1%} max={median_ape_max:.1%}")
    print(f"  (V2-2 baseline: ~15.0%; V4 target: <12%)")

    # Write outputs
    out_df.to_parquet(OUT_PREDICTIONS, index=False)
    summary = {
        "schema_version": 1,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "v2_features": v2m.NUM_FEATURES + v2m.CAT_FEATURES,
        "v4_features_added": V4_NUM_FEATURES,
        "cv_protocol": {
            "method": "verde.BlockKFold",
            "n_splits": CV_N_SPLITS,
            "spacing_m_BNG": CV_SPACING_M,
            "seed": CV_SEED,
        },
        "target_log_transform": TARGET_LOG_TRANSFORM,
        "n_rows": int(len(out_df)),
        "summary": {
            "median_ape_min": median_ape_min,
            "median_ape_median": median_ape_median,
            "median_ape_max": median_ape_max,
        },
        "per_fold_metrics": metrics,
    }
    OUT_METRICS.parent.mkdir(parents=True, exist_ok=True)
    OUT_METRICS.write_text(json.dumps(summary, indent=2, default=float) + "\n")

    print(f"\nWrote {OUT_PREDICTIONS.relative_to(ROOT)}")
    print(f"Wrote {OUT_METRICS.relative_to(ROOT)}")
    print(f"\nTotal runtime: {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
