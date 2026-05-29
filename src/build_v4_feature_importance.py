#!/usr/bin/env python3
"""
build_v4_feature_importance.py — V4-12 (analysis/v4_feature_importance.json).

Quick GBT fit on V2-2's dataset with V4 features added. Reports
permutation-based feature importance to show whether V4 features
(investor_share, jobs_accessibility, ofsted, planning supply, rental
growth) materially improve the hedonic baseline.

If V4 features have high importance → V4-12.1 full spatial-CV refit is
warranted. If low importance → V4 features add little to V2-2's existing
property + EPC + journey-time predictors.

This is a DIAGNOSTIC, not a replacement for the V2-2 model. V2-3 numbers
remain pinned at the V2-2 baseline.

Runtime: ~3-5 min for single-pass fit + permutation importance.
"""
import csv
import json
import sys
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent))

ROOT = Path(__file__).resolve().parent.parent
TXNS = ROOT / "data" / "m25_transactions_epc.parquet"
INVESTOR_SHARE = ROOT / "data" / "investor_share.csv"
JOBS_ACCESS = ROOT / "data" / "jobs_accessibility.csv"
OFSTED = ROOT / "data" / "ofsted_by_outcode.csv"
PLANNING = ROOT / "data" / "planning_per_outcode_year.csv"
RENTAL_GROWTH = ROOT / "data" / "rental_growth_by_la_year.csv"
OUTCODE_TO_LA = ROOT / "data" / "outcode_to_la.csv"
OUT = ROOT / "analysis" / "v4_feature_importance.json"


def load_v4_features():
    """Build {outcode: {feature: value}} from V4 datasets."""
    feats = {}

    # Investor share — use recent 3y mean
    inv_by_oc_year = {}
    with INVESTOR_SHARE.open() as f:
        for r in csv.DictReader(f):
            inv_by_oc_year.setdefault(r["outcode"], {})[int(r["year"])] = float(r["investor_share_pct"])
    for oc, by_y in inv_by_oc_year.items():
        recent_years = sorted(by_y.keys())[-3:]
        if recent_years:
            feats.setdefault(oc, {})["investor_share_recent"] = sum(by_y[y] for y in recent_years) / len(recent_years)

    # Jobs accessibility
    with JOBS_ACCESS.open() as f:
        for r in csv.DictReader(f):
            feats.setdefault(r["outcode"], {})["jobs_accessibility"] = float(r["accessibility_score"])

    # Ofsted mean quality
    with OFSTED.open() as f:
        for r in csv.DictReader(f):
            feats.setdefault(r["outcode"], {})["ofsted_mean_quality"] = float(r["mean_quality_score"])

    # Planning supply per outcode (recent 3y mean)
    plan_by_oc_year = {}
    with PLANNING.open() as f:
        for r in csv.DictReader(f):
            plan_by_oc_year.setdefault(r["outcode"], {})[int(r["year"])] = float(r["per_outcode_estimate"])
    for oc, by_y in plan_by_oc_year.items():
        recent_years = sorted(by_y.keys())[-3:]
        if recent_years:
            feats.setdefault(oc, {})["planning_supply_recent"] = sum(by_y[y] for y in recent_years) / len(recent_years)

    # Rental growth: outcode -> primary_la -> recent 3y mean rental YoY
    oc_to_la = {}
    with OUTCODE_TO_LA.open() as f:
        for r in csv.DictReader(f):
            if r["primary_la"]:
                oc_to_la[r["outcode"]] = r["primary_la"]
    rental_by_la_year = {}
    with RENTAL_GROWTH.open() as f:
        for r in csv.DictReader(f):
            if r["rental_yoy_pct"]:
                rental_by_la_year.setdefault(r["la_name"], {})[int(r["year"])] = float(r["rental_yoy_pct"])
    for oc, la in oc_to_la.items():
        if la in rental_by_la_year:
            recent = sorted(rental_by_la_year[la].keys())[-3:]
            if recent:
                feats.setdefault(oc, {})["rental_growth_recent"] = sum(rental_by_la_year[la][y] for y in recent) / len(recent)

    return feats


def main():
    t0 = time.time()
    print("Loading V2-2 transactions ...")
    # lat/lng not in m25_transactions_epc.parquet — join from outcode_centroids
    import json as _json
    centroids = _json.loads(
        (ROOT / "data" / "outcode_centroids.json").read_text())["outcodes"]
    df = duckdb.sql(f"""
        SELECT outcode, year, price_per_sqm,
               property_type, old_new, duration,
               epc_construction_age_band, epc_current_energy_efficiency,
               epc_median_floor_area
        FROM '{TXNS}'
        WHERE has_epc = TRUE AND price_per_sqm IS NOT NULL
          AND price_per_sqm > 100 AND price_per_sqm < 50000
    """).df()
    df["lat"] = df["outcode"].map(lambda oc: centroids.get(oc, {}).get("lat"))
    df["lng"] = df["outcode"].map(lambda oc: centroids.get(oc, {}).get("lng"))
    df = df.dropna(subset=["lat", "lng"])
    print(f"  {len(df):,} EPC-matched transactions with lat/lng")

    print("Joining V4 features ...")
    v4 = load_v4_features()
    print(f"  V4 features available for {len(v4)} outcodes")
    # Map V4 features onto each row's outcode
    for col in ["investor_share_recent", "jobs_accessibility",
                "ofsted_mean_quality", "planning_supply_recent",
                "rental_growth_recent"]:
        df[col] = df["outcode"].map(lambda oc: v4.get(oc, {}).get(col))
    # Drop rows missing any V4 feature (small subset)
    n_before = len(df)
    df = df.dropna(subset=[
        "jobs_accessibility", "investor_share_recent",
        # ofsted may be missing for many outcodes — impute with median
    ])
    print(f"  {len(df):,} rows after V4 join ({n_before - len(df)} dropped for missing core V4)")

    # Impute Ofsted + planning + rental with median (still useful as features)
    for col in ["ofsted_mean_quality", "planning_supply_recent", "rental_growth_recent"]:
        df[col] = df[col].fillna(df[col].median())

    # Categorical encoding (simple ordinal — HistGBR handles categoricals natively)
    for col in ["property_type", "old_new", "duration",
                "epc_construction_age_band"]:
        df[col] = df[col].astype("category").cat.codes

    # Numeric target
    y = np.log(df["price_per_sqm"].values)

    # Feature matrix
    V2_FEATURES = ["year", "lat", "lng", "epc_current_energy_efficiency",
                   "epc_median_floor_area",
                   "property_type", "old_new", "duration",
                   "epc_construction_age_band"]
    V4_FEATURES = ["investor_share_recent", "jobs_accessibility",
                   "ofsted_mean_quality", "planning_supply_recent",
                   "rental_growth_recent"]
    ALL_FEATURES = V2_FEATURES + V4_FEATURES
    X = df[ALL_FEATURES].values

    print(f"\nFitting HistGBR on {len(df):,} rows × {len(ALL_FEATURES)} features ...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42)
    model = HistGradientBoostingRegressor(
        max_iter=300, max_depth=8, learning_rate=0.05, random_state=42)
    model.fit(X_train, y_train)
    train_score = model.score(X_train, y_train)
    test_score = model.score(X_test, y_test)
    print(f"  R² (train/test): {train_score:.4f} / {test_score:.4f}")

    pred_test = model.predict(X_test)
    ape_test = np.abs(np.exp(pred_test) - np.exp(y_test)) / np.exp(y_test)
    median_ape = float(np.median(ape_test))
    print(f"  Median APE on test set: {median_ape:.4f}")

    # Permutation importance (only on a 30k sample for speed)
    print(f"\nComputing permutation importance on 30k-row sample (5 repeats) ...")
    sample_idx = np.random.RandomState(42).choice(
        len(X_test), size=min(30000, len(X_test)), replace=False)
    imp = permutation_importance(
        model, X_test[sample_idx], y_test[sample_idx],
        n_repeats=5, random_state=42, n_jobs=-1)

    importances = []
    for i, feat in enumerate(ALL_FEATURES):
        importances.append({
            "feature": feat,
            "is_v4": feat in V4_FEATURES,
            "importance_mean": float(imp.importances_mean[i]),
            "importance_std": float(imp.importances_std[i]),
        })
    importances.sort(key=lambda r: -r["importance_mean"])

    print(f"\nRanked feature importances:")
    print(f"{'rank':>4}  {'feature':<35} {'importance':>12} {'std':>10}  V4?")
    for i, imp_r in enumerate(importances, 1):
        tag = "**" if imp_r["is_v4"] else "  "
        print(f"{i:>4}  {imp_r['feature']:<35} "
              f"{imp_r['importance_mean']:>12.5f} {imp_r['importance_std']:>10.5f}  {tag}")

    # Total importance share of V4 features
    v4_imp = sum(r["importance_mean"] for r in importances if r["is_v4"])
    total_imp = sum(r["importance_mean"] for r in importances)
    v4_share = v4_imp / total_imp if total_imp else 0
    print(f"\nV4 feature importance share: {v4_share:.1%}")
    print(f"  (>20% suggests V4-12.1 full spatial-CV refit warranted)")

    summary = {
        "schema_version": 1,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "method": (
            "HistGBR on 80/20 split (NOT full spatial CV — diagnostic only). "
            "Permutation importance on 30k test sample, 5 repeats. "
            "V2-2 baseline numbers in validate.py UNCHANGED."
        ),
        "n_rows_fit": len(df),
        "n_features": len(ALL_FEATURES),
        "train_r2": float(train_score),
        "test_r2": float(test_score),
        "median_test_ape": median_ape,
        "v4_importance_share": float(v4_share),
        "v4_refit_recommended": bool(v4_share > 0.20),
        "feature_importance_ranked": importances,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(summary, indent=2, default=float) + "\n")
    print(f"\nWrote {OUT.relative_to(ROOT)}  ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
