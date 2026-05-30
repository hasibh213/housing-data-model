#!/usr/bin/env python3
"""
build_v5_model.py — V5-8 (data/v5_predictions.parquet).

Refits V4 with the new V5 enrichment features:
  V5-2: voa_share_high_efgh + voa_median_band_idx (Council Tax bands)
  V5-3a: imd_score, income_score, employment_score, crime_score
  V5-3b: share_owner_occupier, share_private_rent
  V5-3c: total_annual_income_mean_gbp
  V5-5: airbnb_share_entire_home + airbnb_listings_per_1k

Parallel artifact (does not overwrite V4 production). Compares CV MAPE
delta vs production V4 to measure whether the new features improve
prediction.
"""
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_v4_model as v4m
import build_v2_model as v2m

ROOT = Path(__file__).resolve().parent.parent
VOA = ROOT / "data" / "voa_council_tax_by_outcode.csv"
IMD = ROOT / "data" / "imd_by_outcode.csv"
TENURE = ROOT / "data" / "census_tenure_by_outcode.csv"
INCOME = ROOT / "data" / "income_by_outcode.csv"
AIRBNB = ROOT / "data" / "airbnb_by_outcode.csv"
YOUNG = ROOT / "data" / "young_share_by_outcode.csv"
PM25 = ROOT / "data" / "pm25_by_outcode.csv"
OUT_PRED = ROOT / "data" / "v5_predictions.parquet"
OUT_METRICS = ROOT / "analysis" / "v5_model_metrics.json"
OUT_DIAG = ROOT / "analysis" / "v5_feature_diagnostic.json"
PROD_METRICS = ROOT / "analysis" / "v4_model_metrics.json"


ORIG_V4_NUM_FEATURES = list(v4m.V4_NUM_FEATURES)
ORIG_LOADER = v4m.load_v4_outcode_features
ORIG_V2_TXNS_PATH = v2m.M25_TXNS

# V5-1 EPC re-matched parquet (28.7% match vs V2-1's 25.4%)
V5_TXNS_PATH = ROOT / "data" / "m25_transactions_epc_v2.parquet"

# V5 features added on top of V4's 4 base features
V5_ADDED_FEATURES = [
    "v5_voa_share_high_efgh",
    "v5_voa_median_band_idx",
    "v5_imd_score",
    "v5_income_score",
    "v5_employment_score",
    "v5_share_owner_occupier",
    "v5_share_private_rent",
    "v5_household_income_gbp",
    "v5_airbnb_share_entire_home",
    "v5_airbnb_listings_per_1k_households",
    "v5_young_share",  # was conditional in V4-22, fold in now
    "v5_pm25_ugm3",    # V5-7a air quality
]


def load_v5_features():
    """Extend V4 features with the V5 enrichment set."""
    feats = ORIG_LOADER()

    # V5-2: VOA
    if VOA.exists():
        for r in csv.DictReader(VOA.open()):
            oc = r["outcode"]
            try:
                feats.setdefault(oc, {})["v5_voa_share_high_efgh"] = float(r["share_high_efgh"])
                if r.get("median_band_idx"):
                    feats[oc]["v5_voa_median_band_idx"] = float(r["median_band_idx"])
            except (KeyError, ValueError):
                pass

    # V5-3a: IMD
    if IMD.exists():
        for r in csv.DictReader(IMD.open()):
            oc = r["outcode"]
            for src, dst in (("imd_score", "v5_imd_score"),
                             ("income_score", "v5_income_score"),
                             ("employment_score", "v5_employment_score")):
                try:
                    if r.get(src):
                        feats.setdefault(oc, {})[dst] = float(r[src])
                except (ValueError, TypeError):
                    pass

    # V5-3b: Tenure (Census 2021)
    tenure_household_counts = {}
    if TENURE.exists():
        for r in csv.DictReader(TENURE.open()):
            oc = r["outcode"]
            try:
                if r.get("share_owner_occupier"):
                    feats.setdefault(oc, {})["v5_share_owner_occupier"] = float(r["share_owner_occupier"])
                if r.get("share_private_rent"):
                    feats.setdefault(oc, {})["v5_share_private_rent"] = float(r["share_private_rent"])
                if r.get("total_households"):
                    tenure_household_counts[oc] = int(r["total_households"])
            except (ValueError, TypeError):
                pass

    # V5-3c: Household income
    if INCOME.exists():
        for r in csv.DictReader(INCOME.open()):
            oc = r["outcode"]
            try:
                if r.get("total_annual_income_mean_gbp"):
                    feats.setdefault(oc, {})["v5_household_income_gbp"] = float(r["total_annual_income_mean_gbp"])
            except (ValueError, TypeError):
                pass

    # V5-5: Airbnb
    if AIRBNB.exists():
        for r in csv.DictReader(AIRBNB.open()):
            oc = r["outcode"]
            try:
                if r.get("share_entire_home"):
                    feats.setdefault(oc, {})["v5_airbnb_share_entire_home"] = float(r["share_entire_home"])
                # listings per 1k households
                if r.get("n_listings") and oc in tenure_household_counts and tenure_household_counts[oc] > 0:
                    feats[oc]["v5_airbnb_listings_per_1k_households"] = (
                        float(r["n_listings"]) * 1000.0 / tenure_household_counts[oc]
                    )
            except (ValueError, TypeError):
                pass

    # V5-extra: young share (Census 2021 TS007A from V4-19, was in V4-22 parallel)
    if YOUNG.exists():
        for r in csv.DictReader(YOUNG.open()):
            oc = r["outcode"]
            try:
                if r.get("share_20_34"):
                    feats.setdefault(oc, {})["v5_young_share"] = float(r["share_20_34"])
            except (KeyError, ValueError):
                pass

    # V5-7a: PM2.5 air quality
    if PM25.exists():
        for r in csv.DictReader(PM25.open()):
            oc = r["outcode"]
            try:
                if r.get("pm25_2023_ugm3"):
                    feats.setdefault(oc, {})["v5_pm25_ugm3"] = float(r["pm25_2023_ugm3"])
            except (KeyError, ValueError):
                pass

    return feats


def main():
    t0 = time.time()
    print("=" * 70)
    print("V5-8 — V4 refit with V5 enrichment features (VOA+IMD+Tenure+Income+Airbnb+Young)")
    print("=" * 70)

    # Monkey-patch v4m + v2m to use V5-1 EPC parquet
    v4m.V4_NUM_FEATURES = ORIG_V4_NUM_FEATURES + V5_ADDED_FEATURES
    v4m.load_v4_outcode_features = load_v5_features
    v4m.OUT_PREDICTIONS = OUT_PRED
    v4m.OUT_METRICS = OUT_METRICS
    if V5_TXNS_PATH.exists():
        v2m.M25_TXNS = V5_TXNS_PATH
        print(f"\nUsing V5-1 EPC parquet: {V5_TXNS_PATH.name}")
    else:
        print(f"\nWARN: {V5_TXNS_PATH} missing — using V2-1 baseline")
    print(f"\nFeatures: {len(v4m.V4_NUM_FEATURES)} num features ({len(ORIG_V4_NUM_FEATURES)} V4 + {len(V5_ADDED_FEATURES)} V5)")
    print(f"  V5 additions: {V5_ADDED_FEATURES}")

    v4m.main()

    # Diagnostic
    if not PROD_METRICS.exists():
        print(f"  Production V4 metrics not at {PROD_METRICS}; cannot compare.")
        return
    prod = json.loads(PROD_METRICS.read_text())
    new = json.loads(OUT_METRICS.read_text())

    prod_med = prod.get("summary", {}).get("median_ape_median")
    new_med = new.get("summary", {}).get("median_ape_median")
    prod_min = prod.get("summary", {}).get("median_ape_min")
    new_min = new.get("summary", {}).get("median_ape_min")
    prod_max = prod.get("summary", {}).get("median_ape_max")
    new_max = new.get("summary", {}).get("median_ape_max")

    delta_med = (new_med - prod_med) * 100 if new_med and prod_med else None

    print("\n" + "=" * 70)
    print("V5 vs V4 production diagnostic")
    print("=" * 70)
    print(f"\n               PROD V4 (4 feats)   V5 ({len(v4m.V4_NUM_FEATURES)-len(v2m.NUM_FEATURES)} feats)   Δ")
    print(f"  median APE   {prod_med:.4f}             {new_med:.4f}            {(new_med-prod_med):+.4f}")
    print(f"  min    APE   {prod_min:.4f}             {new_min:.4f}            {(new_min-prod_min):+.4f}")
    print(f"  max    APE   {prod_max:.4f}             {new_max:.4f}            {(new_max-prod_max):+.4f}")
    print()
    if delta_med is not None:
        if delta_med <= -0.5:
            print(f"  *** V5 IMPROVES V4 by {-delta_med:.2f}pp ***")
            decision = "merge_recommended"
        elif delta_med < 0:
            print(f"  V5 slightly improves V4 by {-delta_med:.2f}pp — below merge bar")
            decision = "do_not_merge_marginal"
        else:
            print(f"  V5 WORSENS V4 by {delta_med:.2f}pp")
            decision = "do_not_merge_worse"
    else:
        decision = "insufficient_data"

    diag = {
        "schema_version": 1,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "method": ("V5-8: V4 refit with VOA Council Tax + ONS IMD + Census tenure"
                   " + ONS small-area income + InsideAirbnb + Census young share"),
        "production_v4_features": ORIG_V4_NUM_FEATURES,
        "v5_added_features": V5_ADDED_FEATURES,
        "v4_metrics": {"median_ape_min": prod_min, "median_ape_median": prod_med, "median_ape_max": prod_max},
        "v5_metrics": {"median_ape_min": new_min, "median_ape_median": new_med, "median_ape_max": new_max},
        "delta_median_ape_pp": float(delta_med) if delta_med is not None else None,
        "decision": decision,
    }
    OUT_DIAG.parent.mkdir(parents=True, exist_ok=True)
    OUT_DIAG.write_text(json.dumps(diag, indent=2, default=float) + "\n")
    print(f"\nWrote {OUT_DIAG.relative_to(ROOT)}")
    print(f"Total V5 runtime: {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
