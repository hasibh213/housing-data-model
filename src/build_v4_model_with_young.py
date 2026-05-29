#!/usr/bin/env python3
"""
build_v4_model_with_young.py — V4-22 (parallel V4 refit with young_share).

V4-21 found young_share has weak independent signal in V4 residuals (Spearman
ρ=+0.12, p=0.07; Pearson ρ=+0.16, p=0.02). This script tests whether adding
young_share as a 5th V4 feature improves CV MAPE.

Strategy:
  - Monkeypatch v4m.V4_NUM_FEATURES to include "v4_young_share"
  - Monkeypatch v4m.load_v4_outcode_features to add young_share from
    data/young_share_by_outcode.csv (Census 2021 share of 20-34 year olds)
  - Run v4m.main() but route outputs to parallel filenames so the production
    V4 model (data/v4_predictions.parquet, analysis/v4_model_metrics.json)
    is untouched.

Output:
  data/v4_predictions_with_young.parquet
  analysis/v4_model_metrics_with_young.json
  analysis/v4_young_feature_diagnostic.json (before/after comparison summary)

Decision rule per north-star (accuracy over speed):
  If CV median APE improves by ≥0.5 percentage points → propose merging
    young_share into production V4. Run V4-3 placebo on it before merging.
  If improvement <0.5pp → keep V4 as-is. The signal isn't strong enough
    to justify the added feature and risk of confounding.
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
YOUNG = ROOT / "data" / "young_share_by_outcode.csv"
OUT_PRED = ROOT / "data" / "v4_predictions_with_young.parquet"
OUT_METRICS = ROOT / "analysis" / "v4_model_metrics_with_young.json"
OUT_DIAG = ROOT / "analysis" / "v4_young_feature_diagnostic.json"

PROD_METRICS = ROOT / "analysis" / "v4_model_metrics.json"


# ----- Monkey-patch v4m.V4_NUM_FEATURES + loader -----
ORIG_V4_NUM_FEATURES = list(v4m.V4_NUM_FEATURES)
ORIG_LOADER = v4m.load_v4_outcode_features


def load_v4_features_with_young():
    """v4m.load_v4_outcode_features extended with v4_young_share."""
    feats = ORIG_LOADER()
    if not YOUNG.exists():
        print(f"WARNING: {YOUNG} missing; cannot add young_share")
        return feats
    n_added = 0
    with YOUNG.open() as f:
        for r in csv.DictReader(f):
            try:
                feats.setdefault(r["outcode"], {})["v4_young_share"] = float(r["share_20_34"])
                n_added += 1
            except (KeyError, ValueError):
                continue
    print(f"  added young_share for {n_added} outcodes")
    return feats


def main():
    t0 = time.time()
    print("=" * 70)
    print("V4-22 — V4 refit with young_share added (parallel test)")
    print("=" * 70)

    # Patch v4m
    v4m.V4_NUM_FEATURES = ORIG_V4_NUM_FEATURES + ["v4_young_share"]
    v4m.load_v4_outcode_features = load_v4_features_with_young
    # Redirect outputs to parallel files so we don't overwrite the production V4.
    v4m.OUT_PREDICTIONS = OUT_PRED
    v4m.OUT_METRICS = OUT_METRICS
    print(f"\nFeatures (now {len(v4m.V4_NUM_FEATURES)}): {v4m.V4_NUM_FEATURES}")
    print(f"Outputs (parallel):")
    print(f"  {OUT_PRED.relative_to(ROOT)}")
    print(f"  {OUT_METRICS.relative_to(ROOT)}")

    # Run v4m.main() with patches active
    v4m.main()

    # Compare metrics
    print("\n" + "=" * 70)
    print("V4-22 DIAGNOSTIC: with-young vs production V4")
    print("=" * 70)

    if not PROD_METRICS.exists():
        print(f"  Production V4 metrics not found at {PROD_METRICS}; cannot compare")
        return
    prod = json.loads(PROD_METRICS.read_text())
    new = json.loads(OUT_METRICS.read_text())

    prod_med = prod.get("summary", {}).get("median_ape_median")
    new_med = new.get("summary", {}).get("median_ape_median")
    prod_min = prod.get("summary", {}).get("median_ape_min")
    new_min = new.get("summary", {}).get("median_ape_min")
    prod_max = prod.get("summary", {}).get("median_ape_max")
    new_max = new.get("summary", {}).get("median_ape_max")

    delta = (new_med - prod_med) if (new_med and prod_med) else None
    delta_pp = delta * 100 if delta is not None else None

    print(f"\n               PROD V4 (4 feats)   WITH-YOUNG (5 feats)   Δ")
    print(f"  median APE   {prod_med:.4f}             {new_med:.4f}              {(delta if delta else 0):+.4f}")
    print(f"  min    APE   {prod_min:.4f}             {new_min:.4f}              {(new_min-prod_min if new_min and prod_min else 0):+.4f}")
    print(f"  max    APE   {prod_max:.4f}             {new_max:.4f}              {(new_max-prod_max if new_max and prod_max else 0):+.4f}")
    print()
    if delta_pp is not None:
        if delta_pp <= -0.5:
            print(f"  *** young_share IMPROVES V4 by {-delta_pp:.2f} percentage points ***")
            print("  Recommend: merge into production V4 (run V4-3 placebo first).")
            decision = "merge_recommended"
        elif delta_pp < 0:
            print(f"  young_share slightly improves V4 by {-delta_pp:.2f}pp.")
            print("  Improvement <0.5pp threshold; don't merge — risk > reward.")
            decision = "do_not_merge_marginal"
        elif delta_pp == 0:
            print(f"  young_share has no effect on V4 CV MAPE.")
            decision = "no_effect"
        else:
            print(f"  young_share WORSENS V4 by {delta_pp:.2f}pp.")
            print(f"  Definitely don't merge. The feature adds noise.")
            decision = "do_not_merge_worse"
    else:
        decision = "insufficient_data"

    diag = {
        "schema_version": 1,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "method": (
            "V4-22: parallel V4 refit with v4_young_share added as 5th V4 "
            "feature. Compares CV median APE against production V4 (4 features). "
            "Decision rule: merge if improvement ≥0.5pp."
        ),
        "production_v4_features": ORIG_V4_NUM_FEATURES,
        "with_young_features": v4m.V4_NUM_FEATURES,
        "production_v4_metrics": {
            "median_ape_min": prod_min, "median_ape_median": prod_med,
            "median_ape_max": prod_max,
        },
        "with_young_metrics": {
            "median_ape_min": new_min, "median_ape_median": new_med,
            "median_ape_max": new_max,
        },
        "delta_median_ape_pp": float(delta_pp) if delta_pp is not None else None,
        "decision": decision,
    }
    OUT_DIAG.parent.mkdir(parents=True, exist_ok=True)
    OUT_DIAG.write_text(json.dumps(diag, indent=2, default=float) + "\n")
    print(f"\nWrote {OUT_DIAG.relative_to(ROOT)}")
    print(f"Total V4-22 runtime: {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
