#!/usr/bin/env python3
"""
build_v4_young_vs_residuals.py — V4-21 (analysis/v4_young_vs_residuals.json).

Tests whether the V4 hedonic model's residuals correlate with young_share.
If yes, V4 has unexploited information — young_share is a missing feature.
If null, V4 already absorbs whatever young_share captures (via its other
features) and adding it won't help.

V4 currently has 4 features (after V4-12.1 collinearity diagnostic):
  - v4_investor_share_recent
  - v4_planning_supply_recent
  - v4_ofsted_mean_quality
  - v4_rental_growth_recent
plus the V2-2 baseline features (jt_*, dist_*, EPC, BHA, age, type).

V4 residual = log(actual £/m²) - log(predicted £/m²)
            > 0 means V4 under-predicts (actual is HIGHER than V4 says)
            < 0 means V4 over-predicts (actual is LOWER than V4 says)

If ρ(young_share, residual) is significantly different from zero, that's
direct evidence young_share carries pricing information V4 is missing.
Predict the sign:
  - Earlier finding: young-heavy outcodes had WORSE growth (V4-19, ρ=-0.32)
  - If V4 model captures CURRENT level well, residuals should be uncorrelated
    with young_share — predictions track actuals.
  - If V4 model OVERVALUES young-heavy outcodes (assigns high price because
    they're central/well-connected, missing the demographic drag) →
    residual < 0 in young outcomes → ρ(young, residual) < 0
  - If V4 model UNDERVALUES young-heavy outcomes → ρ > 0 (less likely given
    V4-19 finding)

The first null-hypothesis test is most likely (V4 already includes journey-
time and dist features that strongly capture centrality). The interesting
result is if young_share has independent predictive content after V4.

Output: analysis/v4_young_vs_residuals.json
"""
import csv
import json
import math
import time
from pathlib import Path

import duckdb
import numpy as np
from scipy.stats import spearmanr, pearsonr

ROOT = Path(__file__).resolve().parent.parent
V4_PRED = ROOT / "data" / "v4_predictions.parquet"
V2_PRED = ROOT / "data" / "v2_predictions.parquet"
YOUNG = ROOT / "data" / "young_share_by_outcode.csv"
M25 = ROOT / "data" / "m25.parquet"
OUT = ROOT / "analysis" / "v4_young_vs_residuals.json"


def main():
    t0 = time.time()
    duckdb.sql("PRAGMA disable_progress_bar")

    print("Step 1: load young_share per outcode")
    young = {}
    with YOUNG.open() as f:
        for r in csv.DictReader(f):
            try:
                young[r["outcode"]] = float(r["share_20_34"])
            except (KeyError, ValueError):
                continue
    print(f"  {len(young)} outcodes with young_share")

    print("\nStep 2: load V4 predictions, compute residuals = log(actual) - log(pred)")
    # V4 predictions parquet schema: outcode, year, price_per_sqm,
    # predicted_price_per_sqm, residual, residual_pct, fold.
    v4_cols = duckdb.sql(f"DESCRIBE SELECT * FROM '{V4_PRED}'").df()
    print(f"  V4 predictions columns: {list(v4_cols['column_name'])}")
    actual_col, pred_col = "price_per_sqm", "predicted_price_per_sqm"
    print(f"  using actual='{actual_col}' pred='{pred_col}'")

    df = duckdb.sql(f"""
        SELECT outcode,
               ln(CAST({actual_col} AS DOUBLE)) - ln(CAST({pred_col} AS DOUBLE)) AS residual_log
        FROM '{V4_PRED}'
        WHERE {actual_col} > 0 AND {pred_col} > 0 AND outcode IS NOT NULL
    """).df()
    print(f"  {len(df):,} V4 predictions loaded")
    median_v4 = df.groupby("outcode")["residual_log"].median().to_dict()
    n_v4 = df.groupby("outcode").size().to_dict()
    print(f"  {len(median_v4)} outcodes with V4 residuals")

    print("\nStep 3: same for V2 baseline (sanity comparison)")
    median_v2 = {}
    try:
        v2_cols = duckdb.sql(f"DESCRIBE SELECT * FROM '{V2_PRED}'").df()
        cols2 = set(v2_cols["column_name"])
        if actual_col in cols2 and pred_col in cols2:
            df2 = duckdb.sql(f"""
                SELECT outcode,
                       ln(CAST({actual_col} AS DOUBLE)) - ln(CAST({pred_col} AS DOUBLE)) AS residual_log
                FROM '{V2_PRED}'
                WHERE {actual_col} > 0 AND {pred_col} > 0 AND outcode IS NOT NULL
            """).df()
            median_v2 = df2.groupby("outcode")["residual_log"].median().to_dict()
            print(f"  {len(median_v2)} outcodes with V2 residuals")
        else:
            print(f"  V2 predictions schema differs; skipping V2 comparison")
    except Exception as e:
        print(f"  V2 comparison skipped: {e}")

    print("\nStep 4: Spearman ρ(young_share, residual)")

    def corr(y_dict, r_dict, label):
        common = set(y_dict) & set(r_dict)
        # Need a meaningful sample size and exclude outcodes with too few sales
        common = {oc for oc in common if n_v4.get(oc, 0) >= 30}
        if len(common) < 30:
            return None
        ocs = sorted(common)
        ys = [y_dict[oc] for oc in ocs]
        rs = [r_dict[oc] for oc in ocs]
        rho_s, p_s = spearmanr(ys, rs)
        rho_p, p_p = pearsonr(ys, rs)
        med_y = np.median(ys)
        hi = [r for oc, r in zip(ocs, rs) if y_dict[oc] > med_y]
        lo = [r for oc, r in zip(ocs, rs) if y_dict[oc] <= med_y]
        hi_med, lo_med = np.median(hi), np.median(lo)
        print(f"\n  {label} (n={len(common)}):")
        print(f"    Spearman ρ = {rho_s:+.3f}  p={p_s:.4f}")
        print(f"    Pearson  ρ = {rho_p:+.3f}  p={p_p:.4f}")
        print(f"    median residual:  high-young = {hi_med:+.4f} log,  low-young = {lo_med:+.4f} log")
        print(f"    gap (low-high) = {lo_med - hi_med:+.4f} log = "
              f"{(math.exp(lo_med - hi_med)-1)*100:+.2f}% over/under-prediction differential")
        return {"n": len(common),
                "spearman_rho": float(rho_s), "spearman_p": float(p_s),
                "pearson_rho": float(rho_p), "pearson_p": float(p_p),
                "median_residual_high_young": float(hi_med),
                "median_residual_low_young": float(lo_med),
                "gap_low_minus_high_log": float(lo_med - hi_med),
                "gap_low_minus_high_pct": float((math.exp(lo_med - hi_med) - 1) * 100)}

    v4_corr = corr(young, median_v4, "V4 residuals vs young_share")
    v2_corr = corr(young, median_v2, "V2 residuals vs young_share") if median_v2 else None

    print("\nStep 5: verdict")
    if v4_corr and abs(v4_corr["spearman_rho"]) > 0.10 and v4_corr["spearman_p"] < 0.05:
        sign = "OVER-prices young-heavy outcodes (residual < 0)" if v4_corr["spearman_rho"] < 0 \
            else "UNDER-prices young-heavy outcodes (residual > 0)"
        print(f"\n  *** V4 RESIDUALS CORRELATE WITH young_share *** ({sign})")
        print(f"  ρ={v4_corr['spearman_rho']:+.3f}, p={v4_corr['spearman_p']:.4f}")
        print(f"  → young_share carries information V4 does NOT capture.")
        print(f"  → Refit V4 with young_share as a feature (V4-22 task).")
        verdict = "young_share_is_missing_v4_feature"
    elif v4_corr:
        print(f"\n  V4 residuals are uncorrelated with young_share "
              f"(ρ={v4_corr['spearman_rho']:+.3f}, p={v4_corr['spearman_p']:.4f}).")
        print(f"  V4 already absorbs whatever young_share captures (likely via "
              f"jt_* / dist_* journey-time + station-distance features).")
        verdict = "young_share_already_absorbed_by_v4"
    else:
        verdict = "insufficient_sample"

    if v2_corr:
        print(f"\n  V2 comparison: ρ={v2_corr['spearman_rho']:+.3f}, "
              f"p={v2_corr['spearman_p']:.4f}")
        print(f"  (if |V4 ρ| < |V2 ρ|, V4 captures young_share better than V2)")

    print("\nStep 6: write summary")
    summary = {
        "schema_version": 1,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "method": (
            "V4-21: tests whether young_share (V4-19, Census 2021) correlates "
            "with V4 hedonic residuals. Significant correlation = young_share "
            "carries information V4 is missing → candidate feature for V4-22."
        ),
        "n_outcodes_with_v4_residuals": len(median_v4),
        "v4_young_vs_residual": v4_corr,
        "v2_young_vs_residual": v2_corr,
        "verdict": verdict,
        "interpretation_note": (
            "Sign convention: residual = log(actual) - log(pred). "
            "ρ < 0 means high-young outcodes have residuals < 0 = V4 OVER-prices "
            "them. ρ > 0 means V4 UNDER-prices them. Magnitude says how much "
            "young_share would shift predictions if added as a feature."
        ),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(summary, indent=2, default=float) + "\n")
    print(f"\nWrote {OUT.relative_to(ROOT)}  ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
