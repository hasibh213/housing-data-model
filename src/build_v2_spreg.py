#!/usr/bin/env python3
"""
build_v2_spreg.py — milestone V2-2 Stage 4: spreg spatial-regression secondary.

Per design doc V2-2 §: "Secondary model (non-optional): spreg spatial-lag /
spatial-error regression on hex-aggregated data, for the interpretable
coefficient table. This is the deliverable that serves the spatial-
econometrics learning goal — it is a required V2-2 output, not a nice-to-
have, because it is the only place the project touches spatial regression
directly."

    data/m25_transactions_epc.parquet   (EPC-matched transactions)
    data/outcode_centroids.json          (outcode -> lat/lng -> H3 cell)
            |
            |  aggregate to H3 res-8: per-hex mean(price_per_sqm), mean numeric
            |  features, and share-of-categorical features (pct_flat etc.)
            |  build a KNN spatial-weights matrix on hex centroids
            v
    OLS            (baseline: classical hedonic regression)
    GM_Lag         (spatial-lag model: incorporates W*y)
    GM_Error       (spatial-error model: incorporates spatial correlation in epsilon)
            |
            v
    analysis/v2_spreg_coefficients.json   (the interpretable table)

Feature set is deliberately narrower than the GBT primary: ~8 features for
~300 hex observations keeps the model identifiable and the coefficients
interpretable. The GBT (transaction-level, 13+ features) and the spreg
(hex-level, narrow + interpretable) are complementary, not competing.
"""
import json
import time
from pathlib import Path

import duckdb
import h3
import numpy as np
import pandas as pd
from libpysal.weights import KNN
from spreg import OLS, GM_Lag, GM_Error

ROOT = Path(__file__).resolve().parent.parent
M25_TXNS = ROOT / "data" / "m25_transactions_epc.parquet"
CENTROIDS = ROOT / "data" / "outcode_centroids.json"
OUT = ROOT / "analysis" / "v2_spreg_coefficients.json"

H3_RES = 8
KNN_K = 8                # 8 nearest neighbours for the weights matrix
MIN_TXNS_PER_HEX = 10    # drop sparsely-populated hexes from the spreg fit


def main():
    duckdb.sql("PRAGMA disable_progress_bar")
    t0 = time.time()

    # ----- load matched transactions -----
    print(f"Loading {M25_TXNS.name} ...")
    txns = duckdb.sql(f"""
        SELECT outcode, year, price_per_sqm,
               property_type, old_new, duration,
               epc_current_energy_efficiency,
               epc_median_floor_area
        FROM '{M25_TXNS}'
        WHERE has_epc
          AND price_per_sqm IS NOT NULL
          AND price_per_sqm > 0
          AND epc_median_floor_area IS NOT NULL
          AND epc_current_energy_efficiency IS NOT NULL
    """).df()
    print(f"  EPC-matched txns: {len(txns):,}")

    # ----- map to H3 hexes via outcode centroids -----
    centroids = json.loads(CENTROIDS.read_text())["outcodes"]
    txns = txns[txns["outcode"].isin(centroids)].copy()
    txns["h3"] = txns["outcode"].map(
        lambda o: h3.latlng_to_cell(
            centroids[o]["lat"], centroids[o]["lng"], H3_RES))

    # ----- hex aggregation -----
    print(f"Aggregating to H3 res-{H3_RES} hexes ...")
    # Numeric means + categorical SHARES.
    txns["is_flat"]   = (txns["property_type"] == "F").astype(int)
    txns["is_house"]  = (txns["property_type"].isin(["D", "S", "T"])).astype(int)
    txns["is_new"]    = (txns["old_new"] == "Y").astype(int)
    txns["is_freehold"] = (txns["duration"] == "F").astype(int)

    agg = txns.groupby("h3").agg(
        n=("price_per_sqm", "size"),
        mean_price_per_sqm=("price_per_sqm", "mean"),
        mean_energy_efficiency=("epc_current_energy_efficiency", "mean"),
        mean_floor_area=("epc_median_floor_area", "mean"),
        median_year=("year", "median"),
        pct_flat=("is_flat", "mean"),
        pct_house=("is_house", "mean"),
        pct_new=("is_new", "mean"),
        pct_freehold=("is_freehold", "mean"),
    ).reset_index()

    # Drop sparsely-populated hexes: noisy means + bad spreg fits.
    n_before = len(agg)
    agg = agg[agg["n"] >= MIN_TXNS_PER_HEX].reset_index(drop=True)
    print(f"  hexes (n>={MIN_TXNS_PER_HEX}): {len(agg)} "
          f"(dropped {n_before - len(agg)} sparse hexes)")

    # Hex centroid coords for the spatial-weights matrix.
    agg["lat"] = agg["h3"].map(lambda h: h3.cell_to_latlng(h)[0])
    agg["lng"] = agg["h3"].map(lambda h: h3.cell_to_latlng(h)[1])

    # ----- spatial-weights matrix (KNN on hex centroids) -----
    print(f"Building KNN-{KNN_K} weights matrix ...")
    coords = agg[["lat", "lng"]].values
    w = KNN.from_array(coords, k=KNN_K)
    w.transform = "r"  # row-standardise

    # ----- design matrix -----
    feature_cols = [
        "mean_energy_efficiency", "mean_floor_area", "median_year",
        "pct_flat", "pct_house", "pct_new", "pct_freehold",
    ]
    y = agg["mean_price_per_sqm"].values.reshape(-1, 1)
    X = agg[feature_cols].values

    # ----- OLS baseline -----
    print(f"\nFitting OLS (baseline) ...")
    ols = OLS(y, X, w=w, spat_diag=True, moran=True,
              name_y="mean_price_per_sqm",
              name_x=feature_cols,
              name_ds="m25_hex")
    print(f"  R²: {ols.r2:.4f}")
    print(f"  Moran's I on residuals: {ols.moran_res[0]:.4f} "
          f"(p={ols.moran_res[2]:.3g})")

    # ----- GM_Lag (spatial lag) -----
    print(f"\nFitting GM_Lag (spatial-lag model) ...")
    glag = GM_Lag(y, X, w=w,
                  name_y="mean_price_per_sqm",
                  name_x=feature_cols,
                  name_ds="m25_hex")
    print(f"  Pseudo R²: {glag.pr2:.4f}")
    print(f"  Spatial lag coefficient (rho): {glag.betas[-1, 0]:.4f}")

    # ----- GM_Error (spatial error) -----
    print(f"\nFitting GM_Error (spatial-error model) ...")
    gerr = GM_Error(y, X, w=w,
                    name_y="mean_price_per_sqm",
                    name_x=feature_cols,
                    name_ds="m25_hex")
    print(f"  Pseudo R²: {gerr.pr2:.4f}")
    print(f"  Spatial error coefficient (lambda): {gerr.betas[-1, 0]:.4f}")

    # ----- assemble coefficient table -----
    # spreg's spatial parameters (rho in GM_Lag, lambda in GM_Error) are in
    # .betas but their standard errors may not be in .std_err (varies by
    # model). Build the table to match len(std_err) and surface the spatial
    # parameter separately.
    def _coef_table(model, names):
        rows = []
        n_se = len(model.std_err) if hasattr(model, "std_err") else len(names)
        for i in range(min(len(names), n_se)):
            row = {
                "name": names[i],
                "coef": float(model.betas[i, 0]),
                "std_err": (float(model.std_err[i])
                            if hasattr(model, "std_err") else None),
            }
            if hasattr(model, "z_stat") and i < len(model.z_stat):
                row["z"] = float(model.z_stat[i][0])
                row["p"] = float(model.z_stat[i][1])
            elif hasattr(model, "t_stat") and i < len(model.t_stat):
                row["t"] = float(model.t_stat[i][0])
                row["p"] = float(model.t_stat[i][1])
            rows.append(row)
        return rows

    names_full = ["intercept"] + feature_cols
    ols_table = _coef_table(ols, names_full)
    glag_table = _coef_table(glag, names_full)  # rho surfaced separately below
    gerr_table = _coef_table(gerr, names_full)  # lambda surfaced separately

    payload = {
        "schema_version": 1,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "spatial_unit": f"H3 res-{H3_RES}",
        "hex_count": int(len(agg)),
        "min_txns_per_hex": MIN_TXNS_PER_HEX,
        "weights_matrix": f"KNN k={KNN_K}, row-standardised",
        "features": feature_cols,
        "models": {
            "ols": {
                "r2": float(ols.r2),
                "adj_r2": float(ols.ar2) if hasattr(ols, "ar2") else None,
                "moran_i_residuals": float(ols.moran_res[0]),
                "moran_i_p": float(ols.moran_res[2]),
                "coefficients": ols_table,
            },
            "gm_lag": {
                "pseudo_r2": float(glag.pr2),
                "coefficients": glag_table,
                "rho_W_y": float(glag.betas[-1, 0]),  # spatial-lag parameter
            },
            "gm_error": {
                "pseudo_r2": float(gerr.pr2),
                "coefficients": gerr_table,
                "lambda_error": float(gerr.betas[-1, 0]),  # spatial-error parameter
            },
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nWrote {OUT.relative_to(ROOT)}  ({time.time()-t0:.1f}s)")

    # ----- compact human-readable summary -----
    print(f"\n{'='*68}")
    print(f"OLS coefficients (£/m² per unit feature):")
    print(f"{'='*68}")
    print(f"  {'feature':<28} {'coef':>12} {'std_err':>10} {'p':>8}")
    for r in ols_table:
        p = r.get("p")
        pstr = f"{p:.3g}" if p is not None else "—"
        sestr = f"{r['std_err']:.2f}" if r["std_err"] is not None else "—"
        print(f"  {r['name']:<28} {r['coef']:>12,.2f} {sestr:>10} {pstr:>8}")
    print(f"\nGM_Lag spatial-lag coef (rho): {glag.betas[-1, 0]:+.4f}")
    print(f"GM_Error spatial-error coef (lambda): {gerr.betas[-1, 0]:+.4f}")
    print(f"OLS Moran's I on residuals: {ols.moran_res[0]:+.4f} "
          f"(p={ols.moran_res[2]:.3g})  "
          f"-- {'YES' if ols.moran_res[2] < 0.05 else 'NO'} significant "
          f"spatial autocorrelation, so the spreg secondary models are doing real work")


if __name__ == "__main__":
    main()
