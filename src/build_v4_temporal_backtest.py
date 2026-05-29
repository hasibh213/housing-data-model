#!/usr/bin/env python3
"""
build_v4_temporal_backtest.py — V4-12.1d.

V2-3 temporal backtest re-fit on V4 features. Same protocol as
build_v2_temporal_backtest.py:
  - Train on year <= T=2019 with spatial-block CV
  - Per-outcode mean residual at T
  - Spearman correlation between residual decile at T and per-outcode
    median £/m² appreciation T → T+5

Difference from V2: feature matrix includes V4 structural features.
Same V2-3 /review fix: drop V2-4 jt_* features (forward-looking leakage).

The V4 features (investor_share, planning, ofsted, rental_growth) are
point-in-time CURRENT values used as proxies for "long-run structural
characteristics" — same justification as build_v4_model.py. This is mild
leakage (the 2019 model knows 2023 investor share) but defensible because
we're treating them as STRUCTURAL not time-varying.

Output: analysis/v4_temporal_backtest.json
"""
import json
import time
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import verde
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import OrdinalEncoder

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_v2_model as bvm
import build_v4_model as bv4m

ROOT = Path(__file__).resolve().parent.parent
M25_TXNS = ROOT / "data" / "m25_transactions_epc.parquet"
CENTROIDS = ROOT / "data" / "outcode_centroids.json"
OUT = ROOT / "analysis" / "v4_temporal_backtest.json"

SPLIT_YEAR_T = 2019
HORIZON_N = 5
MIN_TXNS_PER_OUTCODE = 10
PERMUTATION_N = 1000
PERMUTATION_SEED = 42


def main():
    duckdb.sql("PRAGMA disable_progress_bar")
    t0 = time.time()

    print(f"=== V4-12.1d: temporal backtest on V4 features ===\n")
    print(f"Loading {M25_TXNS.name} (all years) ...")
    all_txns = duckdb.sql(f"""
        SELECT transaction_id, price_per_sqm, year, outcode, area,
               property_type, old_new, duration,
               epc_property_type,
               epc_construction_age_band, epc_built_form, epc_tenure,
               epc_current_energy_efficiency,
               epc_median_floor_area, epc_floor_area_disagreement_pct,
               epc_date_diff_days, has_epc
        FROM '{M25_TXNS}'
        WHERE price_per_sqm IS NOT NULL AND price_per_sqm > 0
    """).df()
    print(f"  total rows: {len(all_txns):,}")

    centroids = json.loads(CENTROIDS.read_text())["outcodes"]
    all_txns = all_txns[all_txns["outcode"].isin(centroids)].copy()
    all_txns["lat"] = all_txns["outcode"].map(lambda o: centroids[o]["lat"])
    all_txns["lng"] = all_txns["outcode"].map(lambda o: centroids[o]["lng"])
    lat_c = all_txns["lat"].median()
    lng_c = all_txns["lng"].median()
    all_txns["lat_sq"] = (all_txns["lat"] - lat_c) ** 2
    all_txns["lng_sq"] = (all_txns["lng"] - lng_c) ** 2
    all_txns["lat_lng"] = (all_txns["lat"] - lat_c) * (all_txns["lng"] - lng_c)
    all_txns["lat_cb"] = (all_txns["lat"] - lat_c) ** 3
    all_txns["lng_cb"] = (all_txns["lng"] - lng_c) ** 3

    station_path = ROOT / "data" / "outcode_station_distance.json"
    if station_path.exists():
        sd = json.loads(station_path.read_text())["outcodes"]
        all_txns["dist_nearest_station_km"] = all_txns["outcode"].map(
            lambda o: sd.get(o, {}).get("dist_km"))

    # V4 features — same loader as build_v4_model
    print("Joining V4 features ...")
    v4 = bv4m.load_v4_outcode_features()
    for feat in bv4m.V4_NUM_FEATURES:
        all_txns[feat] = all_txns["outcode"].map(lambda oc: v4.get(oc, {}).get(feat))
    for feat in bv4m.V4_NUM_FEATURES:
        med = all_txns[feat].median()
        n_missing = all_txns[feat].isna().sum()
        all_txns[feat] = all_txns[feat].fillna(med)
        print(f"  {feat}: imputed {n_missing:,} missing with median {med:.4f}")

    # Training set: EPC-matched txns through year T
    train_txns = all_txns[
        (all_txns["year"] <= SPLIT_YEAR_T) & all_txns["has_epc"]
    ].copy()
    print(f"\nTraining set (has_epc & year <= {SPLIT_YEAR_T}): "
          f"{len(train_txns):,}")

    # Backtest feature set: V2 categoricals + V2 polynomial spatial + V2-4-lite
    # station dist + V4 structural features. DROP V2-4 jt_* features (forward-
    # looking leakage per V2-3 /review fix).
    BACKTEST_NUM_FEATURES = [
        f for f in bvm.NUM_FEATURES if not f.startswith("jt_")
    ] + list(bv4m.V4_NUM_FEATURES)
    print(f"\nBacktest feature set: {len(bvm.CAT_FEATURES)} cat + "
          f"{len(BACKTEST_NUM_FEATURES)} num "
          f"({len(bv4m.V4_NUM_FEATURES)} V4 features added)")

    cats = train_txns[bvm.CAT_FEATURES].fillna("__missing__").astype(str)
    enc = OrdinalEncoder(
        handle_unknown="use_encoded_value", unknown_value=-1, dtype=np.int32)
    X_cat = pd.DataFrame(
        enc.fit_transform(cats), columns=bvm.CAT_FEATURES,
        index=train_txns.index)
    X = pd.concat([X_cat, train_txns[BACKTEST_NUM_FEATURES]], axis=1)
    y_raw = train_txns["price_per_sqm"].astype(float).values
    y_fit = np.log(y_raw) if bvm.TARGET_LOG_TRANSFORM else y_raw

    # Spatial CV (BlockKFold in BNG)
    unique_outcodes = sorted(train_txns["outcode"].unique())
    coords = np.array([
        bvm.project_to_bng(centroids[o]["lat"], centroids[o]["lng"])
        for o in unique_outcodes])
    bkf = verde.BlockKFold(spacing=bvm.CV_SPACING_M,
                           n_splits=bvm.CV_N_SPLITS,
                           shuffle=True, random_state=bvm.CV_SEED)
    outcode_to_fold = {}
    for fold_id, (_train, test) in enumerate(bkf.split(coords)):
        for idx in test:
            outcode_to_fold[unique_outcodes[idx]] = fold_id
    missing = [o for o in unique_outcodes if o not in outcode_to_fold]
    if missing:
        raise RuntimeError(f"BlockKFold left {len(missing)} outcodes unassigned")
    train_txns["fold"] = train_txns["outcode"].map(outcode_to_fold).astype(int)

    # Per-fold fit + out-of-fold predict
    cat_idx = list(range(len(bvm.CAT_FEATURES)))
    predictions = np.full(len(train_txns), np.nan)
    print(f"\nRunning {bvm.CV_N_SPLITS}-fold spatial CV on V4 features ...")
    for fold_id in range(bvm.CV_N_SPLITS):
        t = time.time()
        m = train_txns["fold"].values != fold_id
        ms = train_txns["fold"].values == fold_id
        if ms.sum() == 0:
            continue
        model = HistGradientBoostingRegressor(
            max_iter=200, categorical_features=cat_idx,
            random_state=bvm.CV_SEED)
        model.fit(X.values[m], y_fit[m])
        p_fit = model.predict(X.values[ms])
        if bvm.TARGET_LOG_TRANSFORM:
            train_log_preds = model.predict(X.values[m])
            smear = float(np.mean(np.exp(y_fit[m] - train_log_preds)))
            p = np.exp(p_fit) * smear
        else:
            p = p_fit
        predictions[ms] = p
        ape = np.abs(y_raw[ms] - p) / y_raw[ms]
        print(f"  fold {fold_id}: n_train={m.sum():,} n_test={ms.sum():,} "
              f"median_APE={np.median(ape):.1%}  ({time.time()-t:.1f}s)")

    train_txns["predicted_price_per_sqm"] = predictions
    train_txns["residual"] = y_raw - predictions

    # Per-outcode mean residual at T
    year_t = train_txns[train_txns["year"] == SPLIT_YEAR_T]
    resid_at_T = year_t.groupby("outcode").agg(
        n_at_T=("residual", "size"),
        mean_residual_at_T=("residual", "mean"),
    ).reset_index()
    resid_at_T = resid_at_T[resid_at_T["n_at_T"] >= MIN_TXNS_PER_OUTCODE]
    print(f"\nOutcodes with >= {MIN_TXNS_PER_OUTCODE} txns at T={SPLIT_YEAR_T}: "
          f"{len(resid_at_T)}")

    # Per-outcode appreciation T → T+N
    matched = all_txns[all_txns["has_epc"]]
    price_at_T = matched[matched["year"] == SPLIT_YEAR_T].groupby("outcode").agg(
        median_pricesqm_T=("price_per_sqm", "median"),
        n_T=("price_per_sqm", "size"),
    )
    price_at_TN = matched[matched["year"] == SPLIT_YEAR_T + HORIZON_N].groupby("outcode").agg(
        median_pricesqm_TN=("price_per_sqm", "median"),
        n_TN=("price_per_sqm", "size"),
    )
    appr = price_at_T.join(price_at_TN, how="inner").reset_index()
    appr = appr[(appr["n_T"] >= MIN_TXNS_PER_OUTCODE) &
                (appr["n_TN"] >= MIN_TXNS_PER_OUTCODE)]
    appr["appreciation_pct"] = (
        (appr["median_pricesqm_TN"] - appr["median_pricesqm_T"]) /
        appr["median_pricesqm_T"]
    )

    joined = resid_at_T.merge(appr, on="outcode")
    print(f"Joined: {len(joined)} outcodes with both metrics")

    # Spearman correlation
    rho, p_two = spearmanr(joined["mean_residual_at_T"],
                            joined["appreciation_pct"])

    # One-sided permutation test
    rng = np.random.default_rng(PERMUTATION_SEED)
    perm_rhos = np.empty(PERMUTATION_N)
    apps = joined["appreciation_pct"].values.copy()
    res = joined["mean_residual_at_T"].values
    for i in range(PERMUTATION_N):
        rng.shuffle(apps)
        perm_rhos[i], _ = spearmanr(res, apps)
    p_one = float(np.mean(perm_rhos >= rho))

    print(f"\nSpearman rho (V4): {rho:.3f}")
    print(f"  scipy two-sided p:    {p_two:.4f}")
    print(f"  permutation one-sided p: {p_one:.4f}")
    print(f"  passes (rho > 0 AND permutation p < 0.05): "
          f"{rho > 0 and p_one < 0.05}")
    print(f"\nV2 baseline (for comparison): rho = -0.224, p = 1.00 (FAIL — mean-reverting)")

    summary = {
        "schema_version": 1,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "method": (
            "V4-12.1d: V2-3 temporal backtest re-fit with V4 structural features. "
            "Train on year <= T=2019 with 5-fold BlockKFold spatial CV. "
            "Per-outcode mean residual at T vs per-outcode 5y appreciation T→T+5."
        ),
        "baseline_model": "V4",
        "split_year_T": SPLIT_YEAR_T,
        "horizon_N": HORIZON_N,
        "n_outcodes_joined": len(joined),
        "correlation": {
            "spearman_rho": float(rho),
            "two_sided_p": float(p_two),
            "permutation_p_one_sided": float(p_one),
            "n_permutations": PERMUTATION_N,
        },
        "pass_condition": {
            "rho_positive": bool(rho > 0),
            "permutation_p_lt_005": bool(p_one < 0.05),
            "overall_pass": bool(rho > 0 and p_one < 0.05),
        },
        "comparison_to_v2": {
            "v2_rho": -0.224,
            "v2_permutation_p": 1.00,
            "v2_overall_pass": False,
        },
        "n_features_used": {
            "categorical": len(bvm.CAT_FEATURES),
            "numeric_v2_excluding_jt": len([f for f in bvm.NUM_FEATURES if not f.startswith("jt_")]),
            "numeric_v4_added": len(bv4m.V4_NUM_FEATURES),
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(summary, indent=2, default=float) + "\n")
    print(f"\nWrote {OUT.relative_to(ROOT)}  ({(time.time()-t0)/60:.1f} min)")


if __name__ == "__main__":
    main()
