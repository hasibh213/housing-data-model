#!/usr/bin/env python3
"""
build_v2_temporal_backtest.py — V2-3 second half: the temporal backtest.

Design doc V2-3 §: "Train on data up to year T, with spatial block holdout
inside the training fit; for each area compute its predicted-residual decile
at T; then on data after T, measure the Spearman rank correlation between
that decile and the area's subsequent N-year £/m² appreciation. Pass
condition: a positive rank correlation, significant at p < 0.05 under a
permutation test."

This is the second half of the V2-3 honesty gate. The placebo half (commit
81929cb -> b11d523) checked the cross-sectional pattern: does the residual
distinguish event-treated areas from matched non-treated areas? The temporal
backtest checks the forecastability: does the residual at year T predict
which areas appreciate over the next N years?

    data/m25_transactions_epc.parquet  (all transactions, all years)
    data/outcode_centroids.json         (spatial frame for CV)
            |
            |  train V2-2 on year <= T (with the V2-3 confound extensions)
            |  predict for in-training txns; compute per-outcode mean residual at T
            |  compute post-T median £/m² appreciation per outcode (T -> T+N)
            |  Spearman rank correlation + permutation p-value
            v
    analysis/v2_temporal_backtest.json

Design choices logged for audit:
- T=2019 splits the EPC era roughly in half (2011-2019 train / 2020-2024 forward).
- N=5 (design doc said 3-5; 5 gives bigger price moves and matches PPD data
  through 2024 without bumping into the dataset's 2026 ceiling).
- Per-outcode mean residual averaged over year-T transactions only — point
  estimate at the split, not a window.
- Min 10 transactions per outcode at T and at T+N — drop sparsely-populated
  outcodes from the correlation.
"""
import json
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import verde
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import OrdinalEncoder

# Re-use the production V2-2 config so the backtest's model spec stays in
# sync with whatever's in build_v2_model.py.
import build_v2_model as bvm

ROOT = Path(__file__).resolve().parent.parent
M25_TXNS = ROOT / "data" / "m25_transactions_epc.parquet"
CENTROIDS = ROOT / "data" / "outcode_centroids.json"
OUT = ROOT / "analysis" / "v2_temporal_backtest.json"

SPLIT_YEAR_T = 2019
HORIZON_N = 5            # T+N = 2024
MIN_TXNS_PER_OUTCODE = 10
PERMUTATION_N = 1000
PERMUTATION_SEED = 42


def main():
    duckdb.sql("PRAGMA disable_progress_bar")
    t0 = time.time()

    # ----- load all M25 transactions + centroids -----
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
    print(f"  total rows (any year, has_epc or not): {len(all_txns):,}")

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
    # V2-4-lite: per-outcode distance to nearest major London rail hub.
    # Mirrors build_v2_model.load_data; the backtest's feature matrix must
    # match the production model's spec.
    station_path = ROOT / "data" / "outcode_station_distance.json"
    if station_path.exists():
        sd = json.loads(station_path.read_text())["outcodes"]
        all_txns["dist_nearest_station_km"] = all_txns["outcode"].map(
            lambda o: sd.get(o, {}).get("dist_km"))
    else:
        all_txns["dist_nearest_station_km"] = float("nan")

    # V2-4 proper: TfL Journey Planner journey-times. Same loader as
    # build_v2_model.load_data, kept in sync so the backtest's feature
    # matrix shape matches the production model.
    jt_path = ROOT / "data" / "outcode_journey_times.json"
    if jt_path.exists():
        jt = json.loads(jt_path.read_text())["outcodes"]
        for dest in bvm.JT_DESTINATIONS:
            for time_label in ("peak", "offpeak"):
                col = f"jt_{dest}_{time_label}_min"
                all_txns[col] = all_txns["outcode"].map(
                    lambda o: ((jt.get(o, {}).get(dest) or {})
                               .get(f"{time_label}_min")))
        peak_cols = [f"jt_{d}_peak_min" for d in bvm.JT_DESTINATIONS]
        all_txns["jt_min_peak_min"] = all_txns[peak_cols].min(axis=1, skipna=True)
        all_txns["jt_mean_peak_min"] = all_txns[peak_cols].mean(axis=1, skipna=True)
    else:
        for dest in bvm.JT_DESTINATIONS:
            for time_label in ("peak", "offpeak"):
                all_txns[f"jt_{dest}_{time_label}_min"] = float("nan")
        all_txns["jt_min_peak_min"] = float("nan")
        all_txns["jt_mean_peak_min"] = float("nan")
    print(f"  with centroid: {len(all_txns):,}")

    # ----- training set: matched txns through year T -----
    train_txns = all_txns[
        (all_txns["year"] <= SPLIT_YEAR_T) & all_txns["has_epc"]
    ].copy()
    print(f"  training set (has_epc & year <= {SPLIT_YEAR_T}): "
          f"{len(train_txns):,}")

    # ----- features + log-target -----
    # V2-3 /review fix: drop V2-4 journey-time features from the backtest.
    # The TfL Journey Planner journey-times are pinned to a 2026-06-01 travel
    # date (post-Crossrail, post-NLE-Battersea, post-Elizabeth-Line-through).
    # Including them in a model claiming to 'predict 2024 appreciation from
    # 2019 residuals' would be forward-looking leakage — the model knows
    # which areas had Crossrail by 2024, which is part of what 'appreciation'
    # is supposed to be testing. Backtest uses only the always-historical
    # feature set: categoricals + V2-3 polynomial spatial + V2-4-lite
    # haversine to nearest 2024-era station list.
    BACKTEST_NUM_FEATURES = [f for f in bvm.NUM_FEATURES
                             if not f.startswith("jt_")]
    print(f"  backtest feature set: {len(bvm.CAT_FEATURES)} categorical + "
          f"{len(BACKTEST_NUM_FEATURES)} numeric (dropped "
          f"{len(bvm.NUM_FEATURES) - len(BACKTEST_NUM_FEATURES)} jt_* "
          f"forward-looking features)")
    cats = train_txns[bvm.CAT_FEATURES].fillna("__missing__").astype(str)
    enc = OrdinalEncoder(
        handle_unknown="use_encoded_value", unknown_value=-1, dtype=np.int32)
    X_cat = pd.DataFrame(
        enc.fit_transform(cats), columns=bvm.CAT_FEATURES,
        index=train_txns.index)
    X = pd.concat([X_cat, train_txns[BACKTEST_NUM_FEATURES]], axis=1)
    y_raw = train_txns["price_per_sqm"].astype(float).values
    y_fit = np.log(y_raw) if bvm.TARGET_LOG_TRANSFORM else y_raw

    # ----- spatial CV on the truncated training set -----
    # V2-3 /review fix: project to BNG (mirrors build_v2_model.assign_spatial_folds).
    # Geographic degrees as if metric produced anisotropic 1.6:1 blocks at
    # London latitude.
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
    # V2-3 /review fix: mirror build_v2_model.assign_spatial_folds's
    # missing-outcode assertion. Without it, verde silently dropping any
    # outcode would yield NaN in fold, the != fold_id mask becomes False
    # for those rows, and the model trains on a partial set without warning.
    missing = [o for o in unique_outcodes if o not in outcode_to_fold]
    if missing:
        raise RuntimeError(
            f"BlockKFold left {len(missing)} outcodes unassigned in the "
            f"temporal backtest: {missing[:5]}{'...' if len(missing) > 5 else ''}")
    train_txns["fold"] = train_txns["outcode"].map(outcode_to_fold).astype(int)

    print(f"  spatial-CV folds on training set:")
    for fold_id, n in train_txns["fold"].value_counts().sort_index().items():
        print(f"    fold {fold_id}: {n:,} transactions")

    # ----- per-fold fit + out-of-fold predict -----
    cat_idx = list(range(len(bvm.CAT_FEATURES)))
    predictions = np.full(len(train_txns), np.nan)
    for fold_id in range(bvm.CV_N_SPLITS):
        t = time.time()
        m = train_txns["fold"].values != fold_id
        ms = train_txns["fold"].values == fold_id
        if ms.sum() == 0:
            print(f"    fold {fold_id}: empty test set"); continue
        model = HistGradientBoostingRegressor(
            max_iter=200, categorical_features=cat_idx,
            random_state=bvm.CV_SEED)
        model.fit(X.values[m], y_fit[m])
        p_fit = model.predict(X.values[ms])
        # Duan's smearing for log-target back-transform (mirrors build_v2_model
        # cross_validate; keeps backtest predictions on the same scale as the
        # production model's residuals).
        if bvm.TARGET_LOG_TRANSFORM:
            train_log_preds = model.predict(X.values[m])
            smear = float(np.mean(np.exp(y_fit[m] - train_log_preds)))
            p = np.exp(p_fit) * smear
        else:
            smear = None
            p = p_fit
        predictions[ms] = p
        ape = np.abs(y_raw[ms] - p) / y_raw[ms]
        smear_str = f"  duan={smear:.4f}" if smear is not None else ""
        print(f"    fold {fold_id}: n_train={m.sum():,} n_test={ms.sum():,} "
              f"median_APE={np.median(ape):.1%}{smear_str}  ({time.time()-t:.1f}s)")

    train_txns["predicted_price_per_sqm"] = predictions
    train_txns["residual"] = y_raw - predictions

    # ----- per-outcode predicted residual at year T -----
    year_t = train_txns[train_txns["year"] == SPLIT_YEAR_T]
    resid_at_T = year_t.groupby("outcode").agg(
        n_at_T=("residual", "size"),
        mean_residual_at_T=("residual", "mean"),
    ).reset_index()
    resid_at_T = resid_at_T[resid_at_T["n_at_T"] >= MIN_TXNS_PER_OUTCODE]
    print(f"\nOutcodes with >= {MIN_TXNS_PER_OUTCODE} txns at year {SPLIT_YEAR_T}: "
          f"{len(resid_at_T)}")

    # ----- per-outcode N-year appreciation (T -> T+N) -----
    # Use EPC-matched price_per_sqm for both endpoints to keep the unit consistent.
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
    print(f"Outcodes with >= {MIN_TXNS_PER_OUTCODE} txns at both "
          f"{SPLIT_YEAR_T} and {SPLIT_YEAR_T + HORIZON_N}: {len(appr)}")

    # ----- join + correlation -----
    joined = resid_at_T.merge(appr, on="outcode")
    print(f"\nJoined: {len(joined)} outcodes with both metrics")

    if len(joined) < 20:
        raise RuntimeError(f"Only {len(joined)} outcodes survived — "
                           f"too few to compute a meaningful correlation.")

    rho, p_two_sided = spearmanr(joined["mean_residual_at_T"],
                                  joined["appreciation_pct"])
    rho = float(rho)
    p_two_sided = float(p_two_sided)
    print(f"\nObserved Spearman rank correlation:")
    print(f"  rho = {rho:+.4f}")
    print(f"  parametric p (two-sided): {p_two_sided:.4g}")

    # ----- permutation test (positive-only one-sided p) -----
    print(f"\nPermutation test ({PERMUTATION_N} resamples) ...")
    rng = np.random.default_rng(PERMUTATION_SEED)
    appr_vals = joined["appreciation_pct"].values
    resid_vals = joined["mean_residual_at_T"].values
    shuffled = np.empty(PERMUTATION_N)
    for i in range(PERMUTATION_N):
        sh = rng.permutation(appr_vals)
        shuffled[i], _ = spearmanr(resid_vals, sh)
    n_ge = int(np.sum(shuffled >= rho))
    p_perm = (1 + n_ge) / (1 + PERMUTATION_N)
    print(f"  permutations with rho_shuffled >= observed: {n_ge}/{PERMUTATION_N}")
    print(f"  one-sided permutation p: {p_perm:.4g}")

    overall_pass = rho > 0 and p_perm < 0.05

    print(f"\n{'='*64}")
    print(f"Temporal backtest verdict")
    print(f"{'='*64}")
    print(f"  T = {SPLIT_YEAR_T}, T+N = {SPLIT_YEAR_T + HORIZON_N}, N = {HORIZON_N}")
    print(f"  n outcodes: {len(joined)}")
    print(f"  Spearman rho: {rho:+.4f}")
    print(f"  permutation p (one-sided, positive): {p_perm:.4g}")
    print(f"  pass condition (rho > 0 AND p < 0.05): "
          f"{'PASS' if overall_pass else 'FAIL'}")
    if not overall_pass:
        print(f"\n  -> The model's residual surface does not predict the future")
        print(f"     with statistical significance. Per design doc: the likely")
        print(f"     'honest outcome' for ~6-7 independent events. Tool ships as")
        print(f"     screen-and-flag, not buy-signal.")

    # ----- write artifact -----
    payload = {
        "schema_version": 1,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "split": {
            "T": SPLIT_YEAR_T,
            "T_plus_N": SPLIT_YEAR_T + HORIZON_N,
            "N": HORIZON_N,
        },
        "training_set": {
            "rows": int(len(train_txns)),
            "year_range": [int(train_txns["year"].min()),
                           int(train_txns["year"].max())],
        },
        "correlation": {
            "n_outcodes": int(len(joined)),
            "spearman_rho": rho,
            "parametric_p_two_sided": p_two_sided,
            "permutation_p_one_sided": p_perm,
            "permutation_n": PERMUTATION_N,
            "permutation_seed": PERMUTATION_SEED,
        },
        "pass_condition": {
            "rho_positive": bool(rho > 0),
            "p_below_threshold": bool(p_perm < 0.05),
            "overall_pass": bool(overall_pass),
        },
        "per_outcode": joined[[
            "outcode", "mean_residual_at_T", "n_at_T",
            "median_pricesqm_T", "median_pricesqm_TN", "appreciation_pct",
        ]].to_dict(orient="records"),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nWrote {OUT.relative_to(ROOT)}  ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
