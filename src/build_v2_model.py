#!/usr/bin/env python3
"""
build_v2_model.py — milestone V2-2 Stage 2: the GBT primary model.

Fits a HistGradientBoostingRegressor to predict price-per-square-metre from
property + EPC + spatial features, with verde.BlockKFold spatial cross-
validation at outcode resolution (the design doc's "postcode-centroid
resolution for CV blocks" — outcode is the practical floor for V2-2 without
a 25 MB postcode→lat/lng table).

    data/m25_transactions_epc.parquet  (2.89M EPC-matched txns)
    data/outcode_centroids.json         (334 outcode coords)
            |
            |  feature build (categoricals ordinal-encoded for native HistGB)
            |  outcode-level BlockKFold (5 folds, 0.05° spacing)
            |  per-fold HistGB fit, predict on held-out fold
            v
    data/v2_predictions.parquet         (per-txn actual / predicted / residual / fold)
    analysis/v2_model_metrics.json      (per-fold MAPE + bounds, the design doc's
                                         "median absolute percentage error per spatial
                                         fold, not collapsed to one number")

Design notes (decisions logged for V2-2 Stage 5 /review audit):
- HistGB handles missing values natively and scales to millions of rows; no
  imputation, no one-hot blow-up.
- Outcode-level BlockKFold (n=334 unique coords) is honest spatial CV; using
  per-transaction coords would still work (duplicates collapse to the same
  block) but is harder to reason about.
- Pre-2008 sales are kept; epc_date_diff_days lets the model down-weight
  stale EPC observations implicitly.
- Target is raw £/m² (not log). Easier to compose with the spreg secondary's
  coefficient table in Stage 4.
"""
import json
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import verde
from pyproj import Transformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import OrdinalEncoder

# V2-3 /review fix: project geographic (lng, lat) -> British National Grid
# (EPSG:27700) metres before passing to verde.BlockKFold. EPSG:27700 is the
# canonical UK projected CRS; passing degrees as if they were metres gave
# anisotropic blocks (~3.5 km E-W × 5.5 km N-S at London latitude) and a
# silently wrong spacing claim.
_WGS84_TO_BNG = Transformer.from_crs(
    "EPSG:4326", "EPSG:27700", always_xy=True)


def project_to_bng(lat, lng):
    """Return (easting_m, northing_m) on British National Grid for (lat, lng)."""
    east, north = _WGS84_TO_BNG.transform(lng, lat)  # always_xy: input (lng, lat)
    return east, north

ROOT = Path(__file__).resolve().parent.parent
M25_TXNS = ROOT / "data" / "m25_transactions_epc.parquet"
CENTROIDS = ROOT / "data" / "outcode_centroids.json"
STATION_DIST = ROOT / "data" / "outcode_station_distance.json"  # V2-4-lite
JOURNEY_TIMES = ROOT / "data" / "outcode_journey_times.json"     # V2-4 proper
OUT_PREDICTIONS = ROOT / "data" / "v2_predictions.parquet"
OUT_METRICS = ROOT / "analysis" / "v2_model_metrics.json"

# verde.BlockKFold params. We project (lat, lng) to British National Grid
# (EPSG:27700) metres before passing to verde — geographic degrees would be
# anisotropic at London's latitude (0.05° lng ≈ 3.5 km, 0.05° lat ≈ 5.5 km).
# V2-3 /review fix: the prior 0.05° spacing-in-degrees gave 1.6:1 stretched
# blocks; spacing-in-metres on projected coords gives square blocks. 5000 m
# across the M25's ~75x75 km footprint -> ~225 blocks, plenty for 5 folds.
CV_SPACING_M = 5000  # 5 km in BNG metres
CV_N_SPLITS = 5
CV_SEED = 42

CAT_FEATURES = [
    "property_type", "old_new", "duration",
    "epc_construction_age_band", "epc_built_form", "epc_tenure",
    "epc_property_type",
    # V2-3 second refit: postcode AREA as a categorical (~20 levels: E, EC,
    # SW, KT, etc.). Gives the model an area-level intercept — milder than
    # hex-as-categorical (~300 levels, would over-fit and trivially pass
    # the placebo). Each area still spans ~17 outcodes with substantial
    # internal variation the polynomial spatial features can pick up.
    "area",
]
NUM_FEATURES = [
    "year", "epc_current_energy_efficiency",
    "epc_median_floor_area", "epc_floor_area_disagreement_pct",
    "epc_date_diff_days", "lat", "lng",
    # V2-3 refit: polynomial spatial features capture the smooth spatial
    # trend HistGB struggled to learn from raw lat/lng alone (the V2-3
    # placebo FAIL diagnosed exactly this — significant Moran's I in OLS
    # residuals, mean-residual asymmetry between treated and placebo sets).
    # Deliberately not hex-as-categorical — that would absorb spatial
    # variance and trivially pass the placebo for the wrong reason.
    "lat_sq", "lng_sq", "lat_lng", "lat_cb", "lng_cb",
    # V2-4-lite: haversine distance to nearest major London rail hub.
    # Geometric proxy (walking-distance signal) — kept as a complement to the
    # V2-4 transit-time features below: different information (walking-time
    # to access vs in-vehicle commute time).
    "dist_nearest_station_km",
    # V2-4 (proper): TfL Journey Planner journey-time matrix. For each
    # outcode, journey-time-in-minutes to 8 major London destinations at
    # peak (09:00 Mon) and off-peak (14:00 Mon). 8 dests × 2 times = 16
    # features, plus 2 derived aggregates (min and mean across destinations
    # at peak — captures 'best transport hub access' and 'overall
    # connectivity'). Data source: TfL's own production Journey Planner via
    # api.tfl.gov.uk, not a reconstructed GTFS/r5py routing graph.
    "jt_charing_cross_peak_min",     "jt_charing_cross_offpeak_min",
    "jt_canary_wharf_peak_min",      "jt_canary_wharf_offpeak_min",
    "jt_stratford_peak_min",         "jt_stratford_offpeak_min",
    "jt_kings_cross_peak_min",       "jt_kings_cross_offpeak_min",
    "jt_liverpool_street_peak_min",  "jt_liverpool_street_offpeak_min",
    "jt_paddington_peak_min",        "jt_paddington_offpeak_min",
    "jt_hammersmith_peak_min",       "jt_hammersmith_offpeak_min",
    "jt_waterloo_peak_min",          "jt_waterloo_offpeak_min",
    "jt_min_peak_min", "jt_mean_peak_min",
]

# V2-4 destination names (must match keys in data/outcode_journey_times.json).
JT_DESTINATIONS = [
    "charing_cross", "canary_wharf", "stratford", "kings_cross",
    "liverpool_street", "paddington", "hammersmith", "waterloo",
]

# V2-3 refit: log-transform the target. The long-tailed £/m² distribution
# (p90 = £8,022 vs p50 = £3,714) gave noisy mean APEs (50-300 %) and a
# systematic over-prediction bias on hex residuals. Predicting log(y) and
# exp'ing back into raw units when computing residuals fixes both.
TARGET_LOG_TRANSFORM = True


def load_data():
    """Load matched transactions, join outcode centroids, drop retired-outcode rows."""
    duckdb.sql("PRAGMA disable_progress_bar")
    print(f"Loading {M25_TXNS.name} ...")
    txns = duckdb.sql(f"""
        SELECT transaction_id, price_per_sqm, year, outcode, area,
               property_type, old_new, duration,
               epc_property_type,
               epc_construction_age_band, epc_built_form, epc_tenure,
               epc_current_energy_efficiency,
               epc_median_floor_area, epc_floor_area_disagreement_pct,
               epc_date_diff_days
        FROM '{M25_TXNS}'
        WHERE has_epc
          AND price_per_sqm IS NOT NULL
          AND price_per_sqm > 0
          AND epc_median_floor_area IS NOT NULL
    """).df()
    print(f"  EPC-matched, valid-£/m² rows: {len(txns):,}")

    centroids = json.loads(CENTROIDS.read_text())["outcodes"]
    print(f"  centroids: {len(centroids)} outcodes")

    # Drop transactions in retired outcodes (W1M / WD1 / etc.) — they have
    # no centroid, so no spatial position, so they can't go in any CV fold.
    n_before = len(txns)
    txns = txns[txns["outcode"].isin(centroids)].copy()
    dropped = n_before - len(txns)
    if dropped:
        print(f"  dropped {dropped:,} txns in retired outcodes "
              f"({dropped/n_before:.3%})")

    txns["lat"] = txns["outcode"].map(lambda o: centroids[o]["lat"])
    txns["lng"] = txns["outcode"].map(lambda o: centroids[o]["lng"])
    # V2-3 refit: polynomial spatial features. The lat/lng range across the
    # M25 is small (~0.7° each), so we re-centre on the median before raising
    # to powers — keeps the magnitudes well-conditioned for HistGB.
    lat_c = txns["lat"].median()
    lng_c = txns["lng"].median()
    dlat = txns["lat"] - lat_c
    dlng = txns["lng"] - lng_c
    txns["lat_sq"] = dlat ** 2
    txns["lng_sq"] = dlng ** 2
    txns["lat_lng"] = dlat * dlng
    txns["lat_cb"] = dlat ** 3
    txns["lng_cb"] = dlng ** 3
    # V2-4-lite: per-outcode distance to nearest major London rail hub.
    if STATION_DIST.exists():
        sd = json.loads(STATION_DIST.read_text())["outcodes"]
        txns["dist_nearest_station_km"] = txns["outcode"].map(
            lambda o: sd.get(o, {}).get("dist_km"))
        n_missing = txns["dist_nearest_station_km"].isna().sum()
        if n_missing:
            print(f"  WARN: {n_missing} rows missing station distance (no centroid?)")
    else:
        print(f"  note: {STATION_DIST.name} not built — "
              f"run src/build_outcode_station_distance.py")
        txns["dist_nearest_station_km"] = float("nan")

    # V2-4 proper: per-outcode TfL Journey Planner journey-times to 8 hubs
    # at peak + off-peak. HistGB handles NULL journey-times natively (when
    # TfL had no route, the cell stays NaN).
    if JOURNEY_TIMES.exists():
        jt = json.loads(JOURNEY_TIMES.read_text())["outcodes"]
        for dest in JT_DESTINATIONS:
            for time_label in ("peak", "offpeak"):
                col = f"jt_{dest}_{time_label}_min"
                txns[col] = txns["outcode"].map(
                    lambda o: ((jt.get(o, {}).get(dest) or {})
                               .get(f"{time_label}_min")))
        # Derived aggregates over the 8 destinations at peak.
        peak_cols = [f"jt_{d}_peak_min" for d in JT_DESTINATIONS]
        txns["jt_min_peak_min"] = txns[peak_cols].min(axis=1, skipna=True)
        txns["jt_mean_peak_min"] = txns[peak_cols].mean(axis=1, skipna=True)
        n_outcodes_with_jt = txns.loc[
            txns["jt_min_peak_min"].notna(), "outcode"].nunique()
        print(f"  V2-4 journey-times: {n_outcodes_with_jt} outcodes with "
              f"at least one peak destination resolved")
    else:
        print(f"  note: {JOURNEY_TIMES.name} not built — "
              f"run src/build_outcode_journey_time.py "
              f"(V2-4 features will be NaN; HistGB handles natively but "
              f"the placebo gate may not improve over V2-4-lite)")
        for dest in JT_DESTINATIONS:
            for time_label in ("peak", "offpeak"):
                txns[f"jt_{dest}_{time_label}_min"] = float("nan")
        txns["jt_min_peak_min"] = float("nan")
        txns["jt_mean_peak_min"] = float("nan")
    return txns, centroids


def assign_spatial_folds(txns, centroids):
    """Outcode-level BlockKFold -> per-transaction fold id.

    V2-3 /review fix: projects centroids to British National Grid (EPSG:27700)
    metres before passing to verde. The prior version passed (lng, lat) in
    degrees and treated them as if metric; that gave anisotropic 1.6:1 blocks
    at London latitude. BNG eastings/northings are honestly metric so a
    square 5 km spacing actually means 5 km E-W AND 5 km N-S.
    """
    unique_outcodes = sorted(txns["outcode"].unique())
    coords = np.array([
        project_to_bng(centroids[o]["lat"], centroids[o]["lng"])
        for o in unique_outcodes
    ])
    bkf = verde.BlockKFold(
        spacing=CV_SPACING_M, n_splits=CV_N_SPLITS,
        shuffle=True, random_state=CV_SEED,
    )
    outcode_to_fold = {}
    # verde.BlockKFold follows sklearn's split(X, ...) convention: X is
    # (n_samples, 2). With BNG, columns are (easting_m, northing_m).
    for fold_id, (_train_idx, test_idx) in enumerate(bkf.split(coords)):
        for idx in test_idx:
            outcode_to_fold[unique_outcodes[idx]] = fold_id
    # Every outcode must land in exactly one fold.
    missing = [o for o in unique_outcodes if o not in outcode_to_fold]
    if missing:
        raise RuntimeError(f"BlockKFold left {len(missing)} outcodes "
                           f"unassigned: {missing[:5]}")
    txns = txns.copy()
    txns["fold"] = txns["outcode"].map(outcode_to_fold).astype(int)
    return txns


def build_features(txns):
    """Ordinal-encode categoricals, assemble feature matrix, return (X, y)."""
    # Categoricals: NaN/None -> "__missing__" sentinel so OrdinalEncoder
    # treats them as a category rather than failing.
    cats = txns[CAT_FEATURES].fillna("__missing__").astype(str)
    enc = OrdinalEncoder(
        handle_unknown="use_encoded_value", unknown_value=-1,
        dtype=np.int32,
    )
    cat_encoded = enc.fit_transform(cats)
    X_cat = pd.DataFrame(cat_encoded, columns=CAT_FEATURES, index=txns.index)
    X_num = txns[NUM_FEATURES].copy()
    X = pd.concat([X_cat, X_num], axis=1)
    y = txns["price_per_sqm"].astype(float)
    return X, y, enc


def cross_validate(X, y, folds, n_splits):
    """Run per-fold HistGB fit + predict, return out-of-fold predictions + metrics.

    Log-target fit with Duan's smearing back-transform. The model learns
    log(price_per_sqm); naive back-transform via exp(predicted_log) is
    biased downward by Jensen's inequality (E[exp(X)] != exp(E[X])). Duan
    (1983) gives a non-parametric correction: smear_factor = mean of
    exp(training residuals on the log scale), applied as
        predicted_raw = exp(predicted_log) * smear_factor
    The smear factor absorbs the geometric-vs-arithmetic-mean gap that
    Jensen creates. Reported per fold so the bias correction is auditable.
    """
    predictions = np.full(len(X), np.nan)
    metrics = []
    cat_idx = list(range(len(CAT_FEATURES)))  # categoricals are the first N cols
    y_fit = np.log(y.values) if TARGET_LOG_TRANSFORM else y.values

    for fold_id in range(n_splits):
        t = time.time()
        train_mask = folds.values != fold_id
        test_mask = folds.values == fold_id
        n_train, n_test = int(train_mask.sum()), int(test_mask.sum())
        if n_test == 0:
            print(f"  fold {fold_id}: empty test set, skipping")
            metrics.append({"fold": fold_id, "n_train": n_train, "n_test": 0,
                            "median_ape": None, "mean_ape": None,
                            "duan_smear": None})
            continue

        model = HistGradientBoostingRegressor(
            max_iter=200,
            categorical_features=cat_idx,
            random_state=CV_SEED,
        )
        model.fit(X.values[train_mask], y_fit[train_mask])
        # Convert back to raw £/m² units if we fit in log-space.
        preds_fit = model.predict(X.values[test_mask])
        if TARGET_LOG_TRANSFORM:
            # Duan's smearing: training-set residuals on log scale.
            train_preds_log = model.predict(X.values[train_mask])
            log_residuals_train = y_fit[train_mask] - train_preds_log
            smear_factor = float(np.mean(np.exp(log_residuals_train)))
            preds = np.exp(preds_fit) * smear_factor
        else:
            smear_factor = None
            preds = preds_fit
        predictions[test_mask] = preds

        # Honest per-fold MAPE (median, the design doc's headline metric).
        ape = np.abs(y.values[test_mask] - preds) / y.values[test_mask]
        median_ape = float(np.median(ape))
        mean_ape = float(np.mean(ape))
        elapsed = time.time() - t
        print(f"  fold {fold_id}: train={n_train:,} test={n_test:,} "
              f"median_APE={median_ape:.1%} mean_APE={mean_ape:.1%} "
              f"({elapsed:.1f}s)")
        if smear_factor is not None:
            print(f"    Duan smear factor: {smear_factor:.4f}")
        metrics.append({
            "fold": fold_id, "n_train": n_train, "n_test": n_test,
            "median_ape": median_ape, "mean_ape": mean_ape,
            "duan_smear": smear_factor,
        })
    return predictions, metrics


def main():
    t0 = time.time()
    txns, centroids = load_data()
    txns = assign_spatial_folds(txns, centroids)
    X, y, _enc = build_features(txns)

    print(f"\nSpatial-CV fold sizes:")
    for fold_id, n in txns["fold"].value_counts().sort_index().items():
        print(f"  fold {fold_id}: {n:,} transactions")

    print(f"\nFitting HistGB per fold ({CV_N_SPLITS} folds) ...")
    predictions, metrics = cross_validate(X, y, txns["fold"], CV_N_SPLITS)

    # Per-fold MAPE distribution (the headline metric).
    valid = [m for m in metrics if m["median_ape"] is not None]
    apes = [m["median_ape"] for m in valid]
    print(f"\nPer-fold median APE: "
          f"min={min(apes):.1%}  median={sorted(apes)[len(apes)//2]:.1%}  "
          f"max={max(apes):.1%}")

    # ----- write predictions parquet -----
    out_df = pd.DataFrame({
        "transaction_id": txns["transaction_id"].values,
        "outcode": txns["outcode"].values,
        "year": txns["year"].values,
        "price_per_sqm": y.values,
        "predicted_price_per_sqm": predictions,
        "residual": y.values - predictions,
        "residual_pct": (y.values - predictions) / y.values,
        "fold": txns["fold"].values,
    })
    OUT_PREDICTIONS.parent.mkdir(parents=True, exist_ok=True)
    # DuckDB-native parquet write (pandas to_parquet would force a pyarrow
    # dependency we do not otherwise need).
    duckdb.from_df(out_df).write_parquet(str(OUT_PREDICTIONS))
    size_mb = OUT_PREDICTIONS.stat().st_size / 1e6

    # ----- write metrics JSON -----
    OUT_METRICS.parent.mkdir(parents=True, exist_ok=True)
    OUT_METRICS.write_text(json.dumps({
        "schema_version": 1,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": "sklearn.HistGradientBoostingRegressor",
        "model_params": {"max_iter": 200, "random_state": CV_SEED},
        "target_transform": "log" if TARGET_LOG_TRANSFORM else "raw",
        "extra_features_v2_3_refit": [
            "lat_sq", "lng_sq", "lat_lng", "lat_cb", "lng_cb"],
        "extra_features_v2_4_lite": ["dist_nearest_station_km"],
        "extra_features_v2_4_proper": [
            f"jt_{d}_{t}_min"
            for d in JT_DESTINATIONS for t in ("peak", "offpeak")
        ] + ["jt_min_peak_min", "jt_mean_peak_min"],
        "cv": {
            "method": "verde.BlockKFold",
            "spacing_m_bng": CV_SPACING_M,
            "n_splits": CV_N_SPLITS,
            "shuffle": True,
            "random_state": CV_SEED,
            "resolution": "outcode-level",
        },
        "n_transactions": len(txns),
        "features": {"categorical": CAT_FEATURES, "numeric": NUM_FEATURES},
        "folds": metrics,
        "summary": {
            "median_ape_min": min(apes),
            "median_ape_median": sorted(apes)[len(apes) // 2],
            "median_ape_max": max(apes),
        },
    }, indent=2) + "\n")

    elapsed = time.time() - t0
    print(f"\nWrote {OUT_PREDICTIONS.relative_to(ROOT)} — "
          f"{len(out_df):,} rows, {size_mb:.0f} MB")
    print(f"Wrote {OUT_METRICS.relative_to(ROOT)}")
    print(f"Total: {elapsed:.1f}s")


if __name__ == "__main__":
    main()
