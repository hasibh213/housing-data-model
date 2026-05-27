"""
Tests for the V2-2 artifacts and their validate.py invariants.

The V2-2 model code (build_v2_model / build_v2_residual_surface / build_v2_spreg)
is heavy machinery — full end-to-end tests with synthetic data are
disproportionate. Instead these tests:

- Exercise each new validate.py section against the live committed/built
  artifacts (the right thing to check is that production passes the gate).
- Exercise each new validate.py section against failure-mode mocks (missing
  file, bad schema, sentinel values) so a regression in the gate itself
  fails here.
- Spot-check key helper functions in build_v2_model that are pure-Python
  (no fit, no I/O).
"""
import json
from pathlib import Path
from unittest.mock import patch

import duckdb
import pandas as pd
import pytest

import build_v2_model
import validate

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def _reset_state():
    validate._failures.clear()
    validate._passed = 0


# ----- live-file invariants ----------------------------------------------

def test_validate_v2_predictions_passes_on_live_file():
    if not (ROOT / "data" / "v2_predictions.parquet").exists():
        pytest.skip("v2_predictions.parquet not built")
    validate._validate_v2_predictions()
    assert validate._failures == [], validate._failures


def test_validate_v2_model_metrics_passes_on_live_file():
    if not (ROOT / "analysis" / "v2_model_metrics.json").exists():
        pytest.skip("v2_model_metrics.json not built")
    validate._validate_v2_model_metrics()
    assert validate._failures == [], validate._failures


def test_validate_v2_residual_surface_passes_on_live_file():
    if not (ROOT / "data" / "v2_residual_surface.parquet").exists():
        pytest.skip("v2_residual_surface.parquet not built")
    validate._validate_v2_residual_surface()
    assert validate._failures == [], validate._failures


def test_validate_v2_spreg_passes_on_live_file():
    if not (ROOT / "analysis" / "v2_spreg_coefficients.json").exists():
        pytest.skip("v2_spreg_coefficients.json not built")
    validate._validate_v2_spreg_coefficients()
    assert validate._failures == [], validate._failures


def test_validate_v2_temporal_backtest_passes_on_live_file():
    """Structural gate; pass/fail of the backtest itself is a finding, not a
    build break."""
    if not (ROOT / "analysis" / "v2_temporal_backtest.json").exists():
        pytest.skip("v2_temporal_backtest.json not built")
    validate._validate_v2_temporal_backtest()
    assert validate._failures == [], validate._failures


def test_validate_v2_placebo_passes_on_live_file():
    """The placebo gate's STRUCTURE passes even when its PASS_CONDITION fails.
    Whether the model's residuals actually pass the honesty test is reported,
    not asserted — a downgrade trigger is not a build break."""
    if not (ROOT / "analysis" / "v2_placebo.json").exists():
        pytest.skip("v2_placebo.json not built")
    validate._validate_v2_placebo()
    assert validate._failures == [], validate._failures


def test_validate_v2_placebo_flags_missing_pass_condition(tmp_path, monkeypatch):
    """A placebo file without pass_condition fails the structural gate."""
    (tmp_path / "analysis").mkdir()
    p = tmp_path / "analysis" / "v2_placebo.json"
    p.write_text(json.dumps({
        "treated_corridor": {"transaction_count": 100, "outcodes": []},
        "placebo_corridor": {"transaction_count": 100, "outcodes": [],
                             "mean_residual_ci_95": [-100, 100]},
        # pass_condition omitted
        "matching": {}, "bootstrap": {},
    }))
    monkeypatch.setattr(validate, "ROOT", tmp_path)
    validate._validate_v2_placebo()
    assert any("pass_condition" in f for f in validate._failures), \
        validate._failures


# ----- v2_predictions failure modes --------------------------------------

def test_validate_v2_predictions_missing_file_is_noted_not_failed(tmp_path,
                                                                   monkeypatch):
    """An absent parquet is a 'note' (build not run yet), not a FAIL."""
    monkeypatch.setattr(validate, "DATA", tmp_path)
    validate._validate_v2_predictions()
    assert validate._failures == []  # missing -> skip, not fail


def test_validate_v2_predictions_flags_too_few_rows(tmp_path, monkeypatch):
    df = pd.DataFrame({
        "transaction_id": ["{T1}"], "outcode": ["SW1A"],
        "price_per_sqm": [5000.0], "predicted_price_per_sqm": [4800.0],
        "residual": [200.0], "residual_pct": [0.04], "fold": [0], "year": [2020],
    })
    p = tmp_path / "v2_predictions.parquet"
    duckdb.from_df(df).write_parquet(str(p))
    monkeypatch.setattr(validate, "DATA", tmp_path)
    validate._validate_v2_predictions()
    assert any("only" in f and "rows" in f for f in validate._failures), \
        validate._failures


def test_validate_v2_predictions_flags_missing_fold(tmp_path, monkeypatch):
    """Missing fold IDs (CV silently dropped a fold) must fail the gate."""
    rows = []
    for i in range(validate.V2_PREDICTIONS_MIN_ROWS + 1):
        # All rows in fold 0 — folds 1..4 missing.
        rows.append(("{T}" + str(i), "SW1A", 5000.0, 4800.0, 200.0, 0.04, 0, 2020))
    df = pd.DataFrame(rows, columns=[
        "transaction_id", "outcode", "price_per_sqm",
        "predicted_price_per_sqm", "residual", "residual_pct", "fold", "year"])
    p = tmp_path / "v2_predictions.parquet"
    duckdb.from_df(df).write_parquet(str(p))
    monkeypatch.setattr(validate, "DATA", tmp_path)
    validate._validate_v2_predictions()
    assert any("folds" in f for f in validate._failures), validate._failures


# ----- v2_model_metrics failure modes ------------------------------------

def test_validate_v2_model_metrics_flags_ape_ceiling(tmp_path, monkeypatch):
    """A fold with median APE above the ceiling fails the gate."""
    p = tmp_path / "v2_model_metrics.json"
    p.write_text(json.dumps({
        "folds": [
            {"fold": i, "median_ape": 0.50 if i == 0 else 0.15,  # fold 0 spikes
             "mean_ape": 0.30, "n_train": 100, "n_test": 100}
            for i in range(5)
        ],
    }))
    monkeypatch.setattr(validate, "ROOT", tmp_path)
    # Need analysis/ subdir
    (tmp_path / "analysis").mkdir()
    (tmp_path / "analysis" / "v2_model_metrics.json").write_text(p.read_text())
    validate._validate_v2_model_metrics()
    assert any("ceiling" in f for f in validate._failures), validate._failures


def test_validate_v2_model_metrics_flags_wrong_fold_count(tmp_path, monkeypatch):
    """3-fold result (instead of 5) fails the gate."""
    (tmp_path / "analysis").mkdir()
    p = tmp_path / "analysis" / "v2_model_metrics.json"
    p.write_text(json.dumps({
        "folds": [{"fold": i, "median_ape": 0.15, "n_train": 100, "n_test": 100}
                  for i in range(3)],
    }))
    monkeypatch.setattr(validate, "ROOT", tmp_path)
    validate._validate_v2_model_metrics()
    assert any("5 folds" in f for f in validate._failures), validate._failures


# ----- v2_residual_surface failure modes ---------------------------------

def test_validate_v2_residual_surface_flags_outlier_hex(tmp_path, monkeypatch):
    """A hex centroid outside LON_BOX (e.g. Manchester) fails the gate."""
    df = pd.DataFrame({
        "h3": ["881f1d4dabfffff"],  # arbitrary string
        "n": [50],
        "mean_residual": [100.0], "median_residual": [80.0],
        "std_residual": [200.0],
        "mean_residual_pct": [0.05], "median_residual_pct": [0.04],
        "lat": [53.5],  # Manchester latitude
        "lng": [-2.0],
        "boundary_lat": [[53.5, 53.5, 53.5, 53.5, 53.5, 53.5]],
        "boundary_lng": [[-2.0, -2.0, -2.0, -2.0, -2.0, -2.0]],
    })
    p = tmp_path / "v2_residual_surface.parquet"
    duckdb.from_df(df).write_parquet(str(p))
    monkeypatch.setattr(validate, "DATA", tmp_path)
    validate._validate_v2_residual_surface()
    assert any("outside LON_BOX" in f for f in validate._failures), \
        validate._failures


# ----- v2_spreg failure modes --------------------------------------------

def test_validate_v2_spreg_flags_missing_model(tmp_path, monkeypatch):
    """A coef file missing GM_Lag (the spatial-lag model) fails the gate."""
    (tmp_path / "analysis").mkdir()
    p = tmp_path / "analysis" / "v2_spreg_coefficients.json"
    p.write_text(json.dumps({
        "models": {
            "ols": {"r2": 0.7, "coefficients": [{"name": "intercept", "coef": 1.0}]},
            # gm_lag missing
            "gm_error": {"pseudo_r2": 0.5, "coefficients": [
                {"name": "intercept", "coef": 1.0}]},
        },
    }))
    monkeypatch.setattr(validate, "ROOT", tmp_path)
    validate._validate_v2_spreg_coefficients()
    assert any("gm_lag" in f for f in validate._failures), validate._failures


# ----- build_v2_model helpers --------------------------------------------

def test_build_v2_model_assign_spatial_folds_assigns_every_outcode():
    """assign_spatial_folds must put every outcode in exactly one fold."""
    # Synthetic: 30 outcodes spread across London
    txns = pd.DataFrame({
        "transaction_id": [f"{{T{i}}}" for i in range(60)],
        "outcode": [f"FX{i%30}" for i in range(60)],  # 30 distinct outcodes
        # Other PPD columns the build expects downstream
        "price_per_sqm": [4000.0 + i for i in range(60)],
        "year": [2020] * 60,
    })
    centroids = {
        f"FX{i}": {
            # spread across (51.3, 51.7) × (-0.4, 0.2) — wider than 5 km blocks
            "lat": 51.3 + (i // 6) * 0.08,
            "lng": -0.4 + (i % 6) * 0.10,
        }
        for i in range(30)
    }
    out = build_v2_model.assign_spatial_folds(txns, centroids)
    assert "fold" in out.columns
    assert set(out["fold"].unique()) <= set(range(build_v2_model.CV_N_SPLITS))
    # Every transaction got a fold.
    assert out["fold"].notna().all()
    # Same outcode -> same fold (spatial CV contract).
    by_outcode = out.groupby("outcode")["fold"].nunique()
    assert (by_outcode == 1).all(), "outcode appeared in multiple folds"


def test_build_v2_model_build_features_encodes_categoricals():
    """build_features must produce a numeric matrix usable by HistGB."""
    import numpy as np
    txns = pd.DataFrame({
        "property_type": ["F", "T", "D"],
        "old_new": ["N", "Y", "N"],
        "duration": ["L", "F", "F"],
        "epc_construction_age_band": ["1900-1929", "1900-1929", "1965-1975"],
        "epc_built_form": ["Semi-Detached", "Detached", None],  # NULL handled
        "epc_tenure": ["owner-occupied", "rental", "owner-occupied"],
        "epc_property_type": ["Flat", "House", "House"],
        "area": ["SW", "KT", "E"],  # V2-3 refit: postcode area as a category
        "year": [2020, 2021, 2018],
        "epc_current_energy_efficiency": [72, 60, 85],
        "epc_median_floor_area": [100.0, 80.0, 150.0],
        "epc_floor_area_disagreement_pct": [0.0, 0.05, 0.10],
        "epc_date_diff_days": [200, -50, 500],
        "lat": [51.5, 51.4, 51.6],
        "lng": [-0.1, 0.0, -0.2],
        # V2-3 refit: polynomial spatial features
        "lat_sq": [0.01, 0.01, 0.02],
        "lng_sq": [0.005, 0.0, 0.01],
        "lat_lng": [-0.005, 0.0, -0.012],
        "lat_cb": [0.001, 0.001, 0.003],
        "lng_cb": [-0.0001, 0.0, -0.0008],
        # V2-4-lite: distance to nearest station
        "dist_nearest_station_km": [1.5, 0.7, 2.3],
        # V2-4 proper: TfL Journey Planner journey-times to 8 destinations
        # × 2 times-of-day = 16 features, plus min+mean derived = 18 total.
        "jt_charing_cross_peak_min": [30, 25, 40],
        "jt_charing_cross_offpeak_min": [28, 23, 38],
        "jt_canary_wharf_peak_min": [45, 35, 55],
        "jt_canary_wharf_offpeak_min": [42, 33, 52],
        "jt_stratford_peak_min": [50, 40, 60],
        "jt_stratford_offpeak_min": [48, 38, 58],
        "jt_kings_cross_peak_min": [35, 28, 42],
        "jt_kings_cross_offpeak_min": [33, 26, 40],
        "jt_liverpool_street_peak_min": [40, 30, 45],
        "jt_liverpool_street_offpeak_min": [38, 28, 43],
        "jt_paddington_peak_min": [25, 35, 50],
        "jt_paddington_offpeak_min": [23, 33, 48],
        "jt_hammersmith_peak_min": [40, 50, 30],
        "jt_hammersmith_offpeak_min": [38, 48, 28],
        "jt_waterloo_peak_min": [28, 22, 38],
        "jt_waterloo_offpeak_min": [26, 20, 36],
        "jt_min_peak_min": [25, 22, 30],
        "jt_mean_peak_min": [36.6, 33.1, 45.0],
        "price_per_sqm": [5000.0, 4500.0, 6000.0],
    })
    X, y, _enc = build_v2_model.build_features(txns)
    # 8 cat + (13 V2-3-refit numerics) + 18 V2-4 journey-time numerics = 39 cols
    assert X.shape == (3, 39), f"got {X.shape}"
    # y returns floats
    assert y.dtype == np.float64
    # Categoricals are integer-encoded
    assert X[build_v2_model.CAT_FEATURES].dtypes.apply(
        lambda d: d.kind == "i").all()
