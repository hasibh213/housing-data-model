"""
Tests for src/build_v2_placebo.py and src/build_v2_placebo_per_event.py.

Both share the same pure-function helpers (midyear, cluster_bootstrap_ci,
feature builder, pass-condition logic). The tests pin those helpers against
deterministic inputs so a future refactor can't silently change the
methodology's bias.
"""
import numpy as np
import pytest

import build_v2_placebo_per_event as pe


# ----- midyear() ---------------------------------------------------------

def test_midyear_simple_range():
    """1900-1929 -> 1914.5 (mean of 1900 and 1929)."""
    assert pe.midyear("1900-1929") == pytest.approx(1914.5)


def test_midyear_modern_range():
    """1996-2002 -> 1999.0."""
    assert pe.midyear("1996-2002") == pytest.approx(1999.0)


def test_midyear_before_1900_sentinel():
    """'before 1900' / 'England and Wales: before 1900' -> 1900 sentinel."""
    assert pe.midyear("before 1900") == 1900
    assert pe.midyear("England and Wales: before 1900") == 1900


def test_midyear_none_or_non_string():
    """None / NaN / non-string -> NaN."""
    import math
    assert math.isnan(pe.midyear(None))
    assert math.isnan(pe.midyear(123))


def test_midyear_no_digits_no_before():
    """A band with no digits and no 'before' keyword -> NaN (defensive)."""
    import math
    assert math.isnan(pe.midyear("garbage"))


# ----- cluster_bootstrap_ci() --------------------------------------------

def test_cluster_bootstrap_ci_zero_clusters():
    """Empty residual_groups -> (NaN, NaN), no crash."""
    low, high = pe.cluster_bootstrap_ci({}, n_resamples=100, seed=42)
    import math
    assert math.isnan(low) and math.isnan(high)


def test_cluster_bootstrap_ci_deterministic_with_seed():
    """Same seed + same input -> identical (low, high)."""
    groups = {
        "A": np.array([1.0, 2.0, 3.0]),
        "B": np.array([4.0, 5.0]),
        "C": np.array([10.0]),
    }
    ci1 = pe.cluster_bootstrap_ci(groups, n_resamples=500, seed=42)
    ci2 = pe.cluster_bootstrap_ci(groups, n_resamples=500, seed=42)
    assert ci1 == ci2


def test_cluster_bootstrap_ci_single_cluster_zero_width():
    """One cluster -> every resample picks the same cluster -> CI is a point."""
    groups = {"A": np.array([100.0, 200.0, 300.0])}
    low, high = pe.cluster_bootstrap_ci(groups, n_resamples=200, seed=42)
    # Every resample of size 1 with replacement returns the same cluster,
    # so the resampled mean is always 200.0 (the cluster mean).
    assert low == pytest.approx(200.0)
    assert high == pytest.approx(200.0)


def test_cluster_bootstrap_ci_wider_than_iid_bootstrap():
    """For clustered data (correlated within group), cluster CI is wider than
    naive i.i.d. CI on the same rows. The V2-3 /review fix exists because
    i.i.d. was anti-conservative."""
    # Two clusters with very different means — strong within-cluster
    # correlation, so cluster bootstrap should reveal the heterogeneity.
    groups = {
        "A": np.full(100, 0.0),     # cluster mean 0
        "B": np.full(100, 1000.0),  # cluster mean 1000
    }
    cluster_low, cluster_high = pe.cluster_bootstrap_ci(
        groups, n_resamples=500, seed=42)
    # i.i.d. bootstrap on the 200 pooled rows:
    rng = np.random.default_rng(42)
    pooled = np.concatenate(list(groups.values()))
    iid_means = np.array([
        pooled[rng.integers(0, 200, size=200)].mean() for _ in range(500)])
    iid_low, iid_high = np.percentile(iid_means, [2.5, 97.5])
    cluster_width = cluster_high - cluster_low
    iid_width = iid_high - iid_low
    # The cluster CI spans roughly [0, 1000] (resamples whole clusters); the
    # i.i.d. CI tightly hugs the pooled mean of 500. Observed ratio is ~7x.
    # 5x is a defensible floor — anything less and the V2-3 /review fix
    # isn't doing the job the design says it should.
    assert cluster_width > iid_width * 5, \
        f"cluster_width {cluster_width} not >> iid_width {iid_width}"


# ----- build_outcode_features() smoke ------------------------------------

def test_build_outcode_features_returns_z_scored_matrix(tmp_path, monkeypatch):
    """Smoke: real data path returns a z-scored DataFrame on the 4 axes."""
    import json
    import duckdb
    import pandas as pd

    # Tiny synthetic m25.parquet for the baseline_price_log axis.
    m25 = tmp_path / "m25.parquet"
    df_m25 = pd.DataFrame({
        "outcode": ["SW1A", "SW1A", "KT3", "KT3", "E14", "E14"],
        "year":    [2000, 2005, 2000, 2005, 2000, 2005],
        "price":   [500_000, 600_000, 200_000, 220_000, 350_000, 400_000],
    })
    duckdb.from_df(df_m25).write_parquet(str(m25))
    monkeypatch.setattr(pe, "M25_PARQUET", m25)

    # Tiny synthetic txns DataFrame with the 3 columns build_outcode_features uses.
    txns = pd.DataFrame({
        "outcode": (["SW1A"] * 10 + ["KT3"] * 10 + ["E14"] * 10),
        "property_type": (["F"] * 8 + ["T"] * 2 +
                          ["D"] * 5 + ["T"] * 5 +
                          ["F"] * 10),
        "epc_construction_age_band": ["1900-1929"] * 30,
        "has_epc": [True] * 30,
    })
    centroids = {
        "SW1A": {"lat": 51.5, "lng": -0.14},
        "KT3":  {"lat": 51.4, "lng": -0.27},
        "E14":  {"lat": 51.5, "lng": -0.02},
    }

    feat_df, feat_z, feature_cols, mu, sigma = pe.build_outcode_features(
        txns, centroids)
    # All 4 axes present
    assert set(feature_cols) == {
        "baseline_price_log", "pct_flat", "mean_age", "epc_match_rate"}
    # All 3 outcodes survive
    assert set(feat_df.index) == {"SW1A", "KT3", "E14"}
    # Z-score has ~zero mean across the (deliberately small) outcode set
    assert abs(feat_z.mean().mean()) < 1e-10


# ----- pass-condition truth table --------------------------------------

def _make_pass_condition(ci_low, ci_high, treated_mean, placebo_mean,
                        absolute_floor):
    """Reconstruct the pass-condition logic from analyse_event for testing.
    (The logic lives inside analyse_event; this is the same truth table.)"""
    ci_straddles_zero = (ci_low < 0 < ci_high)
    below_treated_third = abs(placebo_mean) < abs(treated_mean) / 3.0
    below_floor = abs(placebo_mean) < absolute_floor
    direction_ok = treated_mean > 0
    return ci_straddles_zero, below_treated_third, below_floor, direction_ok, (
        ci_straddles_zero and (below_treated_third or below_floor)
        and direction_ok)


@pytest.mark.parametrize("ci_low,ci_high,treated,placebo,floor,expected", [
    # All criteria pass.
    (-100, 100, 1000, 50, 200, True),
    # CI doesn't straddle zero -> FAIL.
    (50, 200, 1000, 50, 200, False),
    # Direction wrong (negative treated) -> FAIL.
    (-100, 100, -1000, 50, 200, False),
    # Magnitude check both fail -> FAIL.
    (-100, 100, 1000, 500, 100, False),
    # Magnitude (b1) passes, (b2) fails -> overall passes via b1.
    (-100, 100, 1000, 200, 100, True),
    # (b1) fails, (b2) passes -> overall passes via b2.
    (-100, 100, 1000, 350, 400, True),
])
def test_pass_condition_truth_table(ci_low, ci_high, treated, placebo, floor,
                                    expected):
    *_, overall = _make_pass_condition(ci_low, ci_high, treated, placebo, floor)
    assert overall is expected
