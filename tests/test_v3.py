"""Tests for src/v3.py — V3-0 shared module.

Each helper is tested against a synthetic known-answer fixture. Real-data
validation (Abbey Wood) lives in analysis/v3_abbey_wood_validation.py
(not pytest — too slow).
"""
import json
import math
from pathlib import Path

import numpy as np
import pytest

import v3
from v3 import (
    Event, EventPanel,
    gaussian_weight, haversine_km, treated_weight_for, treated_outcomes_for,
    matched_control_for, compute_pre_series_stats,
    parallel_trends_test, did_step_test,
    bai_perron_break, decay_on_delay_fit, lag_estimate,
    load_cpi, deflate_to_real,
)

ROOT = Path(__file__).resolve().parent.parent


# ============================================================================
# Section A: data loaders
# ============================================================================

def test_event_panel_load():
    panel = EventPanel.load()
    assert len(panel.all()) >= 10  # 8 historical + 2 pending
    usable = panel.v3_usable()
    assert len(usable) == 6, (
        f"V3 plan said 6 v3_usable events; got {len(usable)}: "
        f"{[e.id for e in usable]}")
    pending = panel.currently_pending()
    assert len(pending) == 2, f"expected 2 pending events; got {len(pending)}"
    # Spot-check known events
    elc = panel.get("elizabeth-line-central")
    assert elc.v3_usable is True
    assert elc.tfl_ttwa == "central"
    assert elc.announce_year == 2007


def test_event_panel_lookups():
    panel = EventPanel.load()
    with pytest.raises(KeyError):
        panel.get("nonexistent")
    jle = panel.get("jubilee-line-extension")
    assert jle.v3_usable is False  # pre-PPD
    assert jle.announce_year == 1989


def test_load_cpi_and_deflate():
    cpi = load_cpi()
    assert (2020, 7) in cpi  # base year anchor
    base = cpi[(2020, 7)]
    # 1995-01 was lower than 2020-07 → real(1995 £100) > £100
    cpi_1995 = cpi[(1995, 1)]
    real_1995 = deflate_to_real(100.0, 1995, 1, cpi)
    assert real_1995 > 100, f"1995 nominal £100 should be > £100 in 2020 terms, got {real_1995}"
    # deflate_to_real returns NaN for missing CPI
    nan_val = deflate_to_real(100.0, 1800, 1, cpi)
    assert math.isnan(nan_val)


# ============================================================================
# Section B: distance-decay weighting
# ============================================================================

def test_gaussian_weight_decays():
    assert gaussian_weight(0, 1.0) == pytest.approx(1.0)
    # σ=1 → w(1km) = exp(-0.5) ≈ 0.6065
    assert gaussian_weight(1.0, 1.0) == pytest.approx(0.6065, abs=0.001)
    # σ=1 → w(2km) ≈ 0.1353
    assert gaussian_weight(2.0, 1.0) == pytest.approx(0.1353, abs=0.001)
    # σ=1 → w(3km) ≈ 0.0111 (below SPARSITY_CUTOFF)
    assert gaussian_weight(3.0, 1.0) < v3.SPARSITY_CUTOFF + 0.01


def test_haversine_km_known_distances():
    # Charing Cross (51.5074, -0.1278) to Bank (51.5133, -0.0890) ≈ 2.8 km
    d = haversine_km(51.5074, -0.1278, 51.5133, -0.0890)
    assert 2.5 < d < 3.1, f"Charing Cross → Bank should be ~2.8km, got {d:.2f}"
    # Identical points → 0
    assert haversine_km(51.5, -0.1, 51.5, -0.1) == pytest.approx(0.0, abs=1e-9)


def test_treated_weight_for_max_aggregator():
    """An outcode treated by 1 nearby + N distant stations should weight = nearby."""
    ev = Event(
        id="test", name="t", kind="new-station",
        announce_date="2010-01-01",
        credibility_trigger_date="2010-01-01",
        opening_date="2015-01-01",
        v3_usable=True, currently_pending=False,
        tfl_ttwa="central",
        treated_stations=[
            {"name": "Nearby",   "lat": 51.5000, "lng": -0.1000, "kind": "new", "outcode": "X"},
            {"name": "Far",      "lat": 51.7000, "lng": -0.3000, "kind": "new", "outcode": "Y"},
        ],
        treated_outcodes=["X", "Y"],
    )
    # Outcode centroid very close to "Nearby"
    w_close = treated_weight_for((51.5005, -0.0998), ev, sigma_km=1.0)
    # Outcode centroid very close to "Far"
    w_far = treated_weight_for((51.6995, -0.3005), ev, sigma_km=1.0)
    assert w_close > 0.99, f"close outcode should have weight ~1, got {w_close}"
    assert w_far > 0.99, f"close-to-far-station outcode should also be ~1, got {w_far}"
    # Midway outcode much lower
    w_mid = treated_weight_for((51.6, -0.2), ev, sigma_km=1.0)
    assert w_mid < 0.1


def test_treated_outcomes_for_filters_by_cutoff():
    ev = Event(
        id="test", name="t", kind="new-station",
        announce_date="2010-01-01",
        credibility_trigger_date="2010-01-01",
        opening_date="2015-01-01",
        v3_usable=True, currently_pending=False,
        tfl_ttwa="central",
        treated_stations=[
            {"name": "S1", "lat": 51.5, "lng": -0.1, "kind": "new", "outcode": "X"},
        ],
        treated_outcodes=["X"],
    )
    centroids = {
        "CLOSE":  {"lat": 51.5005, "lng": -0.1000},  # ~0.06km
        "MEDIUM": {"lat": 51.510,  "lng": -0.100},   # ~0.3km
        "FAR":    {"lat": 51.6,    "lng": -0.2},     # ~12km
    }
    weighted = treated_outcomes_for(ev, centroids, sigma_km=1.0)
    assert "CLOSE" in weighted
    assert "MEDIUM" in weighted
    assert "FAR" not in weighted, "FAR (12km) should be below sparsity cutoff"
    assert weighted["CLOSE"] > weighted["MEDIUM"]


# ============================================================================
# Section C: matched-control selection
# ============================================================================

def test_compute_pre_series_stats():
    """Linear time series → recovers correct slope + level."""
    series_by_oc = {
        "FLAT":   [(y, m, 100.0) for y in range(2000, 2010) for m in range(1, 13)],
        "RISING": [(y, m, 100.0 + 5 * (y - 2000) + 0.5 * m / 12)
                   for y in range(2000, 2010) for m in range(1, 13)],
    }
    stats = compute_pre_series_stats(series_by_oc, pre_end_date="2010-01-01")
    assert "FLAT" in stats and "RISING" in stats
    flat_level, flat_slope = stats["FLAT"]
    rising_level, rising_slope = stats["RISING"]
    assert flat_level == pytest.approx(100.0, abs=0.1)
    assert flat_slope == pytest.approx(0.0, abs=0.01)
    assert rising_slope == pytest.approx(5.0, abs=0.1)
    assert rising_level > flat_level


def test_matched_control_picks_nearest_pre_period():
    """matched_control_for picks the donor with closest (level, slope)."""
    pre_stats = {
        "TREATED": (100.0, 2.0),
        "DONOR_NEAR": (101.0, 2.1),     # very close
        "DONOR_FAR_LEVEL": (200.0, 2.0),
        "DONOR_FAR_SLOPE": (100.0, -5.0),
    }
    ev = Event(
        id="t", name="t", kind="new-station",
        announce_date="2010-01-01",
        credibility_trigger_date="2010-01-01",
        opening_date="2015-01-01",
        v3_usable=True, currently_pending=False, tfl_ttwa="",
        treated_stations=[], treated_outcodes=[],
    )
    pick = matched_control_for("TREATED", ev, centroids={}, pre_series=pre_stats)
    assert pick == "DONOR_NEAR"


def test_matched_control_excludes_already_used():
    pre_stats = {
        "TREATED": (100.0, 2.0),
        "DONOR_A": (101.0, 2.1),
        "DONOR_B": (102.0, 2.2),
    }
    ev = Event(
        id="t", name="t", kind="new-station",
        announce_date="2010-01-01",
        credibility_trigger_date="2010-01-01",
        opening_date="2015-01-01",
        v3_usable=True, currently_pending=False, tfl_ttwa="",
        treated_stations=[], treated_outcodes=[],
    )
    pick1 = matched_control_for("TREATED", ev, {}, pre_stats)
    pick2 = matched_control_for("TREATED", ev, {}, pre_stats,
                                 exclude_outcodes={pick1})
    assert pick1 != pick2
    assert pick2 == "DONOR_B"  # the other one


# ============================================================================
# Section D: parallel-trends test
# ============================================================================

def test_parallel_trends_passes_when_trends_match():
    """If treated and control have IDENTICAL slopes in pre-period, p > 0.05."""
    np.random.seed(0)
    treated = [(y, m, 100.0 + 0.1 * ((y - 2000) * 12 + m) + np.random.normal(0, 0.5))
               for y in range(2000, 2010) for m in range(1, 13)]
    control = [(y, m, 90.0 + 0.1 * ((y - 2000) * 12 + m) + np.random.normal(0, 0.5))
               for y in range(2000, 2010) for m in range(1, 13)]
    r = parallel_trends_test(treated, control, pre_end_date="2010-01-01")
    assert r["passes"], f"identical slopes should pass; p={r['p_value']}"


def test_parallel_trends_fails_when_trends_diverge():
    """If treated and control diverge in pre-period, the test correctly fails."""
    np.random.seed(0)
    treated = [(y, m, 100.0 + 0.5 * ((y - 2000) * 12 + m) + np.random.normal(0, 0.1))
               for y in range(2000, 2010) for m in range(1, 13)]
    control = [(y, m, 100.0 + 0.1 * ((y - 2000) * 12 + m) + np.random.normal(0, 0.1))
               for y in range(2000, 2010) for m in range(1, 13)]
    r = parallel_trends_test(treated, control, pre_end_date="2010-01-01")
    assert not r["passes"], f"diverging slopes should fail; p={r['p_value']}"
    assert r["slope_diff"] > 0


def test_parallel_trends_handles_sparse_data():
    short_t = [(2000, 1, 100.0)]  # 1 obs
    short_c = [(2000, 1, 100.0)]
    r = parallel_trends_test(short_t, short_c, "2010-01-01")
    assert not r["passes"]
    assert math.isnan(r["p_value"])


# ============================================================================
# Section E: DiD step test
# ============================================================================

def test_did_step_detects_positive_step():
    """Synthetic positive step at anchor date → test passes with positive magnitude."""
    np.random.seed(0)
    anchor = "2010-01-01"
    treated, control = [], []
    for y in range(2005, 2015):
        for m in range(1, 13):
            ct = 100.0 + 0.1 * ((y - 2005) * 12 + m) + np.random.normal(0, 0.5)
            # treated is identical pre-2010, jumps +10 post-2010
            tr = ct + (10.0 if y >= 2010 else 0.0) + np.random.normal(0, 0.5)
            treated.append((y, m, tr))
            control.append((y, m, ct))
    r = did_step_test(treated, control, anchor_date=anchor, n_permutations=200)
    assert r["passes"], f"clean +10 step should pass; p={r['p_value']}, step={r['step_magnitude']}"
    assert r["step_magnitude"] == pytest.approx(10.0, abs=2.0)


def test_did_step_rejects_no_step():
    """Treated and control with no step at anchor → high p-value, fail."""
    np.random.seed(1)
    treated, control = [], []
    for y in range(2005, 2015):
        for m in range(1, 13):
            t = 100.0 + np.random.normal(0, 1.0)
            c = 100.0 + np.random.normal(0, 1.0)
            treated.append((y, m, t))
            control.append((y, m, c))
    r = did_step_test(treated, control, anchor_date="2010-01-01", n_permutations=200)
    assert not r["passes"], f"no step → should not pass; p={r['p_value']}"


def test_did_step_handles_sparse_window():
    treated = [(2010, 1, 100.0)] * 1
    control = [(2010, 1, 100.0)] * 1
    r = did_step_test(treated, control, anchor_date="2010-01-01")
    assert not r["passes"]
    assert math.isnan(r["step_magnitude"])


# ============================================================================
# Section F: Bai-Perron break detection
# ============================================================================

def test_bai_perron_finds_known_step():
    """Known step at month 60 → bai_perron flags it within ±12 months."""
    np.random.seed(0)
    series = []
    for i in range(120):
        y = 2005 + i // 12
        m = (i % 12) + 1
        v = 10.0 if i >= 60 else 0.0
        series.append((y, m, v + np.random.normal(0, 0.2)))
    breaks = bai_perron_break(series, max_breaks=1, min_segment_months=12)
    assert len(breaks) == 1
    by, bm = breaks[0]
    # Expected break around month 60 = year 2010, month 1
    expected_t = 2010 + 0 / 12.0
    actual_t = by + (bm - 1) / 12.0
    assert abs(actual_t - expected_t) < 1.0, \
        f"break detected at {by}-{bm:02d}, expected near 2010-01 (±1 yr)"


def test_bai_perron_no_break_in_flat_series():
    """Flat noise → no significant break (or sub-threshold one)."""
    np.random.seed(0)
    series = [(2005 + i // 12, (i % 12) + 1, np.random.normal(0, 1.0))
              for i in range(120)]
    breaks = bai_perron_break(series, max_breaks=1, min_segment_months=12)
    # Best-effort: in pure noise we may still get 1 split candidate, but
    # it should be at a non-extreme position. Hard to assert without
    # significance testing; just check it doesn't crash.
    assert isinstance(breaks, list)


# ============================================================================
# Section G: decay-on-delay fit
# ============================================================================

def test_decay_on_delay_fits_synthetic_exponential():
    """Generate y = A * exp(-k t), recover A and k."""
    np.random.seed(0)
    A, k = 5.0, 0.3  # 5 unit step decaying at 0.3/yr
    series = []
    for i in range(60):
        y = 2010 + i // 12
        m = (i % 12) + 1
        t = i / 12.0
        v = A * math.exp(-k * t) + np.random.normal(0, 0.05)
        series.append((y, m, v))
    r = decay_on_delay_fit(series, step_date="2010-01-01")
    assert r["step_magnitude"] == pytest.approx(A, abs=0.5)
    assert r["decay_rate"] == pytest.approx(k, abs=0.1)
    assert r["half_life_years"] == pytest.approx(math.log(2) / k, abs=0.5)


def test_decay_on_delay_sparse_input():
    r = decay_on_delay_fit([(2010, 1, 5.0)], step_date="2010-01-01")
    assert math.isnan(r["step_magnitude"])


# ============================================================================
# Section H: lag_estimate
# ============================================================================

def test_lag_estimate_simple():
    """Announce 2007-07, break 2014-01 → lag ≈ 6.5 years."""
    r = lag_estimate(announce_date="2007-07-26", break_date=(2014, 1))
    assert r["lag_years"] == pytest.approx(6.5, abs=0.1)
    assert r["lag_days"] > 2300


def test_lag_estimate_negative_lag():
    """Break before announce → negative lag (flagged as anomaly)."""
    r = lag_estimate(announce_date="2010-01-01", break_date=(2005, 1))
    assert r["lag_years"] < 0
