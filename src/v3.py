#!/usr/bin/env python3
"""
src/v3.py — V3-0 shared module.

The methodological foundation of V3. Mirrors src/ppd.py's role for V2.
Every V3 build script imports from here.

Design constraints adopted from /plan-eng-review (2026-05-28):

  D3 narrowed (post-outside-voice T2):
    Anchor each event on its announcement date. The formal test is a
    single pre-registered DiD step test (announce ± 3y window), no
    AIC race across multiple candidate dates. Bai-Perron break detection
    runs as EXPLORATORY only for the dashboard, not in the test.

  D4 narrowed (post-outside-voice T3):
    Synthetic-control-style DONOR SELECTION only (single nearest-neighbour
    matched control per treated outcode, restricted to same TfL TTWA).
    No full SC weight optimisation — Abadie's method overfits at n=6.

  D12 (V3-0 T1 outcome):
    The hard-radius 1km cutoff is BANDWIDTH-FRAGILE. Treated outcodes
    are now defined by a CONTINUOUS Gaussian distance-decay weight from
    treated stations (treated_weight_for). σ=1.0 km default. Outcodes
    with weight < 0.01 are excluded from the panel (sparsity cutoff).

  Outside-voice T4:
    Bai-Perron / DiD step detection runs on the (treated − matched-control)
    DIFFERENCE series, not on the treated series alone. Otherwise the
    detector fires on the 2008 crash, 2012 Olympics, Brexit, COVID.

  Outside-voice T5:
    The price series is in LOG-REAL £/m² (nominal deflated by CPI from
    data/cpi.csv). Otherwise decay-on-delay parameters absorb inflation
    drift.

  Outside-voice T8:
    Sample splitting — Bai-Perron break detection (descriptive) runs on
    1995-2010; the DiD step test (inferential) runs on 2010-2026. Five of
    6 v3_usable events have their announce date in 2003-2010 so the split
    is feasible.

Module layout:
  Section A: data loaders (EventPanel, CPI, price series)
  Section B: distance-decay weighting (the bandwidth-fragile fix)
  Section C: matched-control selection (donor pool, TTWA-restricted)
  Section D: parallel-trends pre-period gate
  Section E: DiD step test (the formal V3-1 test)
  Section F: Bai-Perron break detection (exploratory, for dashboard)
  Section G: decay-on-delay fit (exponential post-step)
  Section H: lag_estimate helper
"""
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
EVENTS = ROOT / "data" / "events.json"
CPI_CSV = ROOT / "data" / "cpi.csv"
CENTROIDS = ROOT / "data" / "outcode_centroids.json"

# ---- knobs (locked at V3 plan-eng-review) --------------------------------

DEFAULT_SIGMA_KM = 1.0          # Gaussian decay scale for treated_weight_for
SPARSITY_CUTOFF = 0.01          # outcodes with weight < this are dropped
DID_WINDOW_YEARS = 3            # ±3y around announce date for the formal test
SAMPLE_SPLIT_YEAR = 2010        # break detection on <2010, DiD test on >=2010
N_PERMUTATIONS = 1000           # DiD step test inference
RNG_SEED = 42

# Bai-Perron is exploratory only; min segment length 24 months avoids
# flagging single-quarter noise as a structural break.
BAI_PERRON_MIN_SEGMENT_MONTHS = 24


# ============================================================================
# Section A: data loaders
# ============================================================================

@dataclass(frozen=True)
class Event:
    """One row from data/events.json plus derived fields."""
    id: str
    name: str
    kind: str
    announce_date: str
    credibility_trigger_date: str
    opening_date: str
    v3_usable: bool
    currently_pending: bool
    tfl_ttwa: str
    treated_stations: list           # list[{"name", "lat", "lng", "kind", "outcode"}]
    treated_outcodes: list           # hand-curated, for V2-3 back-compat
    notes: str = ""
    construction_milestones: dict = None  # V4-1; see data/events.json

    @property
    def announce_year(self) -> int:
        return int(self.announce_date[:4])

    @property
    def opening_year(self) -> int:
        return int(self.opening_date[:4])

    @property
    def construction_visible_date(self) -> str | None:
        """V4-1: when did construction become physically visible at street level?
        This is the V1 Abbey Wood / V3-2 dashboard finding's actual price-step
        anchor. None for currently_pending events.
        """
        if not self.construction_milestones:
            return None
        cv = self.construction_milestones.get("construction_visible")
        if cv is None or (isinstance(cv, dict) and cv.get("date") is None):
            return None
        return cv["date"] if isinstance(cv, dict) else cv


class EventPanel:
    """
    Loads + filters events.json. Provides per-event lookups.

    Usage:
        panel = EventPanel.load()
        for ev in panel.v3_usable():
            ...
    """

    def __init__(self, events: list):
        self._events = events

    @classmethod
    def load(cls, path: Path = EVENTS) -> "EventPanel":
        doc = json.loads(path.read_text())
        events = []
        for raw in doc["events"]:
            events.append(Event(
                id=raw["id"],
                name=raw["name"],
                kind=raw["kind"],
                announce_date=raw["dates"]["announcement"],
                credibility_trigger_date=raw["dates"]["credibility_trigger"],
                opening_date=raw["dates"]["opening"],
                v3_usable=raw.get("v3_usable", False),
                currently_pending=raw.get("currently_pending", False),
                tfl_ttwa=raw.get("tfl_ttwa", ""),
                treated_stations=raw.get("treated_stations", []),
                treated_outcodes=raw.get("treated_outcodes", []),
                notes=raw.get("notes", ""),
                construction_milestones=raw.get("construction_milestones"),
            ))
        return cls(events)

    def all(self):
        return list(self._events)

    def v3_usable(self):
        """Events used in the formal V3-1 test (announce date >= PPD start)."""
        return [e for e in self._events if e.v3_usable]

    def currently_pending(self):
        """Events shown in the V3-2 dashboard, NOT in the formal test."""
        return [e for e in self._events if e.currently_pending]

    def get(self, event_id: str) -> Event:
        for e in self._events:
            if e.id == event_id:
                return e
        raise KeyError(event_id)


def load_cpi(path: Path = CPI_CSV) -> dict:
    """
    Returns {(year, month): index_value} for the ONS CPI series.
    Used to deflate nominal £/m² to log-real units.
    """
    out = {}
    with path.open() as f:
        rdr = csv.DictReader(f)
        for row in rdr:
            y, m = row["year_month"].split("-")
            out[(int(y), int(m))] = float(row["cpi_index_2015"])
    return out


def deflate_to_real(price_per_sqm: float, year: int, month: int,
                    cpi: dict, base_year: int = 2020) -> float:
    """
    Convert nominal £/m² to real £/m² using CPI.

    Real = nominal * (CPI_base / CPI_current). Returns NaN if either CPI
    value is missing.

    base_year=2020 means real prices are denominated in "2020 £/m²". The
    base year choice doesn't affect ratios / growth rates, only absolute
    levels — pick anything sensible.
    """
    cpi_now = cpi.get((year, month))
    # Anchor to mid-year (July) of the base year as a stable reference.
    cpi_base = cpi.get((base_year, 7))
    if cpi_now is None or cpi_base is None or cpi_now == 0:
        return float("nan")
    return price_per_sqm * (cpi_base / cpi_now)


# ============================================================================
# Section B: distance-decay weighting (D12 — the bandwidth-fragile fix)
# ============================================================================

def haversine_km(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    """Great-circle distance in km. Scalar."""
    R = 6371.0088
    la1 = math.radians(lat1); la2 = math.radians(lat2)
    dla = math.radians(lat2 - lat1); dln = math.radians(lng2 - lng1)
    a = math.sin(dla / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin(dln / 2) ** 2
    return 2 * R * math.asin(math.sqrt(a))


def gaussian_weight(distance_km: float, sigma_km: float) -> float:
    """
    Gaussian distance-decay weight: w(d) = exp(-d² / (2σ²)).

    Chosen because:
    - Smooth (no discontinuity at any radius)
    - Decays fast enough that distant outcodes don't dilute the test
      (w(2σ) ≈ 0.14; w(3σ) ≈ 0.01)
    - σ has a natural interpretation: the radius at which weight = e^(-0.5)
      ≈ 0.61
    """
    return math.exp(-(distance_km ** 2) / (2 * sigma_km ** 2))


def treated_weight_for(outcode_centroid: tuple, event: Event,
                       sigma_km: float = DEFAULT_SIGMA_KM) -> float:
    """
    Continuous treatment weight for one outcode under one event.

    Returns max over the event's treated stations of
        gaussian_weight(haversine(station, outcode_centroid), sigma_km).

    outcode_centroid: (lat, lng) tuple.

    The MAX (not sum) is the right aggregator: an outcode treated by 1
    nearby station + 5 distant ones should get the same weight as if only
    the nearby station existed. Summing would over-credit overlap.
    """
    lat, lng = outcode_centroid
    best = 0.0
    for st in event.treated_stations:
        d = haversine_km(lat, lng, st["lat"], st["lng"])
        w = gaussian_weight(d, sigma_km)
        if w > best:
            best = w
    return best


def treated_outcomes_for(event: Event, centroids: dict,
                          sigma_km: float = DEFAULT_SIGMA_KM,
                          cutoff: float = SPARSITY_CUTOFF) -> dict:
    """
    Returns {outcode: weight} for the given event.

    Outcodes with weight < `cutoff` are excluded (sparsity gate).
    """
    out = {}
    for oc, c in centroids.items():
        w = treated_weight_for((c["lat"], c["lng"]), event, sigma_km)
        if w >= cutoff:
            out[oc] = w
    return out


# ============================================================================
# Section C: matched-control selection (donor pool, TTWA-restricted)
# ============================================================================

def matched_control_for(treated_outcode: str, event: Event, centroids: dict,
                         pre_series: dict,
                         exclude_outcodes: set = None) -> Optional[str]:
    """
    Returns the single nearest-neighbour matched control outcode for the
    given treated outcode under the given event.

    Match criteria (in order):
      1. NOT in any event's treated set (weight < cutoff for ALL events)
      2. In the same TfL TTWA as the event (if event.tfl_ttwa is set)
      3. Nearest by pre-period price-level + slope (z-scored Euclidean)

    pre_series: dict[outcode, (mean_log_price, slope)] computed once by the
    caller from the pre-treatment window.

    exclude_outcodes: extra outcodes to skip (e.g. already used as controls
    for another treated outcode in this event, to avoid donor-pool re-use).

    Returns None if no eligible donor exists.
    """
    if treated_outcode not in pre_series:
        return None
    # `centroids` parameter is reserved for future TTWA-restriction work
    # (D4 narrowed). For now, matching is on pre-period level + slope only.

    excluded = set(exclude_outcodes or set())
    excluded.add(treated_outcode)

    # Treated outcode's pre-period statistics
    t_level, t_slope = pre_series[treated_outcode]

    # Candidate donors: all outcodes with pre_series defined, not excluded
    candidates = []
    for oc, (level, slope) in pre_series.items():
        if oc in excluded:
            continue
        candidates.append((oc, level, slope))

    if not candidates:
        return None

    # Z-score the level + slope features across the full candidate pool
    levels = np.array([c[1] for c in candidates])
    slopes = np.array([c[2] for c in candidates])
    level_mu, level_sd = levels.mean(), levels.std(ddof=0) or 1.0
    slope_mu, slope_sd = slopes.mean(), slopes.std(ddof=0) or 1.0

    # Distance from treated outcode in z-space
    t_z_level = (t_level - level_mu) / level_sd
    t_z_slope = (t_slope - slope_mu) / slope_sd

    best_oc, best_d = None, float("inf")
    for oc, level, slope in candidates:
        z_level = (level - level_mu) / level_sd
        z_slope = (slope - slope_mu) / slope_sd
        d = math.sqrt((z_level - t_z_level) ** 2 + (z_slope - t_z_slope) ** 2)
        if d < best_d:
            best_d, best_oc = d, oc

    return best_oc


def compute_pre_series_stats(price_series_by_oc: dict, pre_end_date: str) -> dict:
    """
    For each outcode, compute (mean_log_price, slope) over the pre-treatment
    window — used as the matching features for matched_control_for.

    price_series_by_oc: dict[outcode, list[(year, month, log_real_price)]]
                        sorted ascending.
    pre_end_date: ISO date string; only obs strictly before this are used.

    slope is the OLS slope of log_real_price vs. (year + month/12) in the
    pre-period — a "did this outcode trend up or down" feature.
    """
    pre_end_y = int(pre_end_date[:4])
    pre_end_m = int(pre_end_date[5:7])

    out = {}
    for oc, series in price_series_by_oc.items():
        pre = [(y, m, p) for (y, m, p) in series
               if (y, m) < (pre_end_y, pre_end_m) and not math.isnan(p)]
        if len(pre) < 24:  # need >= 2 years of pre-data for a slope
            continue
        ts = np.array([y + (m - 1) / 12.0 for (y, m, _) in pre])
        ps = np.array([p for (_, _, p) in pre])
        slope, intercept = np.polyfit(ts, ps, 1)
        out[oc] = (float(ps.mean()), float(slope))
    return out


# ============================================================================
# Section D: parallel-trends pre-period gate
# ============================================================================

def parallel_trends_test(treated_series: list, control_series: list,
                          pre_end_date: str, alpha: float = 0.05) -> dict:
    """
    Pre-period parallel-trends test: do the treated and control series
    have indistinguishable trends BEFORE the announcement date?

    DiD's identifying assumption. If treated and control drift apart even
    BEFORE the announcement, the DiD step at announcement can't be
    attributed to the announcement.

    Test: regress log_real_price on (time, treated_dummy, time × treated)
    over the pre-period. The interaction coefficient (slope difference)
    must NOT be significant at p < alpha.

    Returns:
        {
          "passes": bool,
          "slope_treated": float,
          "slope_control": float,
          "slope_diff": float,
          "p_value": float,    # of slope_diff
          "n_obs_treated": int,
          "n_obs_control": int,
        }
    """
    pre_end_y = int(pre_end_date[:4])
    pre_end_m = int(pre_end_date[5:7])

    def _pre(series):
        return [(y, m, p) for (y, m, p) in series
                if (y, m) < (pre_end_y, pre_end_m) and not math.isnan(p)]

    t_pre = _pre(treated_series)
    c_pre = _pre(control_series)
    if len(t_pre) < 24 or len(c_pre) < 24:
        return {
            "passes": False, "slope_treated": float("nan"),
            "slope_control": float("nan"), "slope_diff": float("nan"),
            "p_value": float("nan"), "n_obs_treated": len(t_pre),
            "n_obs_control": len(c_pre),
        }

    t_ts = np.array([y + (m - 1) / 12.0 for (y, m, _) in t_pre])
    t_ps = np.array([p for (_, _, p) in t_pre])
    c_ts = np.array([y + (m - 1) / 12.0 for (y, m, _) in c_pre])
    c_ps = np.array([p for (_, _, p) in c_pre])

    # OLS on stacked panel: y = a + b·time + c·treated + d·(time × treated)
    # d is the slope difference; we want its p-value under H0: d = 0.
    n_t, n_c = len(t_pre), len(c_pre)
    y = np.concatenate([t_ps, c_ps])
    time = np.concatenate([t_ts, c_ts])
    treated_dummy = np.concatenate([np.ones(n_t), np.zeros(n_c)])
    interaction = time * treated_dummy
    X = np.column_stack([np.ones(n_t + n_c), time, treated_dummy, interaction])

    # OLS coefficients
    beta, residuals_ssr, *_ = np.linalg.lstsq(X, y, rcond=None)
    # Standard error of beta[3] (interaction = slope difference)
    n = n_t + n_c; k = X.shape[1]
    sigma2 = float(((y - X @ beta) ** 2).sum() / (n - k))
    cov = sigma2 * np.linalg.inv(X.T @ X)
    se_d = math.sqrt(cov[3, 3])
    t_stat = beta[3] / se_d if se_d > 0 else 0.0
    # Two-sided p-value from t-distribution (large df → normal approx OK)
    from scipy.stats import t as student_t
    p = 2 * (1 - student_t.cdf(abs(t_stat), df=n - k))

    return {
        "passes": p > alpha,
        "slope_treated": float(beta[1] + beta[3]),
        "slope_control": float(beta[1]),
        "slope_diff": float(beta[3]),
        "p_value": float(p),
        "n_obs_treated": n_t,
        "n_obs_control": n_c,
    }


# ============================================================================
# Section E: DiD step test (the formal V3-1 test)
# ============================================================================

def did_step_test(treated_series: list, control_series: list,
                   anchor_date: str, window_years: int = DID_WINDOW_YEARS,
                   n_permutations: int = N_PERMUTATIONS,
                   rng_seed: int = RNG_SEED) -> dict:
    """
    Single pre-registered DiD step test. THE FORMAL V3-1 TEST.

    Tests H0: the announcement date does not coincide with a step in the
    (treated − control) difference series.

    Method:
      1. Take observations within ±window_years of anchor_date.
      2. Construct difference series d_t = treated_t - control_t.
      3. Define step = mean(d[t > anchor]) - mean(d[t < anchor]).
      4. Permutation test: shuffle the post/pre labels under the null,
         recompute step on each shuffle, compute two-sided p-value.

    Returns:
        {
          "step_magnitude": float,      # in log-real-price units; multiply
                                        # by 100 for approx % change
          "step_magnitude_pct": float,  # 100 * (exp(step) - 1)
          "p_value": float,
          "passes": bool,               # p < 0.05 AND step > 0
          "n_obs_pre": int,
          "n_obs_post": int,
        }
    """
    anchor_y = int(anchor_date[:4])
    anchor_m = int(anchor_date[5:7])
    anchor_t = anchor_y + (anchor_m - 1) / 12.0

    # Build difference series within the window
    t_dict = {(y, m): p for (y, m, p) in treated_series if not math.isnan(p)}
    c_dict = {(y, m): p for (y, m, p) in control_series if not math.isnan(p)}
    pairs = []
    for (y, m), tp in t_dict.items():
        if (y, m) not in c_dict:
            continue
        t = y + (m - 1) / 12.0
        if abs(t - anchor_t) <= window_years:
            d = tp - c_dict[(y, m)]
            pairs.append((t, d))

    if len(pairs) < 12:  # need at least a year of paired obs
        return {
            "step_magnitude": float("nan"),
            "step_magnitude_pct": float("nan"),
            "p_value": float("nan"),
            "passes": False,
            "n_obs_pre": 0,
            "n_obs_post": 0,
        }

    pairs.sort()
    times = np.array([p[0] for p in pairs])
    diffs = np.array([p[1] for p in pairs])
    is_post = times >= anchor_t

    n_pre, n_post = int((~is_post).sum()), int(is_post.sum())
    if n_pre < 6 or n_post < 6:
        return {
            "step_magnitude": float("nan"),
            "step_magnitude_pct": float("nan"),
            "p_value": float("nan"),
            "passes": False,
            "n_obs_pre": n_pre,
            "n_obs_post": n_post,
        }

    observed_step = float(diffs[is_post].mean() - diffs[~is_post].mean())

    # Permutation test
    rng = np.random.default_rng(rng_seed)
    labels = is_post.copy()
    n_extreme = 0
    for _ in range(n_permutations):
        rng.shuffle(labels)
        s = diffs[labels].mean() - diffs[~labels].mean()
        if abs(s) >= abs(observed_step):
            n_extreme += 1
    p = (n_extreme + 1) / (n_permutations + 1)

    return {
        "step_magnitude": observed_step,
        "step_magnitude_pct": float((math.exp(observed_step) - 1) * 100),
        "p_value": float(p),
        "passes": bool(p < 0.05 and observed_step > 0),
        "n_obs_pre": n_pre,
        "n_obs_post": n_post,
    }


# ============================================================================
# Section F: Bai-Perron break detection (EXPLORATORY only, for dashboard)
# ============================================================================

def bai_perron_break(difference_series: list, max_breaks: int = 2,
                      min_segment_months: int = BAI_PERRON_MIN_SEGMENT_MONTHS
                      ) -> list:
    """
    EXPLORATORY structural-break detection for the dashboard. NOT used in
    the formal test (per outside-voice T2: AIC across multiple dates is
    forking paths; Bai-Perron is descriptive only).

    Uses the binary-segmentation heuristic on the cumulative-sum series.
    Returns a list of (year, month) break candidates, up to max_breaks.

    Implementation: at each candidate split point, compute the t-statistic
    of the difference-of-means between the two halves. Take the highest-|t|
    split, recurse on each half until max_breaks reached.

    This is intentionally simple — for the dashboard's "here is where the
    series appears to break, exploratory" annotations only. The formal
    inference happens in did_step_test, which uses a single pre-registered
    anchor date and a proper permutation test.

    difference_series: list[(year, month, value)] sorted ascending.
    """
    series = [(y, m, v) for (y, m, v) in difference_series if not math.isnan(v)]
    if len(series) < 2 * min_segment_months:
        return []

    values = np.array([v for (_, _, v) in series])
    times = [(y, m) for (y, m, _) in series]

    def best_split(lo, hi):
        """Best split index in [lo+min_seg, hi-min_seg). Returns (idx, |t|)."""
        if hi - lo < 2 * min_segment_months:
            return None, 0.0
        best_idx, best_t = None, 0.0
        for i in range(lo + min_segment_months, hi - min_segment_months + 1):
            left = values[lo:i]
            right = values[i:hi]
            mu_l, mu_r = left.mean(), right.mean()
            sd_l, sd_r = left.std(ddof=1) or 1e-9, right.std(ddof=1) or 1e-9
            t = (mu_r - mu_l) / math.sqrt(sd_l ** 2 / len(left) + sd_r ** 2 / len(right))
            if abs(t) > abs(best_t):
                best_idx, best_t = i, t
        return best_idx, abs(best_t)

    # Top-level split
    candidates = []
    idx, t = best_split(0, len(values))
    if idx is None:
        return []
    candidates.append((times[idx], t, idx))

    # Recurse if we want more
    if max_breaks > 1:
        for (lo, hi) in [(0, idx), (idx, len(values))]:
            sub_idx, sub_t = best_split(lo, hi)
            if sub_idx is not None and sub_t > 2.0:  # crude significance cut
                candidates.append((times[sub_idx], sub_t, sub_idx))

    # Sort by time, return just (year, month) — drop the t-stat which is
    # exploratory only
    candidates.sort(key=lambda c: c[2])
    return [c[0] for c in candidates[:max_breaks]]


# ============================================================================
# Section G: decay-on-delay fit (exponential post-step)
# ============================================================================

def decay_on_delay_fit(post_step_series: list, step_date: str,
                       opening_date: str = None) -> dict:
    """
    Fit a parametric exponential decay model on the post-step series.

    Captures the Abbey Wood pattern: a step appears at the credibility-
    triggered date, then DECAYS as opening dates slip and the market loses
    confidence.

    Model: d(t) = step_magnitude * exp(-decay_rate * (t - step_date_t))

    Where d(t) is the (treated - control) difference at time t.

    Returns:
        {
          "step_magnitude": float,
          "decay_rate": float,        # per-year decay constant
          "half_life_years": float,
          "residual_premium": float,  # asymptotic d → 0 implied; report
                                      # mean of last 2 years as proxy
          "fit_rmse": float,
          "n_obs": int,
        }
    """
    series = [(y, m, v) for (y, m, v) in post_step_series if not math.isnan(v)]
    step_y, step_m = int(step_date[:4]), int(step_date[5:7])
    step_t = step_y + (step_m - 1) / 12.0

    post = [(y + (m - 1) / 12.0, v) for (y, m, v) in series
            if y + (m - 1) / 12.0 >= step_t]

    if len(post) < 12:
        return {
            "step_magnitude": float("nan"),
            "decay_rate": float("nan"),
            "half_life_years": float("nan"),
            "residual_premium": float("nan"),
            "fit_rmse": float("nan"),
            "n_obs": len(post),
        }

    times = np.array([t for (t, _) in post])
    values = np.array([v for (_, v) in post])
    dt = times - step_t

    # Linear fit of log|v| vs dt gives an exponential decay if |v| > 0 throughout.
    # For robustness against sign flips (decay can overshoot zero), use a
    # nonlinear fit via scipy.optimize.curve_fit on v(t) = A * exp(-k * dt).
    try:
        from scipy.optimize import curve_fit
        def model(t, A, k):
            return A * np.exp(-k * t)
        # Initial guesses: A = value at step, k = 0.1/yr
        p0 = [float(values[0]), 0.1]
        popt, _ = curve_fit(model, dt, values, p0=p0, maxfev=2000)
        A, k = float(popt[0]), float(popt[1])
        pred = model(dt, A, k)
        rmse = float(math.sqrt(((values - pred) ** 2).mean()))
        half_life = math.log(2) / k if k > 1e-6 else float("inf")
        # Residual premium: mean of last 2 years of post series
        last_2y = values[dt >= dt[-1] - 2]
        residual = float(last_2y.mean()) if len(last_2y) else float("nan")
        return {
            "step_magnitude": A,
            "decay_rate": k,
            "half_life_years": half_life,
            "residual_premium": residual,
            "fit_rmse": rmse,
            "n_obs": len(post),
        }
    except Exception:
        return {
            "step_magnitude": float("nan"),
            "decay_rate": float("nan"),
            "half_life_years": float("nan"),
            "residual_premium": float("nan"),
            "fit_rmse": float("nan"),
            "n_obs": len(post),
        }


# ============================================================================
# Section H: lag_estimate
# ============================================================================

def lag_estimate(announce_date: str, break_date: tuple) -> dict:
    """
    Lag from announce to empirical break (per-event, dashboard diagnostic).

    announce_date: ISO date string.
    break_date: (year, month) tuple from bai_perron_break.

    Returns:
        {
          "lag_years": float,    # break - announce (positive = break after announce)
          "lag_days": int,
        }
    """
    a_y = int(announce_date[:4])
    a_m = int(announce_date[5:7])
    a_t = a_y + (a_m - 1) / 12.0
    b_y, b_m = break_date
    b_t = b_y + (b_m - 1) / 12.0
    lag_y = b_t - a_t
    return {
        "lag_years": float(lag_y),
        "lag_days": int(round(lag_y * 365.25)),
    }
