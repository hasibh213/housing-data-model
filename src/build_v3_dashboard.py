#!/usr/bin/env python3
"""
build_v3_dashboard.py — V3-2 (eyeball dashboard).

For each event (historical + currently-pending), assembles a viewing
panel showing the (treated mean) vs (matched-control mean) vs (difference)
log-real price trajectory, with vertical lines at every known date.

The user looks. The user forms a view. No formal claims.

Outside-voice's "minimum-viable approach": one notebook of careful hand-
inspection of treated-vs-matched-control trajectories told us more about
the V1 Abbey Wood case than V2-3's seven days of model-fitting. V3-2
extends that instinct to all 6 historical events + the 2 currently-pending
ones (Crossrail 2, Bakerloo southern extension).

Methodology pieces shown per event:
  - treated mean: arithmetic mean of log-real £/m² across treated outcodes
    (weight-averaged by distance-decay weight)
  - matched-control mean: arithmetic mean of log-real £/m² across the
    matched-control outcodes selected by v3.matched_control_for
  - difference: (treated_mean - control_mean) — the DiD "treatment effect"
    series under the parallel-trends assumption
  - Bai-Perron break candidates: EXPLORATORY structural-break markers on
    the difference series (max 2 per event)
  - vertical lines at announce / credibility_trigger / opening (if not
    speculative)
  - decay-on-delay fit: parametric exponential, only if a clear positive
    step is present in the difference series post-trigger

Output: web/v3_dashboard.json — one panel per event, payload-optimised
for inlining into web/m5.html.

Runtime: ~2-3 min (no permutation tests).
"""
import json
import math
import sys
import time
from pathlib import Path

import duckdb
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v3

ROOT = Path(__file__).resolve().parent.parent
M25_PARQUET = ROOT / "data" / "m25.parquet"
CENTROIDS = ROOT / "data" / "outcode_centroids.json"
EVENTS = ROOT / "data" / "events.json"
CPI_CSV = ROOT / "data" / "cpi.csv"
OUT = ROOT / "web" / "v3_dashboard.json"

# Coarsen monthly data to QUARTERLY for the dashboard (4 points/year × 30
# years × ~16 series = ~2K points per event). The page renders these as
# Chart.js line charts; monthly would be too dense visually.
QUARTERLY_AGGREGATION = True


def build_monthly_log_real_series(parquet_path, cpi, start_year=1995):
    """Same series-builder as build_v3_formal_test.py, for consistency."""
    df = duckdb.sql(f"""
        SELECT outcode, year, month(date) AS month,
               median(ln(CAST(price AS DOUBLE))) AS log_median_price
        FROM '{parquet_path}'
        WHERE year >= {start_year}
          AND price IS NOT NULL AND price > 0
          AND outcode IS NOT NULL
        GROUP BY outcode, year, month(date)
        ORDER BY outcode, year, month
    """).df()
    base_cpi = cpi.get((2020, 7))
    if base_cpi is None:
        raise RuntimeError("CPI missing 2020-07 base")

    series_by_oc = {}
    for oc, grp in df.groupby("outcode"):
        rows = []
        for _, r in grp.iterrows():
            y, m = int(r["year"]), int(r["month"])
            cpi_now = cpi.get((y, m))
            if cpi_now is None or cpi_now == 0:
                continue
            log_real = r["log_median_price"] + math.log(base_cpi / cpi_now)
            rows.append((y, m, float(log_real)))
        if rows:
            series_by_oc[oc] = rows
    return series_by_oc


def quarterly(series):
    """Aggregate monthly log-real series to quarterly (mean of months in Q)."""
    by_quarter = {}
    for y, m, v in series:
        q = (m - 1) // 3 + 1  # 1..4
        by_quarter.setdefault((y, q), []).append(v)
    out = []
    for (y, q), vs in sorted(by_quarter.items()):
        out.append((y, q, sum(vs) / len(vs)))
    return out


def weighted_mean_series(per_outcode_series, weights):
    """
    Compute weight-averaged series across outcodes.

    per_outcode_series: dict[outcode, list[(y, m, log_real)]]
    weights: dict[outcode, float]

    Returns: list[(y, m, weighted_mean)].
    """
    # Build {(y, m): {oc: value}}
    cells = {}
    for oc, series in per_outcode_series.items():
        for y, m, v in series:
            cells.setdefault((y, m), {})[oc] = v

    out = []
    for (y, m), oc_to_v in sorted(cells.items()):
        wsum = 0.0
        wval = 0.0
        for oc, v in oc_to_v.items():
            w = weights.get(oc, 0.0)
            wsum += w
            wval += w * v
        if wsum > 0:
            out.append((y, m, wval / wsum))
    return out


def assemble_event_panel(ev, series_by_oc, pre_stats, centroids):
    """One V3-2 dashboard panel for one event."""
    print(f"\n=== {ev.id} ({ev.name}) ===")
    weighted_oc = v3.treated_outcomes_for(ev, centroids)
    if not weighted_oc:
        print("  no treated outcodes — skipping")
        return None

    # Match each treated outcode to a control (single nearest-neighbour),
    # building a parallel control-outcode dict.
    matched_controls = {}    # treated_oc -> control_oc
    used = set()
    for treated_oc in weighted_oc:
        if treated_oc not in series_by_oc:
            continue
        if treated_oc not in pre_stats:
            continue
        control = v3.matched_control_for(
            treated_oc, ev, centroids={}, pre_series=pre_stats,
            exclude_outcodes=used)
        if control and control in series_by_oc:
            matched_controls[treated_oc] = control
            used.add(control)

    if not matched_controls:
        print("  no matched controls — skipping")
        return None
    print(f"  {len(matched_controls)} treated-control pairs")

    # Treated-side series (weighted)
    treated_series_set = {oc: series_by_oc[oc] for oc in matched_controls}
    treated_weights = {oc: weighted_oc[oc] for oc in matched_controls}
    treated_mean = weighted_mean_series(treated_series_set, treated_weights)

    # Control-side series (weight = each control gets weight = treated_weight
    # of the outcode it matches — preserves the same total weight per quarter)
    control_series_set = {}
    control_weights = {}
    for t_oc, c_oc in matched_controls.items():
        control_series_set[c_oc] = series_by_oc[c_oc]
        control_weights[c_oc] = treated_weights[t_oc]
    control_mean = weighted_mean_series(control_series_set, control_weights)

    # Difference series
    treated_dict = {(y, m): v for y, m, v in treated_mean}
    control_dict = {(y, m): v for y, m, v in control_mean}
    diff = []
    for (y, m), tv in sorted(treated_dict.items()):
        cv = control_dict.get((y, m))
        if cv is not None:
            diff.append((y, m, tv - cv))

    # Bai-Perron exploratory breaks on the difference series
    breaks = v3.bai_perron_break(diff, max_breaks=2)

    # Decay-on-delay fit ONLY if announce date in the diff series window AND
    # there's a clear positive segment after the first break (or after announce).
    decay_fit = None
    if breaks and not ev.currently_pending:
        first_break = breaks[0]
        step_date = f"{first_break[0]:04d}-{first_break[1]:02d}-01"
        decay_fit = v3.decay_on_delay_fit(diff, step_date=step_date,
                                           opening_date=ev.opening_date)

    # Optional aggregation to quarterly for payload size
    if QUARTERLY_AGGREGATION:
        treated_mean = quarterly(treated_mean)
        control_mean = quarterly(control_mean)
        diff = quarterly(diff)
        time_key = lambda r: f"{r[0]}-Q{r[1]}"
    else:
        time_key = lambda r: f"{r[0]:04d}-{r[1]:02d}"

    panel = {
        "id": ev.id,
        "name": ev.name,
        "kind": ev.kind,
        "currently_pending": ev.currently_pending,
        "tfl_ttwa": ev.tfl_ttwa,
        "dates": {
            "announce": ev.announce_date,
            "credibility_trigger": ev.credibility_trigger_date,
            "opening": ev.opening_date if not ev.currently_pending else None,
        },
        "n_treated_outcodes": len(weighted_oc),
        "n_matched_pairs": len(matched_controls),
        "treated_outcodes": list(weighted_oc.keys()),
        "matched_controls": matched_controls,
        # Compact representation: parallel arrays for Chart.js
        "series": {
            "times": [time_key(r) for r in treated_mean],
            "treated_log_real": [round(r[2], 4) for r in treated_mean],
            "control_log_real": [round(r[2], 4) for r in control_mean],
            "difference":       [round(r[2], 4) for r in diff],
        },
        "breaks_exploratory": [
            {"year": b[0], "month": b[1]} for b in breaks
        ],
        "decay_fit": (
            None if decay_fit is None or
            not math.isfinite(decay_fit.get("decay_rate", float("nan")))
            else {
                "step_magnitude": round(decay_fit["step_magnitude"], 4),
                "decay_rate_per_yr": round(decay_fit["decay_rate"], 4),
                "half_life_yr": (
                    round(decay_fit["half_life_years"], 2)
                    if math.isfinite(decay_fit["half_life_years"]) else None),
                "residual_premium": round(decay_fit["residual_premium"], 4),
            }
        ),
    }
    return panel


def main():
    t0 = time.time()
    duckdb.sql("PRAGMA disable_progress_bar")

    print("Loading CPI ...")
    cpi = v3.load_cpi(CPI_CSV)
    centroids = json.loads(CENTROIDS.read_text())["outcodes"]

    print("Building monthly log-real series ...")
    series_by_oc = build_monthly_log_real_series(M25_PARQUET, cpi)
    print(f"  {len(series_by_oc)} outcodes")

    print("Computing pre-period stats per outcode ...")
    pre_stats = v3.compute_pre_series_stats(
        series_by_oc, pre_end_date="2010-01-01")

    panel = v3.EventPanel.load(EVENTS)
    # All events — historical (v3_usable) AND currently-pending
    events = [e for e in panel.all() if e.v3_usable or e.currently_pending]
    print(f"\nAssembling dashboard panels for {len(events)} events "
          f"({sum(1 for e in events if e.v3_usable)} historical + "
          f"{sum(1 for e in events if e.currently_pending)} pending) ...")

    panels = []
    for ev in events:
        try:
            p = assemble_event_panel(ev, series_by_oc, pre_stats, centroids)
            if p:
                panels.append(p)
        except Exception as e:
            print(f"  ERROR on {ev.id}: {type(e).__name__}: {e}")

    summary = {
        "schema_version": 1,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "panels": panels,
        "n_panels": len(panels),
        "aggregation": "quarterly" if QUARTERLY_AGGREGATION else "monthly",
        "notes": (
            "V3-2 eyeball dashboard. Bai-Perron breaks are EXPLORATORY only, "
            "not formal hypothesis tests. For the formal V3 test see "
            "analysis/v3_formal_test.json."
        ),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(summary, separators=(",", ":"), default=float) + "\n")
    size_kb = OUT.stat().st_size / 1024
    print(f"\nWrote {OUT.relative_to(ROOT)}  ({len(panels)} panels, "
          f"{size_kb:.0f} KB, {time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
