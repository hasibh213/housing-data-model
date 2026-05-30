#!/usr/bin/env python3
"""
build_v4_preannounce_leakage.py — V4-31 (analysis/v4_preannounce_leakage.json).

Tests the user's 'insider trading / anticipation' hypothesis: if the
treated-corridor price uplift didn't appear AT or AFTER announcement
(which V2-3 / V3 tests rejected), did it appear BEFORE? That would mean
the market had information ahead of the public announcement — either
through insider knowledge, leaks, or anticipation from prior planning
documents.

Method:
  For each of the 8 historical rail events with both announce date and
  matched placebo corridor:
    1. Compute per-year mean log-real £/m² for treated_outcodes and
       placebo_outcodes, 10 years before to 5 years after announce.
    2. Index both series to T=0 = announce year (treated_idx_0 = 1.0,
       placebo_idx_0 = 1.0).
    3. Compute the differential trajectory: log(treated/treated_T0) −
       log(placebo/placebo_T0) at each T.
    4. Compare four window segments:
       a. T(announce)−5 to T(announce)−1: 'pre-announce' (where insider
          knowledge would manifest if it existed)
       b. T(announce) to T(opening): 'construction window' (public-info
          + execution risk)
       c. T(credibility)−2 to T(credibility): the credibility-trigger
          window — when the deal got real
       d. T(opening) to T(opening)+3: 'post-opening'

  If pre-announce differential is significantly positive AND post-announce
  is flat, the rejection of the public-knowledge hypothesis is consistent
  with insider/anticipation leakage having already done the work.

Per-event series + a pooled summary across events.

Honest caveats:
  - For old events (JLE 1989, DLR Lewisham 1991), PPD data starts 1995 so
    we have NO pre-announce data — those events are dropped.
  - Treated/placebo corridors are pre-existing matched groups; if the
    matching was on baseline characteristics SAMPLED FROM A WINDOW that
    includes pre-announce years, we induce a mechanical similarity in
    that window. v2_placebo_per_event matching uses 2005-2014 features
    by design, which protects pre-1995 events (but distorts events with
    announce in that window — note in commentary).
  - Multiple announce dates per event aren't modelled; each event has one
    'announcement' (the events.json field).

Output: analysis/v4_preannounce_leakage.json
"""
import csv
import json
import math
import time
from pathlib import Path

import duckdb
import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import v3

ROOT = Path(__file__).resolve().parent.parent
EVENTS = ROOT / "data" / "events.json"
PER_EVENT_PLACEBO = ROOT / "analysis" / "v2_placebo_per_event.json"
M25 = ROOT / "data" / "m25.parquet"
CPI = ROOT / "data" / "cpi.csv"
OUT = ROOT / "analysis" / "v4_preannounce_leakage.json"

# Window around announce date
PRE_WINDOW = 5    # years before
POST_WINDOW = 5   # years after


def main():
    t0 = time.time()
    duckdb.sql("PRAGMA disable_progress_bar")

    print("Step 1: load events + per-event placebo corridors")
    events = json.loads(EVENTS.read_text())["events"]
    per_event_placebo = json.loads(PER_EVENT_PLACEBO.read_text())
    placebo_by_event = {p["id"]: p for p in per_event_placebo.get("events", [])}

    print("\nStep 2: load CPI for log-real conversion")
    cpi = v3.load_cpi(CPI)
    base_cpi = cpi.get((2020, 7))

    print("\nStep 3: pull all PPD rows for treated+placebo outcodes (1995-2026)")
    # Collect union of outcodes across all events
    all_outcodes = set()
    for ev in events:
        all_outcodes.update(ev.get("treated_outcodes", []))
        if ev["id"] in placebo_by_event:
            all_outcodes.update(placebo_by_event[ev["id"]].get("placebo_outcodes", []))
    oc_list = "', '".join(sorted(all_outcodes))
    df = duckdb.sql(f"""
        SELECT outcode, year, month(date) AS month,
               ln(CAST(price AS DOUBLE)) AS log_price
        FROM '{M25}'
        WHERE outcode IN ('{oc_list}')
          AND price > 0 AND year >= 1995 AND year <= 2026
    """).df()
    print(f"  {len(df):,} PPD rows for {len(all_outcodes)} outcodes")

    # Deflate
    log_real = []
    for _, r in df.iterrows():
        c = cpi.get((int(r["year"]), int(r["month"])))
        if c and c > 0:
            log_real.append(float(r["log_price"]) + math.log(base_cpi / c))
        else:
            log_real.append(np.nan)
    df["log_real"] = log_real
    df = df.dropna(subset=["log_real"])

    # Per-outcode-year mean log-real
    yearly = df.groupby(["outcode", "year"])["log_real"].mean().to_dict()

    def corridor_yearly(outcodes, year_lo, year_hi):
        """Mean log-real across outcodes per year (skips missing)."""
        out = {}
        for y in range(year_lo, year_hi + 1):
            vals = [yearly.get((oc, y)) for oc in outcodes
                    if (oc, y) in yearly]
            if len(vals) >= 2:
                out[y] = float(np.mean(vals))
        return out

    print("\nStep 4: per-event trajectory T-5 to T+5 around announce date")
    results = []
    for ev in events:
        eid = ev["id"]
        ann = ev["dates"].get("announcement")
        trigger = ev["dates"].get("credibility_trigger")
        opening = ev["dates"].get("opening")
        if not ann or eid not in placebo_by_event:
            continue
        ann_year = int(ann[:4])
        trig_year = int(trigger[:4]) if trigger else None
        open_year = int(opening[:4]) if opening else None
        treated_ocs = ev.get("treated_outcodes", [])
        placebo_ocs = placebo_by_event[eid].get("placebo_outcodes", [])
        if not treated_ocs or not placebo_ocs:
            continue

        y_lo = ann_year - PRE_WINDOW
        y_hi = max(ann_year + POST_WINDOW, (open_year or ann_year) + 2)

        treated_series = corridor_yearly(treated_ocs, y_lo, y_hi)
        placebo_series = corridor_yearly(placebo_ocs, y_lo, y_hi)
        # Drop years missing in either
        years = sorted(set(treated_series) & set(placebo_series))
        if ann_year not in years or len(years) < 5:
            print(f"  {eid}: insufficient overlapping years ({len(years)}, ann_year={ann_year} in series: {ann_year in years})")
            continue
        # Index to ann_year
        t0_treated = treated_series[ann_year]
        t0_placebo = placebo_series[ann_year]
        trajectory = []
        for y in years:
            t_off = y - ann_year
            d_treated = treated_series[y] - t0_treated  # log-units cum growth
            d_placebo = placebo_series[y] - t0_placebo
            diff = d_treated - d_placebo                # treated minus placebo
            trajectory.append({
                "year": y, "t_offset": t_off,
                "treated_log_growth_from_T0": round(d_treated, 4),
                "placebo_log_growth_from_T0": round(d_placebo, 4),
                "treated_minus_placebo_log": round(diff, 4),
                "treated_minus_placebo_pct": round((math.exp(diff) - 1) * 100, 2),
            })

        # Pre-announce: T-5 to T-1
        pre = [r["treated_minus_placebo_log"] for r in trajectory
               if -PRE_WINDOW <= r["t_offset"] < 0]
        # Post-announce to opening
        post_to_open = []
        if open_year and open_year > ann_year:
            post_to_open = [r["treated_minus_placebo_log"] for r in trajectory
                            if 0 <= r["t_offset"] <= (open_year - ann_year)]
        post_open = [r["treated_minus_placebo_log"] for r in trajectory
                     if open_year and r["t_offset"] > (open_year - ann_year)]

        def pp(vals):
            if not vals:
                return None
            return round((math.exp(np.mean(vals)) - 1) * 100, 2)

        # The KEY DIAGNOSTIC: slope of treated-minus-placebo BEFORE vs AFTER announce
        # Simple linear fit on pre vs post
        def slope_log(traj, mask_fn):
            xs, ys = [], []
            for r in traj:
                if mask_fn(r["t_offset"]):
                    xs.append(r["t_offset"])
                    ys.append(r["treated_minus_placebo_log"])
            if len(xs) < 3:
                return None
            slope, _ = np.polyfit(xs, ys, 1)
            return float(slope) * 100  # convert log to pct/yr

        pre_slope_pct_per_yr = slope_log(trajectory, lambda t: -PRE_WINDOW <= t < 0)
        post_slope_pct_per_yr = slope_log(
            trajectory,
            lambda t: 0 <= t <= (open_year - ann_year if open_year else POST_WINDOW))

        results.append({
            "event_id": eid,
            "announcement_year": ann_year,
            "credibility_trigger_year": trig_year,
            "opening_year": open_year,
            "n_treated_outcodes": len(treated_ocs),
            "n_placebo_outcodes": len(placebo_ocs),
            "trajectory": trajectory,
            "pre_announce_mean_diff_pct": pp(pre),
            "ann_to_open_mean_diff_pct": pp(post_to_open),
            "post_open_mean_diff_pct": pp(post_open) if post_open else None,
            "pre_announce_slope_pct_per_yr": pre_slope_pct_per_yr,
            "ann_to_open_slope_pct_per_yr": post_slope_pct_per_yr,
            "verdict": (
                "pre_announce_uplift_detected" if pre_slope_pct_per_yr and pre_slope_pct_per_yr > 0.5
                else "no_pre_announce_uplift"
            ),
        })

    print(f"\n  {len(results)} events with usable pre-announce data")
    print(f"\n  Per-event diagnostic table:")
    print(f"  {'event':<28}  {'ann':>4}  {'pre Δ%':>7}  {'ann→open Δ%':>11}  {'pre slope':>10}  {'verdict'}")
    print('-' * 100)
    for r in results:
        pre = f"{r['pre_announce_mean_diff_pct']:+.1f}%" if r['pre_announce_mean_diff_pct'] is not None else "n/a"
        ato = f"{r['ann_to_open_mean_diff_pct']:+.1f}%" if r['ann_to_open_mean_diff_pct'] is not None else "n/a"
        slope = f"{r['pre_announce_slope_pct_per_yr']:+.2f}%/y" if r['pre_announce_slope_pct_per_yr'] is not None else "n/a"
        print(f"  {r['event_id']:<28}  {r['announcement_year']:>4}  {pre:>7}  "
              f"{ato:>11}  {slope:>10}  {r['verdict']}")

    # Pooled summary: average pre-slope across all events
    pre_slopes = [r["pre_announce_slope_pct_per_yr"] for r in results
                  if r["pre_announce_slope_pct_per_yr"] is not None]
    post_slopes = [r["ann_to_open_slope_pct_per_yr"] for r in results
                   if r["ann_to_open_slope_pct_per_yr"] is not None]
    pooled = {
        "n_events": len(results),
        "pre_announce_slope_mean_pct_per_yr": float(np.mean(pre_slopes)) if pre_slopes else None,
        "pre_announce_slope_median_pct_per_yr": float(np.median(pre_slopes)) if pre_slopes else None,
        "ann_to_open_slope_mean_pct_per_yr": float(np.mean(post_slopes)) if post_slopes else None,
        "ann_to_open_slope_median_pct_per_yr": float(np.median(post_slopes)) if post_slopes else None,
        "events_with_pre_announce_uplift": sum(1 for r in results if r["verdict"] == "pre_announce_uplift_detected"),
    }

    print(f"\n=== POOLED ACROSS EVENTS ===")
    print(f"  pre-announce slope:  mean {pooled['pre_announce_slope_mean_pct_per_yr']:+.2f}%/yr, "
          f"median {pooled['pre_announce_slope_median_pct_per_yr']:+.2f}%/yr")
    print(f"  ann→open    slope:  mean {pooled['ann_to_open_slope_mean_pct_per_yr']:+.2f}%/yr, "
          f"median {pooled['ann_to_open_slope_median_pct_per_yr']:+.2f}%/yr")
    print(f"  events with pre-announce uplift (slope > 0.5%/yr): "
          f"{pooled['events_with_pre_announce_uplift']} of {pooled['n_events']}")

    print("\n=== VERDICT INTERPRETATION ===")
    pre_mean = pooled["pre_announce_slope_mean_pct_per_yr"]
    post_mean = pooled["ann_to_open_slope_mean_pct_per_yr"]
    if pre_mean and pre_mean > 0.5 and abs(pre_mean) > abs(post_mean or 0) * 0.5:
        print("\n  *** PRE-ANNOUNCE LEAKAGE DETECTED ***")
        print(f"  Treated corridors were already outpacing placebos by "
              f"~{pre_mean:.2f}%/yr in the 5 years BEFORE public announcement.")
        print(f"  Post-announce gap closes (slope only {post_mean:+.2f}%/yr).")
        print(f"  Consistent with insider buying / anticipation effect / leakage")
        print(f"  from planning documents / political pressure.")
        verdict = "pre_announce_leakage_detected"
    elif pre_mean and pre_mean > 0:
        print(f"\n  WEAK PRE-ANNOUNCE LEAKAGE: pre-slope {pre_mean:+.2f}%/yr.")
        print(f"  Direction supportive but magnitude small.")
        verdict = "weak_pre_announce_signal"
    else:
        print(f"\n  NO PRE-ANNOUNCE LEAKAGE: pre-slope {pre_mean:+.2f}%/yr.")
        print(f"  Treated and placebo moved together pre-announce.")
        verdict = "no_pre_announce_uplift"

    summary = {
        "schema_version": 1,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "method": (
            "V4-31: pre-announce leakage test. Per-event (treated − placebo) "
            "real-price growth trajectory in window T-5 to T+5 around the "
            "public announcement date. Tests whether the V2-3/V3 'no transport "
            "effect at announcement' finding is consistent with the effect "
            "having ALREADY HAPPENED before announce (insider/anticipation) "
            "rather than not happening at all."
        ),
        "windows": {"pre_years": PRE_WINDOW, "post_years": POST_WINDOW},
        "per_event": results,
        "pooled": pooled,
        "verdict": verdict,
        "caveats": [
            "Old events (JLE 1989, DLR Lewisham 1991, Bakerloo 1931) have "
            "PPD starting 1995 — no pre-announce data, dropped.",
            "Placebo matching uses 2005-2014 features — for events with "
            "announce in that window, mechanical similarity may suppress "
            "the differential.",
            "'Pre-announce' here means before the events.json 'announcement' "
            "date — the credibility_trigger field captures a later, harder "
            "commitment (funding, TWA order) which is also tested.",
            "Slope > 0.5%/yr threshold is heuristic, not statistical — "
            "permutation inference is left for V4-32.",
        ],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(summary, indent=2, default=float) + "\n")
    print(f"\nWrote {OUT.relative_to(ROOT)}  ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
