#!/usr/bin/env python3
"""
v3_abbey_wood_validation.py — V3-4 T16 known-answer test.

The single most important V3 reality check. NOT in pytest (too slow,
loads PPD chunks). Run manually during V3-0 setup OR after any
methodology change to src/v3.py.

V1 found (transport-premium-is-step-not-ramp learning, confidence 6/10):
  SE2 outcode (Abbey Wood) showed a discrete +14% step in 2014, ~6 years
  AFTER the 2008 Crossrail Act and ~8 years BEFORE the 2022 opening, then
  DECAYED -1 to -2%/yr 2019-2022 as opening dates slipped.

Expected V3 behaviour on the SE2 outcode for the Elizabeth Line event:
  1. Bai-Perron break detection (exploratory) finds a break in 2013-2015
     window (qualitative match to "around 2014, ±18 months").
  2. Decay-on-delay fit (post-step) reports a positive decay rate
     (k > 0) — the step does decay over time, consistent with the
     V1 finding.
  3. The formal V3-1 DiD step test at the 2007-07-26 announcement date
     reports a non-significant step (the 2014 step is OUTSIDE the ±3y
     announcement window — by construction; this is why the formal test
     fails and the dashboard succeeds at finding the real shock).

If any of these qualitative findings break, V3 methodology has drifted
from the V1 learning and needs investigation.

Usage:
    venv/bin/python analysis/v3_abbey_wood_validation.py
"""
import json
import math
import sys
from pathlib import Path

import duckdb

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import v3

ROOT = Path(__file__).resolve().parent.parent
M25_PARQUET = ROOT / "data" / "m25.parquet"
CPI_CSV = ROOT / "data" / "cpi.csv"
EVENTS = ROOT / "data" / "events.json"
CENTROIDS = ROOT / "data" / "outcode_centroids.json"


def build_se2_log_real_series(cpi):
    df = duckdb.sql(f"""
        SELECT year, month(date) AS month,
               median(ln(CAST(price AS DOUBLE))) AS log_median_price
        FROM '{M25_PARQUET}'
        WHERE outcode = 'SE2' AND year >= 1995
          AND price IS NOT NULL AND price > 0
        GROUP BY year, month(date)
        ORDER BY year, month
    """).df()
    base = cpi.get((2020, 7))
    rows = []
    for _, r in df.iterrows():
        y, m = int(r["year"]), int(r["month"])
        c = cpi.get((y, m))
        if c is None or c == 0:
            continue
        rows.append((y, m, float(r["log_median_price"]) + math.log(base / c)))
    return rows


def build_matched_control_series(cpi, control_oc="DA17"):
    """DA17 (Belvedere) is the V1 Abbey Wood matched-control pick — adjacent
    outcode just outside the Crossrail catchment."""
    df = duckdb.sql(f"""
        SELECT year, month(date) AS month,
               median(ln(CAST(price AS DOUBLE))) AS log_median_price
        FROM '{M25_PARQUET}'
        WHERE outcode = '{control_oc}' AND year >= 1995
          AND price IS NOT NULL AND price > 0
        GROUP BY year, month(date)
        ORDER BY year, month
    """).df()
    base = cpi.get((2020, 7))
    rows = []
    for _, r in df.iterrows():
        y, m = int(r["year"]), int(r["month"])
        c = cpi.get((y, m))
        if c is None or c == 0:
            continue
        rows.append((y, m, float(r["log_median_price"]) + math.log(base / c)))
    return rows


def main():
    print("=== V3 Abbey Wood (SE2) reality check ===\n")
    cpi = v3.load_cpi(CPI_CSV)
    print(f"CPI: {len(cpi)} months")

    se2 = build_se2_log_real_series(cpi)
    da17 = build_matched_control_series(cpi)
    print(f"SE2 monthly: {len(se2)} points  ({se2[0][:2]}..{se2[-1][:2]})")
    print(f"DA17 (matched) monthly: {len(da17)} points  ({da17[0][:2]}..{da17[-1][:2]})")

    # Difference series
    da17_dict = {(y, m): v for (y, m, v) in da17}
    diff = []
    for (y, m, vt) in se2:
        if (y, m) in da17_dict:
            diff.append((y, m, vt - da17_dict[(y, m)]))
    print(f"Paired difference (SE2 − DA17): {len(diff)} months")

    # --- exploratory Bai-Perron on the difference series ---
    print("\n--- Test 1: Bai-Perron break detection on (SE2 − DA17) ---")
    breaks = v3.bai_perron_break(diff, max_breaks=2)
    print(f"Detected breaks: {breaks}")
    expected_window = (2012, 7), (2015, 6)  # 2014 ± 18 months
    found_around_2014 = False
    for (y, m) in breaks:
        if expected_window[0] <= (y, m) <= expected_window[1]:
            found_around_2014 = True
            print(f"  → break at {y}-{m:02d} IS within 2013-Q1 to 2015-Q2 window ✓")
    if not found_around_2014:
        print(f"  ⚠ no break in 2013-2015 window; V1 expected ~2014 step.")
        print(f"    This may indicate the matched control isn't capturing the right counterfactual,")
        print(f"    OR the step is masked by CPI deflation, OR the V1 finding was outcode-specific.")

    # --- decay-on-delay fit, anchored at the detected step (if any) ---
    print("\n--- Test 2: decay-on-delay fit ---")
    if breaks:
        first_break = breaks[0]
        step_date = f"{first_break[0]:04d}-{first_break[1]:02d}-01"
        fit = v3.decay_on_delay_fit(diff, step_date=step_date)
        print(f"Anchor step at: {step_date}")
        print(f"  step magnitude (log): {fit['step_magnitude']:.4f}  "
              f"({(math.exp(fit['step_magnitude'])-1)*100:+.1f}%)")
        print(f"  decay rate:           {fit['decay_rate']:+.4f} /yr")
        print(f"  half-life:            {fit['half_life_years']:.2f} yr "
              f"(inf if decay≈0)" if math.isfinite(fit['half_life_years']) else
              "  half-life:            inf (no decay)")
        print(f"  residual premium:     {fit['residual_premium']:.4f} "
              f"({(math.exp(fit['residual_premium'])-1)*100:+.1f}%)")
        print(f"  n_obs post-step:      {fit['n_obs']}")
        if fit["decay_rate"] > 0:
            print(f"  → step decays over time (expected per V1 'decay-on-delay' learning) ✓")
        else:
            print(f"  ⚠ no decay; V1 saw -1 to -2%/yr decay 2019-2022. This may indicate")
            print(f"    the matched control absorbed the decay, or the step extended longer than expected.")

    # --- formal DiD step test at the ANNOUNCEMENT date (2007-07-26) ---
    print("\n--- Test 3: formal DiD step test at announcement (2007-07-26) ---")
    print("  (this is what build_v3_formal_test.py runs; expected to FAIL because")
    print("   the actual step came at construction-visibility, not announce)")
    did = v3.did_step_test(
        se2, da17, anchor_date="2007-07-26",
        window_years=3, n_permutations=500)
    print(f"  step magnitude (log): {did['step_magnitude']:+.4f}  "
          f"({did['step_magnitude_pct']:+.2f}%)")
    print(f"  permutation p-value:  {did['p_value']:.4f}")
    print(f"  passes (p<0.05 AND positive): {did['passes']}")
    if not did["passes"]:
        print("  → confirms expected behaviour: announcement-date anchor MISSES the 2014 step. ✓")
        print("    The formal test's null result is the right answer for the wrong anchor.")
    else:
        print("  ⚠ the formal test PASSES at announce — surprising; the V1 finding suggested the step was at 2014.")

    print("\n=== Summary ===")
    print("If all three tests showed the expected qualitative pattern, V3 methodology")
    print("is consistent with the V1 Abbey Wood learning. If any test diverged, examine")
    print("the matched-control choice or the CPI deflator before trusting V3 numbers.")


if __name__ == "__main__":
    main()
