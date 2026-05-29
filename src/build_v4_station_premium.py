#!/usr/bin/env python3
"""
build_v4_station_premium.py — V4-18 (analysis/v4_station_premium_over_time.json).

Tests the user's hypothesis: as car ownership gets more expensive over time
(fuel costs, parking, ULEZ, congestion charge, EV transition), the
price-premium of outcodes CLOSE to stations grows relative to outcodes
FAR from stations. People rely more on public transport, so proximity
matters more.

Method:
  1. Split outcodes into terciles by dist_nearest_station_km (V2-4-lite)
  2. For each year 2005-2026, compute mean log-real £/m² per tercile
  3. Compute close_premium_pct(year) = (close_mean / far_mean - 1) * 100
  4. Linear regression of close_premium_pct on year. Slope > 0 = premium
     growing over time = hypothesis supported.

If the slope is statistically significant + positive, we have evidence
that station-proximity premium has been growing. The user can then
extrapolate forward: areas near stations will be increasingly bid up
as car costs continue to rise.

Honest caveats:
- Confounded with central London bias (close-to-station outcomes also
  tend to be central, which has its own price drivers)
- Single coarse station-distance metric (not split by tube vs heavy
  rail vs DLR — all stations equally weighted)
- The "car cost" mechanism is one of several plausible explanations
  for any observed premium growth (also: WFH, gentrification, etc.)

Output: analysis/v4_station_premium_over_time.json
"""
import csv
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import duckdb
import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import v3

ROOT = Path(__file__).resolve().parent.parent
M25 = ROOT / "data" / "m25.parquet"
STATION_DIST = ROOT / "data" / "outcode_station_distance.json"
CPI_CSV = ROOT / "data" / "cpi.csv"
OUT = ROOT / "analysis" / "v4_station_premium_over_time.json"

START_YEAR = 2005
END_YEAR = 2026


def main():
    t0 = time.time()
    duckdb.sql("PRAGMA disable_progress_bar")

    # Load station distances
    sd = json.loads(STATION_DIST.read_text())["outcodes"]
    distances = {oc: info["dist_km"] for oc, info in sd.items()
                 if info.get("dist_km") is not None}
    print(f"Outcodes with station distance: {len(distances)}")

    # Tercile splits
    sorted_d = sorted(distances.values())
    n = len(sorted_d)
    p33 = sorted_d[int(n * 0.33)]
    p67 = sorted_d[int(n * 0.67)]
    close = {oc for oc, d in distances.items() if d <= p33}
    medium = {oc for oc, d in distances.items() if p33 < d <= p67}
    far = {oc for oc, d in distances.items() if d > p67}
    print(f"Terciles: close <={p33:.2f}km ({len(close)}); "
          f"medium {p33:.2f}-{p67:.2f}km ({len(medium)}); "
          f"far >{p67:.2f}km ({len(far)})")

    # Load CPI for log-real conversion
    cpi = v3.load_cpi(CPI_CSV)
    base_cpi = cpi.get((2020, 7))

    # Per-year mean log-real price per tercile
    print(f"\nComputing per-year mean log-real price per tercile ...")
    df = duckdb.sql(f"""
        SELECT year, outcode, ln(CAST(price AS DOUBLE)) AS log_price,
               month(date) AS month
        FROM '{M25}'
        WHERE year >= {START_YEAR} AND year <= {END_YEAR}
          AND price > 0 AND outcode IS NOT NULL
    """).df()
    # Deflate to log-real per row
    log_real = []
    for _, r in df.iterrows():
        c = cpi.get((int(r["year"]), int(r["month"])))
        if c is None or c == 0:
            log_real.append(np.nan)
        else:
            log_real.append(float(r["log_price"]) + math.log(base_cpi / c))
    df["log_real"] = log_real
    df = df.dropna(subset=["log_real"])

    # Per-tercile mean log-real per year
    yearly_means = {"close": {}, "medium": {}, "far": {}}
    for year, grp in df.groupby("year"):
        for label, oc_set in [("close", close), ("medium", medium), ("far", far)]:
            sub = grp[grp["outcode"].isin(oc_set)]
            if len(sub) >= 100:
                yearly_means[label][int(year)] = float(sub["log_real"].mean())

    # Close-vs-far premium per year (% by which close outcodes' real price exceeds far)
    rows = []
    for year in sorted(set(yearly_means["close"]) & set(yearly_means["far"])):
        c_mean = yearly_means["close"][year]
        f_mean = yearly_means["far"][year]
        m_mean = yearly_means.get("medium", {}).get(year)
        close_premium_pct = (math.exp(c_mean - f_mean) - 1) * 100
        rows.append({
            "year": year,
            "close_log_real_mean": round(c_mean, 4),
            "medium_log_real_mean": round(m_mean, 4) if m_mean else None,
            "far_log_real_mean": round(f_mean, 4),
            "close_vs_far_premium_pct": round(close_premium_pct, 2),
        })

    # Regression: close_premium_pct ~ year
    years_arr = np.array([r["year"] for r in rows])
    premium_arr = np.array([r["close_vs_far_premium_pct"] for r in rows])
    from scipy.stats import t as student_t

    def regress(yrs, prem):
        if len(yrs) < 3:
            return None
        s, i = np.polyfit(yrs, prem, 1)
        n = len(yrs)
        pred = s * yrs + i
        ss_r = np.sum((prem - pred) ** 2)
        ss_x = np.sum((yrs - yrs.mean()) ** 2)
        sig2 = ss_r / max(n - 2, 1)
        se = math.sqrt(sig2 / ss_x) if ss_x > 0 else 0
        t_st = s / se if se > 0 else 0
        p = 2 * (1 - student_t.cdf(abs(t_st), df=n - 2))
        r2 = 1 - ss_r / np.sum((prem - prem.mean()) ** 2) if np.sum((prem - prem.mean()) ** 2) > 0 else 0
        return {"slope": float(s), "intercept": float(i), "p_value": float(p),
                "r_squared": float(r2), "n_years": int(n)}

    full = regress(years_arr, premium_arr)
    slope, intercept, p_value_slope = full["slope"], full["intercept"], full["p_value"]
    n_pts = full["n_years"]
    ss_res = float(np.sum((premium_arr - (slope * years_arr + intercept)) ** 2))

    # Piecewise: pre-COVID rise (2005-2019) vs post-COVID decline (2020-2026)
    mask_pre = years_arr <= 2019
    mask_post = years_arr >= 2020
    pre_covid = regress(years_arr[mask_pre], premium_arr[mask_pre])
    post_covid = regress(years_arr[mask_post], premium_arr[mask_post])
    peak_year = int(years_arr[int(np.argmax(premium_arr))])
    peak_premium = float(premium_arr.max())
    latest_premium = float(premium_arr[-1])
    earliest_premium = float(premium_arr[0])

    print(f"\nClose-vs-far premium time series:")
    print(f"  year   close_log   far_log   premium_%")
    for r in rows:
        print(f"  {r['year']}    {r['close_log_real_mean']:>7.3f}     {r['far_log_real_mean']:>7.3f}     {r['close_vs_far_premium_pct']:+6.1f}%")

    print(f"\n=== FULL-WINDOW REGRESSION (2005-2026): close-vs-far premium on year ===")
    print(f"  slope: {slope:+.3f}% per year   p={p_value_slope:.4f}   R²={full['r_squared']:.3f}   n={n_pts}")
    print(f"\n=== PIECEWISE REGRESSIONS ===")
    if pre_covid:
        print(f"  PRE-COVID  (2005-2019): slope {pre_covid['slope']:+.2f}%/yr  p={pre_covid['p_value']:.4f}  R²={pre_covid['r_squared']:.3f}  n={pre_covid['n_years']}")
    if post_covid:
        print(f"  POST-COVID (2020-2026): slope {post_covid['slope']:+.2f}%/yr  p={post_covid['p_value']:.4f}  R²={post_covid['r_squared']:.3f}  n={post_covid['n_years']}")
    print(f"\n  earliest premium (2005): {earliest_premium:+.1f}%")
    print(f"  peak premium ({peak_year}): {peak_premium:+.1f}%")
    print(f"  latest premium (2026):   {latest_premium:+.1f}%")
    print()
    # Verdict logic — multi-regime aware
    pre_pos = pre_covid and pre_covid["slope"] > 0 and pre_covid["p_value"] < 0.05
    post_neg = post_covid and post_covid["slope"] < 0
    post_neg_sig = post_covid and post_covid["slope"] < 0 and post_covid["p_value"] < 0.05

    if pre_pos and post_neg_sig:
        print("  HYPOTHESIS PARTIALLY SUPPORTED (then ACTIVELY REJECTED post-2020):")
        print(f"  - 2005-2019: premium grew at {pre_covid['slope']:+.2f}%/yr (significant p={pre_covid['p_value']:.4f}) — consistent with car-cost story.")
        print(f"  - 2020-2026: premium SHRANK at {post_covid['slope']:+.2f}%/yr (significant p={post_covid['p_value']:.4f}) — WFH / suburban migration appears to have inverted the dynamic.")
        print("  Implication: the historical premium-growth trend has broken. Forward extrapolation of the")
        print("  car-cost mechanism is UNSAFE without modelling the WFH counterforce.")
    elif pre_pos and post_neg:
        print("  HYPOTHESIS PARTIALLY SUPPORTED (then WEAKENING post-2020):")
        print(f"  - 2005-2019: premium grew at {pre_covid['slope']:+.2f}%/yr (significant p={pre_covid['p_value']:.4f}).")
        print(f"  - 2020-2026: premium drifting down at {post_covid['slope']:+.2f}%/yr (p={post_covid['p_value']:.4f}, not yet significant).")
        print("  Forward extrapolation premature.")
    elif slope > 0 and p_value_slope < 0.05:
        print(f"  HYPOTHESIS CONFIRMED: full-window slope {slope:+.2f}%/yr (p={p_value_slope:.4f}).")
    elif slope > 0:
        print(f"  HYPOTHESIS PARTIALLY SUPPORTED: full-window slope {slope:+.2f}%/yr (p={p_value_slope:.4f}, not significant).")
    else:
        print(f"  HYPOTHESIS NOT SUPPORTED: full-window slope {slope:+.2f}%/yr.")

    summary = {
        "schema_version": 1,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "method": (
            "V4-18: tests whether close-to-station outcodes have grown more "
            "expensive RELATIVE to far-from-station outcodes over time. "
            "Tercile split by dist_nearest_station_km (V2-4-lite). "
            "Per-year mean log-real £/sale price (CPI-deflated from PPD)."
        ),
        "tercile_thresholds_km": {
            "close": round(p33, 3), "far": round(p67, 3),
        },
        "tercile_outcode_counts": {
            "close": len(close), "medium": len(medium), "far": len(far),
        },
        "per_year": rows,
        "regression_full_window": {
            "slope_pct_per_year": float(slope),
            "intercept_pct": float(intercept),
            "p_value": float(p_value_slope),
            "r_squared": float(1 - ss_res / np.sum((premium_arr - premium_arr.mean()) ** 2)),
            "n_years": int(n_pts),
        },
        "regression_pre_covid_2005_2019": pre_covid,
        "regression_post_covid_2020_2026": post_covid,
        "premium_summary": {
            "earliest_year": int(years_arr[0]),
            "earliest_premium_pct": earliest_premium,
            "peak_year": peak_year,
            "peak_premium_pct": peak_premium,
            "latest_year": int(years_arr[-1]),
            "latest_premium_pct": latest_premium,
        },
        "hypothesis_supported_pre_covid": bool(pre_covid and pre_covid["slope"] > 0 and pre_covid["p_value"] < 0.05),
        "hypothesis_rejected_post_covid": bool(post_covid and post_covid["slope"] < 0 and post_covid["p_value"] < 0.05),
        "verdict": (
            "regime_change_pre_covid_supports_post_covid_rejects"
            if (pre_covid and pre_covid["slope"] > 0 and pre_covid["p_value"] < 0.05
                and post_covid and post_covid["slope"] < 0 and post_covid["p_value"] < 0.05)
            else "see_regressions"
        ),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(summary, indent=2, default=float) + "\n")
    print(f"\nWrote {OUT.relative_to(ROOT)}  ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
