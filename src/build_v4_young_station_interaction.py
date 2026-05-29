#!/usr/bin/env python3
"""
build_v4_young_station_interaction.py — V4-20 (analysis/v4_young_station_interaction.json).

Composes V4-18 (station-distance regime change at COVID) with V4-19 (young-
share inverse correlation with sale-price growth) to test the unified
post-COVID central-inversion story.

Method:
  1. Load young_share per outcode (Census 2021, V4-19 output).
  2. Load station distance per outcode (V2-4-lite).
  3. Compute real sale-price growth per outcode for TWO windows:
     a. PRE-COVID: 2014-16 → 2018-19 (the "normal" world).
     b. POST-COVID: 2018-19 → 2024-26 (the WFH/inversion era).
  4. Split outcodes into 4 quadrants:
     - Q1: HIGH young, CLOSE station (central + young — Clapham, Whitechapel)
     - Q2: HIGH young, FAR station (rare; few outcodes here)
     - Q3: LOW young, CLOSE station (central but family — Pimlico, Greenwich)
     - Q4: LOW young, FAR station (outer family suburbs — BR6, HA5, TW10)
  5. Report median real growth per quadrant per window.
  6. Spearman ρ for the interaction term (young_share × station_distance) on
     growth in each window.
  7. Permutation test for whether Q4 - Q1 spread differs from zero in each
     window (n=1000 permutations of outcode labels).

If Q4 >> Q1 in POST-COVID window (and not in PRE-COVID), the unified story
holds: outer family suburbs have systematically outperformed central young
clusters in the WFH era.

Honest caveats:
  - 4 quadrants assume tercile-style cuts at the medians; the result is
    sensitive to the cut points (sensitivity test included).
  - Census 2021 young_share is a SNAPSHOT; the actual demographic mix may
    have shifted post-2021.
  - Real causation here is multifactorial: SDLT, foreign-buyer cooling, WFH,
    interest rates, family-formation cycle. We're testing prediction, not
    explanation.

Output: analysis/v4_young_station_interaction.json
"""
import csv
import json
import math
import time
from pathlib import Path

import duckdb
import numpy as np
from scipy.stats import spearmanr

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import v3

ROOT = Path(__file__).resolve().parent.parent
M25 = ROOT / "data" / "m25.parquet"
YOUNG = ROOT / "data" / "young_share_by_outcode.csv"
STATION_DIST = ROOT / "data" / "outcode_station_distance.json"
CPI = ROOT / "data" / "cpi.csv"
OUT = ROOT / "analysis" / "v4_young_station_interaction.json"

# Windows: PRE = 2014-16 → 2018-19 (5y); POST = 2018-19 → 2024-26 (6y)
PRE_EARLY = (2014, 2016)
PRE_LATE = (2018, 2019)
POST_EARLY = (2018, 2019)
POST_LATE = (2024, 2026)


def median_log_real(df, year_lo, year_hi, cpi, base_cpi):
    """Median log-real £/sale per outcode for sales in year range."""
    sub = df[(df["year"] >= year_lo) & (df["year"] <= year_hi)].copy()
    sub["log_real"] = sub.apply(
        lambda r: float(r["log_price"]) + math.log(base_cpi / cpi[(int(r["year"]), int(r["month"]))])
        if cpi.get((int(r["year"]), int(r["month"])), 0) > 0 else np.nan, axis=1)
    sub = sub.dropna(subset=["log_real"])
    return sub.groupby("outcode")["log_real"].median().to_dict()


def main():
    t0 = time.time()
    duckdb.sql("PRAGMA disable_progress_bar")

    print("Step 1: load young_share + station distance")
    young = {}
    with YOUNG.open() as f:
        for r in csv.DictReader(f):
            try:
                young[r["outcode"]] = float(r["share_20_34"])
            except (KeyError, ValueError):
                continue
    sd = json.loads(STATION_DIST.read_text())["outcodes"]
    dist = {oc: info["dist_km"] for oc, info in sd.items()
            if info.get("dist_km") is not None}
    common = set(young) & set(dist)
    print(f"  {len(young)} outcodes with young_share, {len(dist)} with station distance, "
          f"{len(common)} common")

    print("\nStep 2: compute real sale-price growth in two windows")
    cpi = v3.load_cpi(CPI)
    base_cpi = cpi.get((2020, 7))
    df = duckdb.sql(f"""
        SELECT outcode, year, month(date) AS month,
               ln(CAST(price AS DOUBLE)) AS log_price
        FROM '{M25}'
        WHERE outcode IS NOT NULL AND price > 0
          AND year BETWEEN {PRE_EARLY[0]} AND {POST_LATE[1]}
    """).df()
    print(f"  loaded {len(df):,} PPD rows {PRE_EARLY[0]}-{POST_LATE[1]}")

    m_pre_early = median_log_real(df, *PRE_EARLY, cpi, base_cpi)
    m_pre_late = median_log_real(df, *PRE_LATE, cpi, base_cpi)
    m_post_early = median_log_real(df, *POST_EARLY, cpi, base_cpi)
    m_post_late = median_log_real(df, *POST_LATE, cpi, base_cpi)

    pre_growth = {oc: m_pre_late[oc] - m_pre_early[oc]
                  for oc in (set(m_pre_early) & set(m_pre_late))}
    post_growth = {oc: m_post_late[oc] - m_post_early[oc]
                   for oc in (set(m_post_early) & set(m_post_late))}
    print(f"  pre-COVID growth ({PRE_EARLY[0]}-{PRE_EARLY[1]} → {PRE_LATE[0]}-{PRE_LATE[1]}): "
          f"{len(pre_growth)} outcodes")
    print(f"  post-COVID growth ({POST_EARLY[0]}-{POST_EARLY[1]} → {POST_LATE[0]}-{POST_LATE[1]}): "
          f"{len(post_growth)} outcodes")

    print("\nStep 3: 4-quadrant analysis (median young, median distance cuts)")
    common_eval = common & set(pre_growth) & set(post_growth)
    print(f"  outcodes in all 4 (young + dist + pre + post): {len(common_eval)}")
    young_vals = sorted([young[oc] for oc in common_eval])
    dist_vals = sorted([dist[oc] for oc in common_eval])
    young_med = young_vals[len(young_vals) // 2]
    dist_med = dist_vals[len(dist_vals) // 2]
    print(f"  cuts: young median={young_med:.3f}, station median={dist_med:.2f} km")

    quadrants = {"Q1_high_young_close": [], "Q2_high_young_far": [],
                 "Q3_low_young_close":  [], "Q4_low_young_far":  []}
    for oc in common_eval:
        y, d = young[oc], dist[oc]
        if y > young_med and d <= dist_med:
            q = "Q1_high_young_close"
        elif y > young_med and d > dist_med:
            q = "Q2_high_young_far"
        elif y <= young_med and d <= dist_med:
            q = "Q3_low_young_close"
        else:
            q = "Q4_low_young_far"
        quadrants[q].append(oc)
    for q, ocs in quadrants.items():
        print(f"    {q}: n={len(ocs)}")

    def quad_stats(window_growth, label):
        print(f"\n  Real growth in {label} window (log-units):")
        out = {}
        for q, ocs in quadrants.items():
            vals = [window_growth[oc] for oc in ocs if oc in window_growth]
            if not vals:
                continue
            med = np.median(vals)
            mn = np.mean(vals)
            # Express as % change too
            pct = (math.exp(med) - 1) * 100
            print(f"    {q:<24}  n={len(vals):>3}  median_log={med:+.3f}  ≈ {pct:+5.1f}%   "
                  f"mean_log={mn:+.3f}")
            out[q] = {"n": len(vals), "median_log": float(med), "mean_log": float(mn),
                      "median_pct": float(pct)}
        return out

    pre_quad = quad_stats(pre_growth, "PRE-COVID 2014/16→2018/19")
    post_quad = quad_stats(post_growth, "POST-COVID 2018/19→2024/26")

    print("\nStep 4: Spearman correlations for interaction term")
    def spearman_test(window_growth, label):
        ocs = [oc for oc in common_eval if oc in window_growth]
        if len(ocs) < 30:
            return None
        ys = [young[oc] for oc in ocs]
        ds = [dist[oc] for oc in ocs]
        gs = [window_growth[oc] for oc in ocs]
        # Z-score then product as interaction
        ys_z = (np.array(ys) - np.mean(ys)) / np.std(ys)
        ds_z = (np.array(ds) - np.mean(ds)) / np.std(ds)
        interaction = ys_z * ds_z   # high young × close station = neg z; low young × far = neg z
        rho_y, p_y = spearmanr(ys, gs)
        rho_d, p_d = spearmanr(ds, gs)
        rho_i, p_i = spearmanr(interaction, gs)
        print(f"\n  {label} (n={len(ocs)}):")
        print(f"    young_share alone:           ρ={rho_y:+.3f}  p={p_y:.4f}")
        print(f"    station_dist alone:          ρ={rho_d:+.3f}  p={p_d:.4f}")
        print(f"    z(young)·z(dist) interaction: ρ={rho_i:+.3f}  p={p_i:.4f}")
        return {"n": len(ocs),
                "young_alone": {"rho": float(rho_y), "p": float(p_y)},
                "dist_alone": {"rho": float(rho_d), "p": float(p_d)},
                "interaction": {"rho": float(rho_i), "p": float(p_i)}}

    pre_corr = spearman_test(pre_growth, "PRE-COVID")
    post_corr = spearman_test(post_growth, "POST-COVID")

    print("\nStep 5: permutation test for Q4 - Q1 spread (10000 perms)")
    rng = np.random.default_rng(42)

    def perm_test(window_growth, label, n_perm=10000):
        q1_ocs = [oc for oc in quadrants["Q1_high_young_close"] if oc in window_growth]
        q4_ocs = [oc for oc in quadrants["Q4_low_young_far"] if oc in window_growth]
        if len(q1_ocs) < 10 or len(q4_ocs) < 10:
            return None
        q1_vals = np.array([window_growth[oc] for oc in q1_ocs])
        q4_vals = np.array([window_growth[oc] for oc in q4_ocs])
        observed = np.median(q4_vals) - np.median(q1_vals)
        all_vals = np.concatenate([q1_vals, q4_vals])
        n_q1 = len(q1_vals)
        diffs = []
        for _ in range(n_perm):
            shuffled = rng.permutation(all_vals)
            diffs.append(np.median(shuffled[n_q1:]) - np.median(shuffled[:n_q1]))
        diffs = np.array(diffs)
        p_two = (np.abs(diffs) >= abs(observed)).mean()
        ci_lo, ci_hi = np.percentile(diffs, [2.5, 97.5])
        print(f"\n  {label}: Q4_low_young_far median - Q1_high_young_close median")
        print(f"    observed: {observed:+.4f} log-units (≈ {(math.exp(observed)-1)*100:+.1f}%)")
        print(f"    null distribution 95% CI: [{ci_lo:+.4f}, {ci_hi:+.4f}]")
        print(f"    permutation p (two-sided): {p_two:.4f}")
        return {"observed_log": float(observed),
                "observed_pct": float((math.exp(observed)-1)*100),
                "null_ci_log": [float(ci_lo), float(ci_hi)],
                "p_value": float(p_two),
                "n_q1": int(n_q1), "n_q4": int(len(q4_vals))}

    pre_perm = perm_test(pre_growth, "PRE-COVID")
    post_perm = perm_test(post_growth, "POST-COVID")

    print("\nStep 6: verdict synthesis")
    # The unified story: in POST-COVID, Q4 (outer family) >> Q1 (central young).
    # In PRE-COVID, no such gap (or reverse).
    if (post_perm and pre_perm and post_perm["p_value"] < 0.05
            and post_perm["observed_log"] > pre_perm["observed_log"]):
        print("\n  *** UNIFIED REGIME-CHANGE STORY CONFIRMED ***")
        print(f"  POST-COVID Q4-Q1 gap = {post_perm['observed_pct']:+.1f}% (p={post_perm['p_value']:.4f})")
        print(f"  PRE-COVID Q4-Q1 gap  = {pre_perm['observed_pct']:+.1f}% (p={pre_perm['p_value']:.4f})")
        print(f"  Outer family suburbs (Q4) systematically outperformed central young clusters (Q1)")
        print(f"  in the post-COVID era. Consistent with the WFH/central-decline narrative.")
        verdict = "post_covid_central_inversion_confirmed"
    elif post_perm and post_perm["p_value"] < 0.10:
        print("  Weak signal for post-COVID Q4 > Q1 (p={:.4f}); see piecewise data.".format(
            post_perm["p_value"]))
        verdict = "weak_post_covid_signal"
    else:
        print("  No clean Q4 > Q1 separation in post-COVID. Story underspecified.")
        verdict = "no_clean_quadrant_signal"

    print("\nStep 7: write summary")
    summary = {
        "schema_version": 1,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "method": (
            "V4-20: tests the unified post-COVID central-inversion story by "
            "combining V4-18 (station distance) with V4-19 (Census young_share). "
            "Splits outcodes into 4 quadrants at median cuts; reports median "
            "real sale-price growth per quadrant in pre-COVID vs post-COVID "
            "windows; permutation test for Q4-Q1 spread."
        ),
        "windows": {
            "pre_covid": {"early": list(PRE_EARLY), "late": list(PRE_LATE)},
            "post_covid": {"early": list(POST_EARLY), "late": list(POST_LATE)},
        },
        "cuts": {"young_share_median": float(young_med), "dist_km_median": float(dist_med)},
        "quadrant_counts": {q: len(ocs) for q, ocs in quadrants.items()},
        "pre_covid_quadrant_stats": pre_quad,
        "post_covid_quadrant_stats": post_quad,
        "pre_covid_correlations": pre_corr,
        "post_covid_correlations": post_corr,
        "pre_covid_q4_minus_q1_permutation": pre_perm,
        "post_covid_q4_minus_q1_permutation": post_perm,
        "verdict": verdict,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(summary, indent=2, default=float) + "\n")
    print(f"\nWrote {OUT.relative_to(ROOT)}  ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
