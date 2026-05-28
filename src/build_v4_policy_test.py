#!/usr/bin/env python3
"""
build_v4_policy_test.py — V4-5 (analysis/v4_policy_test.json).

For each UK housing policy event in data/policy_events.json, run a
differential placebo test: compare investor-heavy outcodes vs owner-
occupier-heavy outcodes in a ±2y window around the effective date.

If the policy hit landlords/investors specifically (as documented in
policy_events.json's description), we expect to see a price-step
differential between high-investor-share and low-investor-share outcodes
around the effective date — even though the policy applied nationally.

Splitter: data/investor_share.csv. For each event, split outcodes by
their investor_share_pct in the year BEFORE the effective date:
  - "investor-heavy"  = top tercile
  - "owner-occupier-heavy" = bottom tercile

Test: did_step_test from src/v3.py on the (investor_heavy_mean −
owner_occupier_heavy_mean) log-real price difference series, anchored at
the effective date, ±2y window.

Output: analysis/v4_policy_test.json — per-policy step magnitude + p-value.
"""
import csv
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import duckdb
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v3

ROOT = Path(__file__).resolve().parent.parent
M25_PARQUET = ROOT / "data" / "m25.parquet"
CPI_CSV = ROOT / "data" / "cpi.csv"
INVESTOR_SHARE_CSV = ROOT / "data" / "investor_share.csv"
POLICY_EVENTS = ROOT / "data" / "policy_events.json"
OUT = ROOT / "analysis" / "v4_policy_test.json"

WINDOW_YEARS = 2
N_PERMUTATIONS = 500
TERCILE_LOW = 1.0 / 3.0
TERCILE_HIGH = 2.0 / 3.0


def load_investor_share_for_year(year):
    """Return {outcode: investor_share_pct} for the given year."""
    out = {}
    with INVESTOR_SHARE_CSV.open() as f:
        for r in csv.DictReader(f):
            if int(r["year"]) == year:
                out[r["outcode"]] = float(r["investor_share_pct"])
    return out


def build_log_real_series_by_outcode(parquet_path, cpi):
    print(f"Building monthly log-real series ...")
    df = duckdb.sql(f"""
        SELECT outcode, year, month(date) AS month,
               median(ln(CAST(price AS DOUBLE))) AS log_median
        FROM '{parquet_path}'
        WHERE year >= 2010 AND price IS NOT NULL AND price > 0
          AND outcode IS NOT NULL
        GROUP BY outcode, year, month(date)
        ORDER BY outcode, year, month
    """).df()
    base = cpi.get((2020, 7))
    series = defaultdict(list)
    for _, r in df.iterrows():
        y, m = int(r["year"]), int(r["month"])
        c = cpi.get((y, m))
        if c is None or c == 0:
            continue
        series[r["outcode"]].append((y, m, float(r["log_median"]) + math.log(base / c)))
    return series


def weighted_mean_series_by_set(series_by_oc, outcode_set):
    """Equally-weighted mean per month across given outcode set."""
    cells = defaultdict(list)
    for oc in outcode_set:
        if oc not in series_by_oc:
            continue
        for (y, m, v) in series_by_oc[oc]:
            cells[(y, m)].append(v)
    return [(y, m, sum(vs) / len(vs))
            for (y, m), vs in sorted(cells.items()) if vs]


def split_outcodes_by_investor_share(investor_share, low_q=TERCILE_LOW, high_q=TERCILE_HIGH):
    """Return (low_set, high_set) by tercile."""
    if not investor_share:
        return set(), set()
    values = sorted(investor_share.values())
    n = len(values)
    low_threshold = values[int(n * low_q)]
    high_threshold = values[int(n * high_q)]
    low = {oc for oc, v in investor_share.items() if v <= low_threshold}
    high = {oc for oc, v in investor_share.items() if v >= high_threshold}
    return low, high


def analyse_policy(policy, series_by_oc):
    """Per-policy differential placebo."""
    effective = policy.get("effective_date") or policy["announcement_date"]
    print(f"\n=== {policy['id']} (effective {effective}) ===")

    # Use year-1 investor share to split (avoid contamination by post-treatment)
    eff_year = int(effective[:4])
    splitter_year = eff_year - 1
    investor_share = load_investor_share_for_year(splitter_year)
    if not investor_share:
        # First year of investor_share is 2014; if event is before, use 2014
        investor_share = load_investor_share_for_year(2014)
        if not investor_share:
            print(f"  no investor_share data for splitter; skipping")
            return None
        splitter_year = 2014

    low_set, high_set = split_outcodes_by_investor_share(investor_share)
    print(f"  splitter year {splitter_year}: {len(low_set)} low-investor + {len(high_set)} high-investor outcodes")

    low_series = weighted_mean_series_by_set(series_by_oc, low_set)
    high_series = weighted_mean_series_by_set(series_by_oc, high_set)
    if not low_series or not high_series:
        print(f"  no series data; skipping")
        return None
    print(f"  low-investor series: {len(low_series)} months, "
          f"high-investor series: {len(high_series)} months")

    # DiD: does high-investor depart from low-investor at the effective date?
    # We test the "step" on the (high - low) difference series.
    did = v3.did_step_test(
        high_series, low_series,
        anchor_date=effective,
        window_years=WINDOW_YEARS,
        n_permutations=N_PERMUTATIONS)

    # A NEGATIVE step would mean high-investor outcodes UNDER-performed
    # vs low-investor after the policy — consistent with "policy hurt
    # investors" hypothesis. Positive step = high-investor outperformed
    # (policy didn't hit them, or even helped — unlikely but possible).
    expected_neg = (policy["kind"] in
                    {"tax_surcharge", "tax_change", "regulation",
                     "regulation_proposed", "regulation_emergency"})

    return {
        "id": policy["id"],
        "name": policy["name"],
        "kind": policy["kind"],
        "effective_date": effective,
        "splitter_year": splitter_year,
        "n_low_investor_outcodes": len(low_set),
        "n_high_investor_outcodes": len(high_set),
        "step_magnitude_high_minus_low_log": did["step_magnitude"],
        "step_magnitude_high_minus_low_pct": did["step_magnitude_pct"],
        "permutation_p_value": did["p_value"],
        "step_significant": did["passes"] or (did["p_value"] < 0.05),
        "step_direction_matches_hypothesis": (
            did["step_magnitude"] < 0 if expected_neg
            else did["step_magnitude"] > 0
        ),
        "n_obs_pre": did["n_obs_pre"],
        "n_obs_post": did["n_obs_post"],
    }


def main():
    t0 = time.time()
    duckdb.sql("PRAGMA disable_progress_bar")

    cpi = v3.load_cpi(CPI_CSV)
    series_by_oc = build_log_real_series_by_outcode(M25_PARQUET, cpi)
    print(f"  {len(series_by_oc)} outcodes with series")

    policies = json.loads(POLICY_EVENTS.read_text())["events"]
    print(f"\n{len(policies)} policy events to test")

    results = []
    for p in policies:
        try:
            r = analyse_policy(p, series_by_oc)
            if r:
                results.append(r)
        except Exception as e:
            print(f"  ERROR on {p['id']}: {type(e).__name__}: {e}")

    # Meta-summary
    n_signif = sum(1 for r in results if r["permutation_p_value"] < 0.05)
    n_direction = sum(1 for r in results if r["step_direction_matches_hypothesis"])

    print(f"\n{'='*100}")
    print(f"{'policy':<50} {'eff_date':<12} {'step_%':>9} {'p':>7}  sig  dir_ok")
    print('-' * 100)
    for r in results:
        sig = "YES" if r["permutation_p_value"] < 0.05 else "no"
        dir_ok = "YES" if r["step_direction_matches_hypothesis"] else "no"
        print(f"{r['id']:<50} {r['effective_date']:<12} "
              f"{r['step_magnitude_high_minus_low_pct']:+8.2f}% "
              f"{r['permutation_p_value']:>7.4f}  {sig:>3}  {dir_ok}")
    print(f"{'='*100}")
    print(f"\n  policies tested:                     {len(results)}")
    print(f"  policies with significant step:      {n_signif}")
    print(f"  policies with step in expected direction: {n_direction}")

    summary = {
        "schema_version": 1,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "test_specification": {
            "splitter": "investor_share_pct tercile (high vs low)",
            "window_years": WINDOW_YEARS,
            "n_permutations": N_PERMUTATIONS,
            "anchor": "effective_date (fallback announcement_date)",
            "notes": (
                "Differential placebo: does the policy effect on high-investor-"
                "share outcodes diverge from low-investor-share outcodes at "
                "the policy's effective date? A negative step magnitude means "
                "high-investor outcodes UNDER-performed vs low-investor "
                "post-policy — consistent with policy hurting investors."
            ),
        },
        "policies_analysed": len(results),
        "policies_significant_p_lt_005": n_signif,
        "policies_direction_matches": n_direction,
        "per_policy": results,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(summary, indent=2, default=float) + "\n")
    print(f"\nWrote {OUT.relative_to(ROOT)}  ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
