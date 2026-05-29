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


# V4-7: classify outcodes geographically for ULEZ-style policies.
# Crude but defensible: based on postcode-district letter prefix.
CENTRAL_POSTCODE_PREFIXES = (
    # Central London: Congestion Charge zone roughly = ULEZ 2019
    "EC", "WC", "W1", "SW1", "SE1", "E1", "N1",
)
INNER_RING_PREFIXES = (
    # Inner ring inside North/South Circular roughly = ULEZ 2021 expansion
    "E2", "E3", "E5", "E8", "E9", "E14",
    "N4", "N5", "N7", "N16", "N19",
    "NW1", "NW3", "NW5", "NW8",
    "SE3", "SE4", "SE5", "SE7", "SE8", "SE10", "SE11", "SE13", "SE14", "SE15", "SE16", "SE17",
    "SW2", "SW3", "SW4", "SW5", "SW6", "SW7", "SW8", "SW9", "SW10", "SW11",
    "W2", "W6", "W8", "W9", "W10", "W11", "W12", "W14",
)


def classify_geographic_zone(outcode):
    """Return one of 'central' / 'inner_ring' / 'outer'."""
    for p in CENTRAL_POSTCODE_PREFIXES:
        if outcode.startswith(p):
            return "central"
    for p in INNER_RING_PREFIXES:
        if outcode.startswith(p):
            return "inner_ring"
    return "outer"


def split_outcodes_by_geography(centroids, treated_pattern, control_pattern):
    """Return (treated, control) sets based on geographic patterns."""
    treated, control = set(), set()
    for oc in centroids:
        zone = classify_geographic_zone(oc)
        if treated_pattern == "central_only" and zone == "central":
            treated.add(oc)
        elif treated_pattern == "inner_ring" and zone == "inner_ring":
            treated.add(oc)
        elif treated_pattern == "outer_london" and zone == "outer":
            treated.add(oc)
        if control_pattern == "central_london" and zone == "central":
            control.add(oc)
        elif control_pattern == "outer_london" and zone == "outer":
            control.add(oc)
        elif control_pattern == "outer_beyond_a406" and zone == "outer":
            control.add(oc)
    return treated, control


def analyse_policy(policy, series_by_oc, centroids=None):
    """Per-policy differential placebo. Uses geographic split if the
    policy has a geographic_split block (V4-7 ULEZ); otherwise the
    default V4-5 investor-share splitter."""
    effective = policy.get("effective_date") or policy["announcement_date"]
    print(f"\n=== {policy['id']} (effective {effective}) ===")

    geo_split = policy.get("geographic_split")
    if geo_split and centroids:
        # V4-7: geographic ULEZ-style splitter
        treated_pattern = geo_split.get("treated_outcodes_pattern", "")
        control_pattern = geo_split.get("control_outcodes_pattern", "")
        # NOTE: split_outcodes_by_geography returns (treated, control) — so
        # treated maps to high_set and control to low_set (high_minus_low is
        # treated_minus_control, so a negative step = policy hurt treated).
        high_set, low_set = split_outcodes_by_geography(
            centroids, treated_pattern, control_pattern)
        splitter_year = None
        splitter_kind = f"geographic ({treated_pattern} vs {control_pattern})"
    else:
        # V4-5: investor-share splitter
        eff_year = int(effective[:4])
        splitter_year = eff_year - 1
        investor_share = load_investor_share_for_year(splitter_year)
        if not investor_share:
            investor_share = load_investor_share_for_year(2014)
            if not investor_share:
                print(f"  no investor_share data for splitter; skipping")
                return None
            splitter_year = 2014
        low_set, high_set = split_outcodes_by_investor_share(investor_share)
        splitter_kind = f"investor_share tercile (split year {splitter_year})"
    print(f"  splitter: {splitter_kind}")
    print(f"  control (low/comparator): {len(low_set)} outcodes, "
          f"treated (high): {len(high_set)} outcodes")
    if not low_set or not high_set:
        print(f"  empty splitter set, skipping")
        return None

    low_series = weighted_mean_series_by_set(series_by_oc, low_set)
    high_series = weighted_mean_series_by_set(series_by_oc, high_set)
    if not low_series or not high_series:
        print(f"  no series data; skipping")
        return None
    print(f"  control series: {len(low_series)} months, "
          f"treated series: {len(high_series)} months")

    # DiD: does treated depart from control at the effective date?
    did = v3.did_step_test(
        high_series, low_series,
        anchor_date=effective,
        window_years=WINDOW_YEARS,
        n_permutations=N_PERMUTATIONS)

    # A NEGATIVE step = treated underperformed vs control after policy
    # (consistent with policy hurting the treated group).
    expected_neg = (policy["kind"] in
                    {"tax_surcharge", "tax_change", "regulation",
                     "regulation_proposed", "regulation_emergency",
                     "regulation_geographic"})

    return {
        "id": policy["id"],
        "name": policy["name"],
        "kind": policy["kind"],
        "effective_date": effective,
        "splitter_kind": splitter_kind,
        "splitter_year": splitter_year,
        "n_control_outcodes": len(low_set),
        "n_treated_outcodes": len(high_set),
        "step_magnitude_treated_minus_control_log": did["step_magnitude"],
        "step_magnitude_treated_minus_control_pct": did["step_magnitude_pct"],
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

    # Load outcode centroids for geographic-split policies
    centroids = {}
    cp = ROOT / "data" / "outcode_centroids.json"
    if cp.exists():
        centroids = json.loads(cp.read_text())["outcodes"]

    results = []
    for p in policies:
        try:
            r = analyse_policy(p, series_by_oc, centroids=centroids)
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
              f"{r['step_magnitude_treated_minus_control_pct']:+8.2f}% "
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
