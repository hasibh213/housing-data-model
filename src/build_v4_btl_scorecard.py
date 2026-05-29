#!/usr/bin/env python3
"""
build_v4_btl_scorecard.py — V4-28 (analysis/v4_btl_scorecard.json).

Builds a per-outcode Buy-To-Let (BTL) scorecard combining:
  - V4-19 young_share (Census 2021)         — demand-side proxy for renter pool
  - V4-27 yield_divergence post-COVID       — the rental-rose-sale-flat gap
  - V4-2  investor_share recent             — existing BTL infrastructure
  - V4-9  rental_growth LA recent           — corroborating rental signal
  - V4-3  jobs accessibility                — what renters value
  - V4-15 search_delta (Google Trends)      — attention signal

Rationale: this is DISTINCT from the V4-15 v2 (mean-reversion) and V4-24
v3 (regime-aware) shortlists. The v2/v3 picks bet on PRICE recovery. The
BTL picks bet on YIELD expansion + steady rental income — i.e. capital
gain may be 0% but if rent/price ratio improves, the cash-on-cash return
rises every year. V4-27 confirmed post-COVID that young clusters have a
+0.59pp/yr yield advantage.

Scoring:
  btl_score = z(yield_div_post) * 0.30
            + z(young_share)    * 0.25
            + z(rental_growth)  * 0.20
            + z(investor_share) * 0.15  (capped at 40% — saturation point)
            + z(accessibility)  * 0.05
            + z(search_delta)   * 0.05

z = standard normalised score within the M25 set.

Filters: outcode must have at least 30 transactions in 2020-2024 (basic
liquidity gate) AND not be one of the 'central business district' tiny
outcomes (EC, SW1A/E/Y, W1B-T, WC1A-2R, EC1-4 sub-zones) which have too
few residential transactions for the signals to be stable.

Output: analysis/v4_btl_scorecard.json (top 20 + diagnostic table)
"""
import csv
import json
import math
import re
import time
from pathlib import Path

import duckdb
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
YOUNG = ROOT / "data" / "young_share_by_outcode.csv"
YIELD = ROOT / "data" / "yield_divergence_by_outcode_year.csv"
INVESTOR = ROOT / "data" / "investor_share.csv"
RENTAL_GROWTH = ROOT / "data" / "rental_growth_by_la_year.csv"
OUTCODE_TO_LA = ROOT / "data" / "outcode_to_la.csv"
JOBS_ACCESS = ROOT / "data" / "jobs_accessibility.csv"
GOOGLE_TRENDS = ROOT / "data" / "google_trends_watchlist.csv"
M25 = ROOT / "data" / "m25.parquet"
SHORTLIST_V2 = ROOT / "analysis" / "v4_investment_shortlist_v2.json"
SHORTLIST_V3 = ROOT / "analysis" / "v4_investment_shortlist_v3.json"
OUT = ROOT / "analysis" / "v4_btl_scorecard.json"

# Tiny central-business outcomes (sparse residential) — exclude.
BUSINESS_OUTCODES = re.compile(
    r"^(EC[1-4][A-Z]?[A-Z]?|SW1[A-Z]|W1[A-T]|WC[12][A-R]|E20)$"
)
MIN_TXNS_2020_2024 = 30

WEIGHTS = {
    "yield_div_post": 0.30,
    "young_share":    0.25,
    "rental_growth":  0.20,
    "investor_share": 0.15,
    "accessibility":  0.05,
    "search_delta":   0.05,
}
INVESTOR_CAP = 40.0  # share above this saturates


def zscore(values_dict):
    """Standard-normalise (mean=0, std=1). Returns dict same keys."""
    vs = np.array([v for v in values_dict.values() if v is not None and not np.isnan(v)])
    if len(vs) < 2:
        return {k: 0.0 for k in values_dict}
    mu, sd = vs.mean(), vs.std()
    if sd == 0:
        return {k: 0.0 for k in values_dict}
    return {k: (v - mu) / sd if v is not None and not np.isnan(v) else 0.0
            for k, v in values_dict.items()}


def main():
    t0 = time.time()
    duckdb.sql("PRAGMA disable_progress_bar")

    print("Step 1: load all signal sources")

    # young_share
    young = {}
    with YOUNG.open() as f:
        for r in csv.DictReader(f):
            try:
                young[r["outcode"]] = float(r["share_20_34"])
            except (KeyError, ValueError):
                pass
    print(f"  young_share: {len(young)} outcodes")

    # yield divergence — post-COVID mean
    yd_post = {}
    with YIELD.open() as f:
        for r in csv.DictReader(f):
            try:
                yr = int(r["year"])
                if 2020 <= yr <= 2024:
                    yd_post.setdefault(r["outcode"], []).append(float(r["yield_divergence"]))
            except (KeyError, ValueError):
                continue
    yd_post = {oc: sum(vs) / len(vs) for oc, vs in yd_post.items() if vs}
    print(f"  yield_divergence 2020-24: {len(yd_post)} outcodes")

    # investor share — recent 3y mean
    inv = {}
    with INVESTOR.open() as f:
        for r in csv.DictReader(f):
            try:
                inv.setdefault(r["outcode"], {})[int(r["year"])] = float(r["investor_share_pct"])
            except (KeyError, ValueError):
                continue
    investor_recent = {}
    for oc, by_y in inv.items():
        if not by_y:
            continue
        recent = sorted(by_y.keys())[-3:]
        investor_recent[oc] = sum(by_y[y] for y in recent) / len(recent)
    print(f"  investor_share (3y mean): {len(investor_recent)} outcodes")

    # LA-level rental growth → outcode (3y mean)
    rental_by_la = {}
    with RENTAL_GROWTH.open() as f:
        for r in csv.DictReader(f):
            try:
                if r.get("rental_yoy_pct") and 2021 <= int(r["year"]) <= 2024:
                    rental_by_la.setdefault(r["la_name"], []).append(float(r["rental_yoy_pct"]))
            except (KeyError, ValueError):
                continue
    rental_la = {la: sum(vs) / len(vs) for la, vs in rental_by_la.items() if vs}
    rental_by_oc = {}
    with OUTCODE_TO_LA.open() as f:
        for r in csv.DictReader(f):
            la = r["primary_la"]
            if la in rental_la:
                rental_by_oc[r["outcode"]] = rental_la[la]
    print(f"  rental_growth (mapped): {len(rental_by_oc)} outcodes")

    # accessibility
    accessibility = {}
    with JOBS_ACCESS.open() as f:
        for r in csv.DictReader(f):
            try:
                accessibility[r["outcode"]] = float(r["accessibility_score"])
            except (KeyError, ValueError):
                continue
    print(f"  accessibility: {len(accessibility)} outcodes")

    # Google Trends search delta — only V4-15 watchlist has these
    search_delta = {}
    if GOOGLE_TRENDS.exists():
        with GOOGLE_TRENDS.open() as f:
            for r in csv.DictReader(f):
                try:
                    search_delta[r["outcode"]] = float(r["delta_pct"])
                except (KeyError, ValueError):
                    continue
    print(f"  google_trends_delta: {len(search_delta)} outcodes (V4 watchlist only)")

    # Liquidity gate: txn count 2020-2024
    print("\nStep 2: liquidity gate (txns 2020-2024 ≥ 30)")
    counts = duckdb.sql(f"""
        SELECT outcode, count(*) AS n
        FROM '{M25}'
        WHERE outcode IS NOT NULL AND year BETWEEN 2020 AND 2024
        GROUP BY outcode
    """).df()
    txn_count = dict(zip(counts["outcode"], counts["n"]))
    eligible = {oc for oc, n in txn_count.items()
                if n >= MIN_TXNS_2020_2024 and not BUSINESS_OUTCODES.match(oc)}
    print(f"  {len(eligible)} eligible outcomes (filtered out {len(txn_count) - len(eligible)} tiny/business)")

    # Universe: must have all 4 core signals
    universe = eligible & set(young) & set(yd_post) & set(rental_by_oc)
    print(f"  universe with all core signals: {len(universe)}")

    print("\nStep 3: z-score each signal across universe")
    investor_capped = {oc: min(investor_recent.get(oc, np.nan), INVESTOR_CAP)
                       for oc in universe}
    z_yield = zscore({oc: yd_post[oc] for oc in universe})
    z_young = zscore({oc: young[oc] for oc in universe})
    z_rental = zscore({oc: rental_by_oc[oc] for oc in universe})
    z_invest = zscore(investor_capped)
    z_access = zscore({oc: accessibility.get(oc, np.nan) for oc in universe})
    z_search = zscore({oc: search_delta.get(oc, np.nan) for oc in universe})

    print("\nStep 4: compute BTL score per outcode")
    scored = []
    for oc in universe:
        score = (
            WEIGHTS["yield_div_post"]  * z_yield.get(oc, 0)
            + WEIGHTS["young_share"]   * z_young.get(oc, 0)
            + WEIGHTS["rental_growth"] * z_rental.get(oc, 0)
            + WEIGHTS["investor_share"] * z_invest.get(oc, 0)
            + WEIGHTS["accessibility"] * z_access.get(oc, 0)
            + WEIGHTS["search_delta"]  * z_search.get(oc, 0)
        )
        scored.append({
            "outcode": oc,
            "btl_score": float(score),
            "yield_divergence_post_pp": round(yd_post[oc], 2),
            "young_share_pct": round(young[oc] * 100, 1),
            "rental_growth_yoy_pct": round(rental_by_oc[oc], 1),
            "investor_share_recent_pct": round(investor_recent.get(oc, 0), 1) if oc in investor_recent else None,
            "accessibility_score": round(accessibility.get(oc, 0), 2) if oc in accessibility else None,
            "search_delta_pct": round(search_delta.get(oc, 0), 1) if oc in search_delta else None,
            "n_txns_2020_2024": int(txn_count[oc]),
        })
    scored.sort(key=lambda x: x["btl_score"], reverse=True)

    print("\nStep 5: annotate top 20 with v2/v3 shortlist membership")
    v2_ocs = {p["outcode"] for p in json.loads(SHORTLIST_V2.read_text()).get("ranked", [])}
    v3_doc = json.loads(SHORTLIST_V3.read_text())
    v3_ocs = {p["outcode"] for p in v3_doc.get("v2_shortlist_with_regime_context", [])}
    v3_green = {p["outcode"] for p in v3_doc.get("v2_shortlist_with_regime_context", [])
                if p.get("regime_flag") == "GREEN"}
    bull_ocs = {p["outcode"] for p in v3_doc.get("regime_aligned_bull_list_top15", [])}
    for r in scored[:30]:
        r["in_v2_shortlist"] = r["outcode"] in v2_ocs
        r["in_v3_green"] = r["outcode"] in v3_green
        r["in_q4_bull_list"] = r["outcode"] in bull_ocs

    print("\n  TOP 20 BTL picks:")
    print(f"  {'rank':>4}  {'outcode':<6}  {'score':>5}  {'yield':>6}  {'young':>5}  "
          f"{'rent_yoy':>7}  {'inv':>4}  {'in_v2':>5}  {'q4_bull':>6}")
    for i, r in enumerate(scored[:20], 1):
        in_v2 = "✓" if r["in_v2_shortlist"] else "-"
        in_q4 = "✓" if r["in_q4_bull_list"] else "-"
        inv = f"{r['investor_share_recent_pct']:.0f}%" if r["investor_share_recent_pct"] else "n/a"
        print(f"  {i:>4}  {r['outcode']:<6}  {r['btl_score']:>+5.2f}  "
              f"{r['yield_divergence_post_pp']:>+5.2f}  "
              f"{r['young_share_pct']:>4.1f}%  {r['rental_growth_yoy_pct']:>+6.1f}%  "
              f"{inv:>4}  {in_v2:>5}  {in_q4:>6}")

    print("\nStep 6: write JSON")
    summary = {
        "schema_version": 1,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "method": (
            "V4-28: per-outcode Buy-To-Let scorecard. Distinct from V4-15 v2 "
            "(price mean-reversion) and V4-24 v3 (regime-hedged). Bets on "
            "yield expansion + rental income, anchored on V4-27's post-COVID "
            "renters-not-buyers thesis confirmation. Weighted z-score across "
            "6 signals; liquidity-gated."
        ),
        "weights": WEIGHTS,
        "filters": {
            "min_txns_2020_2024": MIN_TXNS_2020_2024,
            "exclude_business_outcodes_regex": BUSINESS_OUTCODES.pattern,
        },
        "n_eligible": len(eligible),
        "n_universe_with_all_signals": len(universe),
        "top20": scored[:20],
        "next10": scored[20:30],
        "interpretation_note": (
            "btl_score is a relative z-rank within the M25 universe. Positive "
            "= above-average BTL appeal on combined signals; negative = below. "
            "in_v2_shortlist + high btl_score = confluence (rare). q4_bull_list "
            "outcomes here = double-confirmed regime-aligned BTL picks."
        ),
        "warning": (
            "This is a SCREENING tool. Spot-check each pick: visit, check "
            "lease length, BTL EPC requirements (C by 2030), HMO licensing in "
            "the council, current rental listings, void rates, and yield "
            "LEVEL (this scorecard ranks yield CHANGE, not yield height)."
        ),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(summary, indent=2, default=float) + "\n")
    print(f"\nWrote {OUT.relative_to(ROOT)}  ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
