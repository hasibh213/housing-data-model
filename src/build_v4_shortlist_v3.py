#!/usr/bin/env python3
"""
build_v4_shortlist_v3.py — V4-24 (analysis/v4_investment_shortlist_v3.json).

Stacks the V4-15 v2 shortlist (Renters' Rights mean-reversion candidates) with
the V4-18..22 honest-signal findings to produce a regime-aware ranking.

V4-15 v2 thesis (status quo):
  "These outcodes fell hard after Renters' Rights 2024-09; high BTL exposure
  means they're forced sellers; mean reversion is likely → BUY."

V4-18..22 contra-thesis:
  "Post-COVID, central young clusters have STRUCTURALLY underperformed by
  ~8% vs outer family suburbs. The WFH/SDLT story may persist. Some 'fell'
  outcodes will keep falling, not bounce."

Resolution: do NOT collapse to a single number. Present both. For each v2
outcode, attach:
  - Quadrant (Q1..Q4) per V4-20 (young_share × station_distance medians)
  - Census young_share (V4-19)
  - Real sale-price growth 2018/19→2024/26 (the post-COVID era)
  - "regime_flag": GREEN (Q4 — WFH persistence is a tailwind for this pick)
                   AMBER (Q2/Q3 — mixed)
                   RED   (Q1 — WFH persistence is a headwind)
  - v3_regime_adjusted_score = v2_score
        + 5 * (1 if Q4 else 0)            # outer-family bonus
        - 5 * (1 if Q1 else 0)            # central-young penalty
        - 10 * max(0, young_share - 0.30) # extra penalty for very-young

Also build a parallel "regime-aligned bull list": top-10 outcomes by v3_score
that are Q4 (low-young + far-station). These are the picks that benefit from
EITHER mean-reversion OR continued WFH/central-decline.

Output: analysis/v4_investment_shortlist_v3.json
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
SHORTLIST_V2 = ROOT / "analysis" / "v4_investment_shortlist_v2.json"
YOUNG_CSV = ROOT / "data" / "young_share_by_outcode.csv"
STATION_DIST_JSON = ROOT / "data" / "outcode_station_distance.json"
M25 = ROOT / "data" / "m25.parquet"
CPI = ROOT / "data" / "cpi.csv"
OUT = ROOT / "analysis" / "v4_investment_shortlist_v3.json"


def real_post_covid_growth():
    """Median log-real sale-price growth 2018/19 → 2024/26 per outcode."""
    duckdb.sql("PRAGMA disable_progress_bar")
    cpi = v3.load_cpi(CPI)
    base = cpi.get((2020, 7))
    df = duckdb.sql(f"""
        SELECT outcode, year, month(date) AS month,
               ln(CAST(price AS DOUBLE)) AS log_price
        FROM '{M25}'
        WHERE outcode IS NOT NULL AND price > 0
          AND ((year BETWEEN 2018 AND 2019) OR (year BETWEEN 2024 AND 2026))
    """).df()
    log_real = []
    for _, r in df.iterrows():
        c = cpi.get((int(r["year"]), int(r["month"])))
        if c and c > 0:
            log_real.append(float(r["log_price"]) + math.log(base / c))
        else:
            log_real.append(np.nan)
    df["log_real"] = log_real
    df = df.dropna(subset=["log_real"])
    df["period"] = df["year"].apply(lambda y: "early" if y <= 2019 else "late")
    pivot = df.groupby(["outcode", "period"])["log_real"].median().unstack()
    pivot["growth"] = pivot["late"] - pivot["early"]
    return pivot.dropna(subset=["growth"])["growth"].to_dict()


def main():
    t0 = time.time()

    print("Step 1: load V4-15 v2 shortlist")
    v2 = json.loads(SHORTLIST_V2.read_text())
    print(f"  {len(v2.get('ranked', []))} outcodes in v2 shortlist")

    print("\nStep 2: load young_share + station_distance")
    young = {}
    with YOUNG_CSV.open() as f:
        for r in csv.DictReader(f):
            try:
                young[r["outcode"]] = float(r["share_20_34"])
            except (KeyError, ValueError):
                pass
    sd = json.loads(STATION_DIST_JSON.read_text())["outcodes"]
    dist = {oc: info["dist_km"] for oc, info in sd.items()
            if info.get("dist_km") is not None}
    print(f"  young_share for {len(young)} outcodes; station_dist for {len(dist)} outcodes")

    print("\nStep 3: compute medians for quadrant cuts (full M25 population)")
    common = set(young) & set(dist)
    print(f"  {len(common)} outcodes with both signals")
    young_med = float(np.median([young[oc] for oc in common]))
    dist_med = float(np.median([dist[oc] for oc in common]))
    print(f"  cuts: young_med={young_med:.3f}, dist_med={dist_med:.2f}km")

    def quadrant(oc):
        if oc not in young or oc not in dist:
            return "unknown"
        y, d = young[oc], dist[oc]
        if y > young_med and d <= dist_med:
            return "Q1_high_young_close"
        elif y > young_med and d > dist_med:
            return "Q2_high_young_far"
        elif y <= young_med and d <= dist_med:
            return "Q3_low_young_close"
        else:
            return "Q4_low_young_far"

    print("\nStep 4: compute post-COVID growth per outcode (2018/19→2024/26)")
    post_growth = real_post_covid_growth()
    print(f"  computed for {len(post_growth)} outcodes")

    print("\nStep 5: enrich v2 picks with quadrant + young + post-growth")
    enriched = []
    for pick in v2.get("ranked", []):
        oc = pick["outcode"]
        q = quadrant(oc)
        ys = young.get(oc)
        ds = dist.get(oc)
        pg = post_growth.get(oc)
        # v3 regime-adjusted score
        v2_score = float(pick.get("refined_leverage_score", 0))
        bonus = 5.0 if q == "Q4_low_young_far" else 0.0
        penalty = 5.0 if q == "Q1_high_young_close" else 0.0
        very_young_penalty = max(0.0, (ys or 0) - 0.30) * 10
        v3_score = v2_score + bonus - penalty - very_young_penalty
        # Regime flag
        if q == "Q4_low_young_far":
            flag = "GREEN"
            flag_note = "outer family suburb — benefits from post-COVID trend"
        elif q == "Q1_high_young_close":
            flag = "RED"
            flag_note = "central young cluster — V4-18..22 show structural headwind"
        elif q == "unknown":
            flag = "GREY"
            flag_note = "no young_share / station-distance data"
        else:
            flag = "AMBER"
            flag_note = "mixed quadrant — bet is on mean-reversion not regime"

        enriched.append({
            **pick,
            "young_share": ys,
            "station_dist_km": ds,
            "quadrant": q,
            "post_covid_real_growth_log": pg,
            "post_covid_real_growth_pct": (math.exp(pg) - 1) * 100 if pg is not None else None,
            "v3_regime_adjusted_score": v3_score,
            "regime_flag": flag,
            "regime_note": flag_note,
        })

    enriched.sort(key=lambda x: x["v3_regime_adjusted_score"], reverse=True)

    print(f"\n  V3 RANKING (regime-adjusted):")
    print(f"  {'rank':>4}  {'outcode':<6}  {'v2':>6}  {'v3':>6}  {'flag':<5}  {'young':>5}  {'dist':>5}  {'post_pct':>8}  quadrant")
    for i, p in enumerate(enriched, 1):
        v2s = float(p.get("refined_leverage_score", 0))
        v3s = p["v3_regime_adjusted_score"]
        ys = p["young_share"]
        ds = p["station_dist_km"]
        pg = p["post_covid_real_growth_pct"]
        ys_str = f"{ys*100:.1f}%" if ys is not None else "n/a"
        ds_str = f"{ds:.1f}km" if ds is not None else "n/a"
        pg_str = f"{pg:+.1f}%" if pg is not None else "n/a"
        print(f"  {i:>4}  {p['outcode']:<6}  {v2s:>6.1f}  {v3s:>6.1f}  {p['regime_flag']:<5}  "
              f"{ys_str:>5}  {ds_str:>5}  {pg_str:>8}  {p['quadrant']}")

    print("\nStep 6: build parallel 'regime-aligned bull list' — Q4 picks across all M25")
    # All M25 outcodes that are Q4 AND have sales data, ranked by post-COVID
    # outperformance (which is the regime-persistence signal).
    q4_all = []
    for oc in sorted(common):
        if quadrant(oc) != "Q4_low_young_far":
            continue
        pg = post_growth.get(oc)
        if pg is None:
            continue
        q4_all.append({"outcode": oc, "young_share": young[oc],
                       "station_dist_km": dist[oc],
                       "post_covid_real_growth_log": pg,
                       "post_covid_real_growth_pct": (math.exp(pg) - 1) * 100})
    q4_all.sort(key=lambda x: x["post_covid_real_growth_pct"], reverse=True)
    print(f"  {len(q4_all)} Q4 outcodes total; showing top 15 by post-COVID growth:")
    for p in q4_all[:15]:
        print(f"    {p['outcode']:<6}  young={p['young_share']*100:>4.1f}%  "
              f"dist={p['station_dist_km']:>4.1f}km  post={p['post_covid_real_growth_pct']:+5.1f}%")

    print("\nStep 7: write JSON")
    summary = {
        "schema_version": 3,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "method": (
            "V4-24: V4-15 v2 shortlist re-ranked with V4-18..22 honest-signal "
            "findings layered in. Each pick gets quadrant, young_share, and "
            "post-COVID growth context. v3_regime_adjusted_score = v2_score "
            "+5 (Q4) -5 (Q1) -10*max(0, young_share-0.30). Regime flag traffic-"
            "lights the v2 mean-reversion thesis: GREEN = WFH-persistence "
            "ALSO favours, RED = WFH-persistence is a headwind."
        ),
        "quadrant_cuts": {"young_share_median": young_med, "dist_km_median": dist_med},
        "v2_shortlist_with_regime_context": enriched,
        "regime_aligned_bull_list_top15": q4_all[:15],
        "interpretation_note": (
            "GREEN picks survive both theses (mean-reversion OR regime). "
            "RED picks require the WFH/central-decline trend to REVERSE — "
            "if it persists, they may keep falling. AMBER picks are pure "
            "mean-reversion bets. Treat the v2 'fell hard' signal as one "
            "input; the regime quadrant is the second. Confluence of GREEN "
            "+ high v3_score is the strongest signal in the dataset."
        ),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(summary, indent=2, default=float) + "\n")
    print(f"\nWrote {OUT.relative_to(ROOT)}  ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
