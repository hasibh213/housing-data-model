#!/usr/bin/env python3
"""
build_v4_young_vs_yield.py — V4-27 (analysis/v4_young_vs_yield_divergence.json).

Tests the user's refined hypothesis: young people RENT, they don't BUY,
so areas with high young_share should have rising rental prices but flat
or falling sale prices — i.e. POSITIVE yield divergence.

Method:
  1. Load young_share per outcode (V4-19, Census 2021).
  2. Load yield_divergence per outcode-year (V4-17, rental_growth_la −
     sale_growth_outcode). Aggregate to per-outcode 5-year mean.
  3. Spearman ρ(young_share, mean_yield_divergence). If POSITIVE + sig,
     hypothesis confirmed.
  4. Also test on recent post-COVID window (2020-2024) specifically.
  5. Top/bottom 15 outcodes by yield divergence with young_share annotated.

Yield divergence interpretation:
  > 0 = rental rose faster than sale → yield EXPANDED → BTL opportunity
  < 0 = sale rose faster than rental → yield COMPRESSED → owner-occupier win
  ≈ 0 = balanced (rental and sale rose together)

If the user's thesis is right, the top yield-divergence outcomes should
be young-heavy (SW4, EC2A, E1 etc) and the bottom should be family
suburbs (KT, BR, HA).

Honest caveats:
  - rental_growth_la is LA-level, sale_growth_outcode is outcode-level.
    The 'divergence' inherits LA-level rental noise; it's directional
    but not pinpoint accurate.
  - Yield divergence != actual yield (we don't have rent/price ratios).
    It's the CHANGE in those underlying ratios.
  - Causation undetermined: young clusters may have high yield divergence
    because demand-side, OR because of regulatory/structural barriers to
    home-buying in those specific areas (planning, foreign restrictions).

Output: analysis/v4_young_vs_yield_divergence.json
"""
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr, pearsonr

ROOT = Path(__file__).resolve().parent.parent
YIELD = ROOT / "data" / "yield_divergence_by_outcode_year.csv"
YOUNG = ROOT / "data" / "young_share_by_outcode.csv"
OUT = ROOT / "analysis" / "v4_young_vs_yield_divergence.json"


def main():
    t0 = time.time()

    print("Step 1: load young_share + yield divergence series")
    young = {}
    with YOUNG.open() as f:
        for r in csv.DictReader(f):
            try:
                young[r["outcode"]] = float(r["share_20_34"])
            except (KeyError, ValueError):
                pass
    print(f"  {len(young)} outcodes with young_share")

    yield_by_oc = {}
    yield_by_oc_recent = {}  # 2020-2024 only
    with YIELD.open() as f:
        for r in csv.DictReader(f):
            oc = r["outcode"]
            try:
                yr = int(r["year"])
                yd = float(r["yield_divergence"])
            except (KeyError, ValueError):
                continue
            yield_by_oc.setdefault(oc, []).append(yd)
            if 2020 <= yr <= 2024:
                yield_by_oc_recent.setdefault(oc, []).append(yd)
    yield_mean = {oc: sum(vs) / len(vs) for oc, vs in yield_by_oc.items() if vs}
    yield_mean_recent = {oc: sum(vs) / len(vs) for oc, vs in yield_by_oc_recent.items() if vs}
    print(f"  {len(yield_mean)} outcodes with all-year yield divergence")
    print(f"  {len(yield_mean_recent)} outcodes with 2020-2024 yield divergence")

    print("\nStep 2: Spearman correlations")

    def corr(y_dict, yd_dict, label):
        common = set(y_dict) & set(yd_dict)
        if len(common) < 30:
            return None
        ocs = sorted(common)
        ys = [y_dict[oc] for oc in ocs]
        yds = [yd_dict[oc] for oc in ocs]
        rho_s, p_s = spearmanr(ys, yds)
        rho_p, p_p = pearsonr(ys, yds)
        med_y = np.median(ys)
        hi = [yd for oc, yd in zip(ocs, yds) if y_dict[oc] > med_y]
        lo = [yd for oc, yd in zip(ocs, yds) if y_dict[oc] <= med_y]
        print(f"\n  {label} (n={len(common)}):")
        print(f"    Spearman ρ = {rho_s:+.3f}  p={p_s:.4f}")
        print(f"    Pearson  ρ = {rho_p:+.3f}  p={p_p:.4f}")
        print(f"    median yield divergence:  high-young = {np.median(hi):+.2f}pp,  "
              f"low-young = {np.median(lo):+.2f}pp")
        print(f"    gap (high − low) = {np.median(hi) - np.median(lo):+.2f}pp")
        return {"n": len(common),
                "spearman_rho": float(rho_s), "spearman_p": float(p_s),
                "pearson_rho": float(rho_p), "pearson_p": float(p_p),
                "median_yield_high_young": float(np.median(hi)),
                "median_yield_low_young": float(np.median(lo)),
                "gap_high_minus_low_pp": float(np.median(hi) - np.median(lo))}

    full = corr(young, yield_mean, "young_share vs ALL-YEAR mean yield divergence")
    recent = corr(young, yield_mean_recent, "young_share vs 2020-2024 yield divergence")

    print("\nStep 3: top/bottom 15 outcodes by yield divergence (all-year)")
    sorted_yd = sorted(yield_mean.items(), key=lambda x: x[1], reverse=True)
    print(f"\n  TOP 15 (rental rose FASTER than sale — BTL expansion):")
    print(f"    {'outcode':<6}  {'yield_div':>9}  {'young':>5}")
    for oc, yd in sorted_yd[:15]:
        ys = young.get(oc)
        ys_str = f"{ys*100:.1f}%" if ys is not None else "n/a"
        print(f"    {oc:<6}  {yd:>+8.2f}pp  {ys_str:>5}")
    print(f"\n  BOTTOM 15 (sale rose FASTER than rental — yield compression):")
    print(f"    {'outcode':<6}  {'yield_div':>9}  {'young':>5}")
    for oc, yd in sorted_yd[-15:]:
        ys = young.get(oc)
        ys_str = f"{ys*100:.1f}%" if ys is not None else "n/a"
        print(f"    {oc:<6}  {yd:>+8.2f}pp  {ys_str:>5}")

    print("\nStep 4: verdict")
    if full and full["spearman_rho"] > 0.10 and full["spearman_p"] < 0.05:
        print(f"\n  *** USER'S 'RENTERS-NOT-BUYERS' THESIS CONFIRMED ***")
        print(f"  young_share POSITIVELY correlates with yield divergence")
        print(f"  (ρ={full['spearman_rho']:+.3f}, p={full['spearman_p']:.4f}).")
        print(f"  High-young outcodes have BTL-favourable yield expansion of "
              f"{full['gap_high_minus_low_pp']:+.2f}pp/yr more than low-young.")
        verdict = "thesis_confirmed"
    elif full and full["spearman_rho"] > 0:
        print(f"\n  WEAK SUPPORT for thesis: ρ={full['spearman_rho']:+.3f}, p={full['spearman_p']:.4f}")
        print(f"  Direction is right but not statistically significant at 5%.")
        verdict = "weak_support"
    elif full and full["spearman_rho"] < -0.10 and full["spearman_p"] < 0.05:
        print(f"\n  THESIS REJECTED: young_share is NEGATIVELY correlated with yield divergence.")
        print(f"  ρ={full['spearman_rho']:+.3f}, p={full['spearman_p']:.4f}")
        print(f"  In young-heavy areas, SALE outpaced RENTAL — opposite of expected.")
        verdict = "thesis_rejected"
    else:
        print(f"\n  No clear signal: ρ={full['spearman_rho']:+.3f}, p={full['spearman_p']:.4f}")
        verdict = "null"

    print("\nStep 5: write JSON")
    summary = {
        "schema_version": 1,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "method": (
            "V4-27: tests user's 'renters not buyers' thesis. If young people "
            "rent but don't buy, areas with high young_share should have "
            "rental growth > sale growth = positive yield divergence. "
            "Spearman ρ(young_share, mean yield divergence) per outcode."
        ),
        "correlation_all_years": full,
        "correlation_2020_2024": recent,
        "top15_yield_expansion": [
            {"outcode": oc, "mean_yield_divergence_pp": round(yd, 3),
             "young_share": round(young.get(oc) or 0, 4) if oc in young else None}
            for oc, yd in sorted_yd[:15]
        ],
        "bottom15_yield_compression": [
            {"outcode": oc, "mean_yield_divergence_pp": round(yd, 3),
             "young_share": round(young.get(oc) or 0, 4) if oc in young else None}
            for oc, yd in sorted_yd[-15:]
        ],
        "verdict": verdict,
        "caveats": [
            "yield_divergence inherits LA-level rental noise; outcode-level "
            "rental data would sharpen this.",
            "yield_divergence is CHANGE in yield, not yield LEVEL — top "
            "outcodes are expanding, not necessarily highest-yielding today.",
            "Causation undetermined: young clusters may show expansion due to "
            "demand-side (more renters) OR supply-side (planning blocks, "
            "foreign-buyer barriers) reasons.",
        ],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(summary, indent=2, default=float) + "\n")
    print(f"\nWrote {OUT.relative_to(ROOT)}  ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
