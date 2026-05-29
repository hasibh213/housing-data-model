#!/usr/bin/env python3
"""
build_v4_btl_sensitivity.py — V4-29 (analysis/v4_btl_sensitivity.json).

V4-28 top 20 has 10 Brent outcodes (NW8/HA1/NW6/HA9/W9/W10/HA0/NW10/HA3/N8).
That's striking but possibly an LA-aggregation artifact: rental_growth comes
from ONS LA-level data, so every Brent outcode receives the same +9.0%
signal, and 0.20 of the BTL score is rental_growth. The yield_divergence
metric (V4-17) also inherits the LA rental component on its 'rental side'.

This script re-runs the BTL ranking with two ablations and reports whether
Brent dominance persists:

  Ablation A — drop rental_growth entirely (re-weight others)
  Ablation B — drop yield_divergence entirely (the most LA-contaminated)
  Ablation C — A + B combined (only outcode-pure signals: young + investor + access)

If Brent cluster persists in C, the signal is robust per-outcode.
If Brent cluster collapses, the V4-28 ranking is LA-rental-driven and
should be presented with that caveat.

Output: analysis/v4_btl_sensitivity.json
"""
import csv
import json
import re
import time
from collections import Counter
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
M25 = ROOT / "data" / "m25.parquet"
OUT = ROOT / "analysis" / "v4_btl_sensitivity.json"

BUSINESS_OUTCODES = re.compile(
    r"^(EC[1-4][A-Z]?[A-Z]?|SW1[A-Z]|W1[A-T]|WC[12][A-R]|E20)$"
)


def zscore(d):
    vs = np.array([v for v in d.values() if v is not None and not np.isnan(v)])
    if len(vs) < 2 or vs.std() == 0:
        return {k: 0.0 for k in d}
    mu, sd = vs.mean(), vs.std()
    return {k: (v - mu) / sd if v is not None and not np.isnan(v) else 0.0
            for k, v in d.items()}


def main():
    t0 = time.time()
    duckdb.sql("PRAGMA disable_progress_bar")

    # Load everything (same as V4-28)
    young = {r["outcode"]: float(r["share_20_34"])
             for r in csv.DictReader(YOUNG.open())
             if r.get("share_20_34")}
    yd = {}
    for r in csv.DictReader(YIELD.open()):
        try:
            if 2020 <= int(r["year"]) <= 2024:
                yd.setdefault(r["outcode"], []).append(float(r["yield_divergence"]))
        except (KeyError, ValueError):
            continue
    yd_post = {oc: sum(vs) / len(vs) for oc, vs in yd.items() if vs}

    inv = {}
    for r in csv.DictReader(INVESTOR.open()):
        try:
            inv.setdefault(r["outcode"], {})[int(r["year"])] = float(r["investor_share_pct"])
        except (KeyError, ValueError):
            continue
    investor_recent = {oc: sum(by_y[y] for y in sorted(by_y.keys())[-3:]) / min(3, len(by_y))
                       for oc, by_y in inv.items() if by_y}
    investor_capped = {oc: min(v, 40.0) for oc, v in investor_recent.items()}

    rental_by_la = {}
    for r in csv.DictReader(RENTAL_GROWTH.open()):
        try:
            if r.get("rental_yoy_pct") and 2021 <= int(r["year"]) <= 2024:
                rental_by_la.setdefault(r["la_name"], []).append(float(r["rental_yoy_pct"]))
        except (KeyError, ValueError):
            continue
    rental_la = {la: sum(vs) / len(vs) for la, vs in rental_by_la.items() if vs}
    oc_to_la = {r["outcode"]: r["primary_la"]
                for r in csv.DictReader(OUTCODE_TO_LA.open()) if r.get("primary_la")}
    rental_by_oc = {oc: rental_la[la] for oc, la in oc_to_la.items() if la in rental_la}

    accessibility = {r["outcode"]: float(r["accessibility_score"])
                     for r in csv.DictReader(JOBS_ACCESS.open())}

    counts = duckdb.sql(f"""
        SELECT outcode, count(*) AS n FROM '{M25}'
        WHERE outcode IS NOT NULL AND year BETWEEN 2020 AND 2024
        GROUP BY outcode
    """).df()
    txn = dict(zip(counts["outcode"], counts["n"]))
    eligible = {oc for oc, n in txn.items()
                if n >= 30 and not BUSINESS_OUTCODES.match(oc)}

    # Universe — relaxed to whatever's available for each ablation
    universe_base = eligible & set(young) & set(investor_recent) & set(accessibility)
    print(f"  base universe (young+investor+access, all-eligible): {len(universe_base)}")

    def score_with(weights, signals, universe):
        """signals: dict label -> z-scored dict."""
        scored = {}
        for oc in universe:
            s = sum(weights[label] * signals[label].get(oc, 0) for label in weights)
            scored[oc] = s
        return scored

    print("\n=== ABLATION A: drop rental_growth (yield_div kept) ===")
    weights_A = {"yield_div_post": 0.40, "young_share": 0.30,
                 "investor_share": 0.20, "accessibility": 0.10}
    uni_A = universe_base & set(yd_post)
    sig_A = {
        "yield_div_post": zscore({oc: yd_post[oc] for oc in uni_A}),
        "young_share":    zscore({oc: young[oc] for oc in uni_A}),
        "investor_share": zscore({oc: investor_capped[oc] for oc in uni_A}),
        "accessibility":  zscore({oc: accessibility.get(oc, np.nan) for oc in uni_A}),
    }
    scored_A = score_with(weights_A, sig_A, uni_A)
    top_A = sorted(scored_A.items(), key=lambda x: x[1], reverse=True)[:20]
    la_A = Counter(oc_to_la.get(oc, "?") for oc, _ in top_A)
    print(f"  n={len(uni_A)}, top-20 LA distribution:")
    for la, c in la_A.most_common(5):
        print(f"    {la:<30}  {c}")
    print(f"  TOP 5 outcodes: " + ", ".join(f"{oc}({s:+.2f})" for oc, s in top_A[:5]))

    print("\n=== ABLATION B: drop yield_div (rental_growth kept) ===")
    weights_B = {"young_share": 0.30, "rental_growth": 0.30,
                 "investor_share": 0.25, "accessibility": 0.15}
    uni_B = universe_base & set(rental_by_oc)
    sig_B = {
        "young_share":    zscore({oc: young[oc] for oc in uni_B}),
        "rental_growth":  zscore({oc: rental_by_oc[oc] for oc in uni_B}),
        "investor_share": zscore({oc: investor_capped[oc] for oc in uni_B}),
        "accessibility":  zscore({oc: accessibility.get(oc, np.nan) for oc in uni_B}),
    }
    scored_B = score_with(weights_B, sig_B, uni_B)
    top_B = sorted(scored_B.items(), key=lambda x: x[1], reverse=True)[:20]
    la_B = Counter(oc_to_la.get(oc, "?") for oc, _ in top_B)
    print(f"  n={len(uni_B)}, top-20 LA distribution:")
    for la, c in la_B.most_common(5):
        print(f"    {la:<30}  {c}")
    print(f"  TOP 5 outcodes: " + ", ".join(f"{oc}({s:+.2f})" for oc, s in top_B[:5]))

    print("\n=== ABLATION C: drop BOTH rental_growth AND yield_div ===")
    print("  (only outcode-pure signals — most rigorous)")
    weights_C = {"young_share": 0.50, "investor_share": 0.30, "accessibility": 0.20}
    uni_C = universe_base
    sig_C = {
        "young_share":    zscore({oc: young[oc] for oc in uni_C}),
        "investor_share": zscore({oc: investor_capped[oc] for oc in uni_C}),
        "accessibility":  zscore({oc: accessibility.get(oc, np.nan) for oc in uni_C}),
    }
    scored_C = score_with(weights_C, sig_C, uni_C)
    top_C = sorted(scored_C.items(), key=lambda x: x[1], reverse=True)[:20]
    la_C = Counter(oc_to_la.get(oc, "?") for oc, _ in top_C)
    print(f"  n={len(uni_C)}, top-20 LA distribution:")
    for la, c in la_C.most_common(5):
        print(f"    {la:<30}  {c}")
    print(f"  TOP 5 outcodes: " + ", ".join(f"{oc}({s:+.2f})" for oc, s in top_C[:5]))

    # Brent persistence
    print("\n=== BRENT-CLUSTER PERSISTENCE ===")
    brent_v4_28 = {"NW8", "HA1", "NW6", "HA9", "W9", "W10", "HA0", "NW10", "HA3", "N8"}
    for label, top_list in [("V4-28 production", brent_v4_28),
                            ("Ablation A (no rental_growth)", {oc for oc, _ in top_A}),
                            ("Ablation B (no yield_div)",     {oc for oc, _ in top_B}),
                            ("Ablation C (neither)",          {oc for oc, _ in top_C})]:
        n_brent = sum(1 for oc in top_list
                      if oc_to_la.get(oc) == "Brent" or oc in brent_v4_28)
        print(f"  {label:<35}  brent_count={n_brent}/20")

    print("\nStep N: write JSON")
    summary = {
        "schema_version": 1,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "method": (
            "V4-29: sensitivity check on V4-28 BTL scorecard. Re-runs ranking "
            "with rental_growth and/or yield_divergence ablated to test "
            "whether Brent-cluster dominance is robust or an LA-aggregation "
            "artifact."
        ),
        "production_v4_28_top20_brent_count": 10,
        "ablations": {
            "A_no_rental_growth": {
                "weights": weights_A, "n_universe": len(uni_A),
                "top20": [{"outcode": oc, "score": float(s),
                           "la": oc_to_la.get(oc)} for oc, s in top_A],
                "la_distribution": dict(la_A.most_common()),
                "brent_count": sum(1 for oc, _ in top_A if oc_to_la.get(oc) == "Brent"),
            },
            "B_no_yield_div": {
                "weights": weights_B, "n_universe": len(uni_B),
                "top20": [{"outcode": oc, "score": float(s),
                           "la": oc_to_la.get(oc)} for oc, s in top_B],
                "la_distribution": dict(la_B.most_common()),
                "brent_count": sum(1 for oc, _ in top_B if oc_to_la.get(oc) == "Brent"),
            },
            "C_neither": {
                "weights": weights_C, "n_universe": len(uni_C),
                "top20": [{"outcode": oc, "score": float(s),
                           "la": oc_to_la.get(oc)} for oc, s in top_C],
                "la_distribution": dict(la_C.most_common()),
                "brent_count": sum(1 for oc, _ in top_C if oc_to_la.get(oc) == "Brent"),
            },
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(summary, indent=2, default=float) + "\n")
    print(f"Wrote {OUT.relative_to(ROOT)}  ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
