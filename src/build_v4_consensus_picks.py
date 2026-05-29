#!/usr/bin/env python3
"""
build_v4_consensus_picks.py — V4-30 (analysis/v4_consensus_picks.json).

Synthesizes the four ranking lenses produced so far:
  L1  V4-15 v2 refined_leverage_score (mean-reversion bet)
  L2  V4-24 v3 v3_regime_adjusted_score (regime-hedged mean-reversion)
  L3  V4-28 BTL btl_score (LA-rental-augmented BTL ranking)
  L4  V4-29 Ablation C score (outcode-pure BTL: young + investor + access)

For each outcode, compute its percentile rank in each lens (where data
exists). 'Consensus picks' = outcodes that rank in the top quartile
(percentile ≥ 0.75) of at least 2 of the 4 lenses.

This is the most robust filter: it requires multiple distinct theses to
agree. By construction, it cannot favour a single style — a v2 outcode
that's a v2-only pick will NOT make the consensus list unless another
lens also flags it.

Also report the v3 GREEN regime-aligned bull list (Q4 picks) cross-tabbed
against the BTL universe — these are outcomes that LIVE in different
universes; we expect ~zero overlap (already observed in V4-28).

Output: analysis/v4_consensus_picks.json
"""
import csv
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
V2 = ROOT / "analysis" / "v4_investment_shortlist_v2.json"
V3 = ROOT / "analysis" / "v4_investment_shortlist_v3.json"
BTL = ROOT / "analysis" / "v4_btl_scorecard.json"
SENS = ROOT / "analysis" / "v4_btl_sensitivity.json"
OUTCODE_TO_LA = ROOT / "data" / "outcode_to_la.csv"
OUT = ROOT / "analysis" / "v4_consensus_picks.json"


def percentile_rank(scores_dict):
    """Return {outcode: percentile in [0, 1]}. NaN-safe."""
    items = [(oc, s) for oc, s in scores_dict.items() if s is not None and not np.isnan(s)]
    items.sort(key=lambda x: x[1])
    n = len(items)
    return {oc: i / max(n - 1, 1) for i, (oc, _) in enumerate(items)}


def main():
    t0 = time.time()

    print("Step 1: load 4 lenses + extract scores per outcode")

    # L1 v2
    v2_doc = json.loads(V2.read_text())
    L1 = {p["outcode"]: float(p["refined_leverage_score"])
          for p in v2_doc.get("ranked", [])}

    # L2 v3 (uses v3_regime_adjusted_score; subset of v2 only)
    v3_doc = json.loads(V3.read_text())
    L2 = {p["outcode"]: float(p["v3_regime_adjusted_score"])
          for p in v3_doc.get("v2_shortlist_with_regime_context", [])}

    # L3 BTL production (V4-28 top all available; we ranked top20 + next10
    # but the full universe is ~264 outcodes — we need to re-derive from
    # the production scorecard. Use top20 + next10 only since deeper isn't
    # surfaced. To make percentile fair, treat 30 outcodes as the BTL
    # ranking universe.)
    btl_doc = json.loads(BTL.read_text())
    L3_list = btl_doc.get("top20", []) + btl_doc.get("next10", [])
    L3 = {r["outcode"]: float(r["btl_score"]) for r in L3_list}

    # L4 Ablation C (outcode-pure)
    sens_doc = json.loads(SENS.read_text())
    L4_list = sens_doc.get("ablations", {}).get("C_neither", {}).get("top20", [])
    L4 = {r["outcode"]: float(r["score"]) for r in L4_list}

    print(f"  L1 v2:        {len(L1)} outcodes")
    print(f"  L2 v3:        {len(L2)} outcodes")
    print(f"  L3 BTL:       {len(L3)} outcodes (top30)")
    print(f"  L4 Ablat. C:  {len(L4)} outcodes (top20)")

    print("\nStep 2: compute percentile rank per lens")
    p1 = percentile_rank(L1)
    p2 = percentile_rank(L2)
    p3 = percentile_rank(L3)
    p4 = percentile_rank(L4)

    print("\nStep 3: assemble per-outcode multi-lens scorecard")
    all_ocs = sorted(set(L1) | set(L2) | set(L3) | set(L4))
    rows = []
    for oc in all_ocs:
        pcts = {
            "L1_v2_pct":      p1.get(oc),
            "L2_v3_pct":      p2.get(oc),
            "L3_btl_pct":     p3.get(oc),
            "L4_ablC_pct":    p4.get(oc),
        }
        # Count top-quartile appearances (≥0.75 percentile)
        lenses_in_top_quartile = sorted(
            label for label, p in pcts.items() if p is not None and p >= 0.75)
        lenses_present = sorted(label for label, p in pcts.items() if p is not None)
        rows.append({
            "outcode": oc,
            **{k: round(v, 3) if v is not None else None for k, v in pcts.items()},
            "lenses_present": len(lenses_present),
            "top_quartile_lens_count": len(lenses_in_top_quartile),
            "top_quartile_lenses": lenses_in_top_quartile,
        })

    print("\nStep 4: filter to consensus (≥2 lenses in top quartile)")
    consensus = [r for r in rows if r["top_quartile_lens_count"] >= 2]
    # Order by total top-quartile count then average percentile
    def consensus_score(r):
        ps = [r[k] for k in ("L1_v2_pct", "L2_v3_pct", "L3_btl_pct", "L4_ablC_pct")
              if r[k] is not None]
        return (r["top_quartile_lens_count"], np.mean(ps) if ps else 0)
    consensus.sort(key=consensus_score, reverse=True)

    print(f"\n  {len(consensus)} outcodes in top quartile of ≥2 lenses:")
    print(f"  {'outcode':<7}  {'≥75%':>4}  {'L1_v2':>6}  {'L2_v3':>6}  {'L3_btl':>7}  {'L4_C':>6}  lenses")
    for r in consensus[:25]:
        fmt = lambda v: f"{v:>5.2f}" if v is not None else "  ---"
        print(f"  {r['outcode']:<7}  {r['top_quartile_lens_count']:>4}  "
              f"{fmt(r['L1_v2_pct'])}  {fmt(r['L2_v3_pct'])}  "
              f"{fmt(r['L3_btl_pct'])}  {fmt(r['L4_ablC_pct'])}  "
              f"{', '.join(L.replace('_pct', '') for L in r['top_quartile_lenses'])}")

    # Special: the v3 GREEN bull list (Q4 picks) ≠ BTL universe overlap
    print("\nStep 5: cross-tab v3 Q4 bull list × BTL universe")
    q4_bulls = {p["outcode"] for p in v3_doc.get("regime_aligned_bull_list_top15", [])}
    btl_universe = set(L3)
    overlap = q4_bulls & btl_universe
    print(f"  Q4 bull list ({len(q4_bulls)}) ∩ BTL top-30 ({len(btl_universe)}) = {len(overlap)}")
    if overlap:
        print(f"    overlap: {sorted(overlap)}")
    else:
        print(f"    no overlap — Q4 bull (outer family) and BTL (inner-urban) are disjoint")

    print("\nStep 6: write JSON")
    summary = {
        "schema_version": 1,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "method": (
            "V4-30: cross-lens consensus picks. For each outcode, percentile-"
            "rank within each of 4 lenses (v2 mean-rev, v3 regime-hedge, BTL "
            "production, Ablation C outcode-pure BTL). Consensus = top "
            "quartile (≥75th pct) in at least 2 lenses."
        ),
        "lenses": {
            "L1_v2": "V4-15 refined_leverage_score (15 outcodes)",
            "L2_v3": "V4-24 v3_regime_adjusted_score (15 outcodes)",
            "L3_btl": "V4-28 btl_score (top 30 of 264-outcode universe)",
            "L4_ablC": "V4-29 Ablation C outcode-pure score (top 20)",
        },
        "n_consensus_picks": len(consensus),
        "consensus_picks_top25": consensus[:25],
        "v3_q4_bulls_x_btl_overlap": sorted(overlap),
        "interpretation_note": (
            "Consensus picks are the most thesis-robust outcomes — they "
            "score well under BOTH a mean-reversion narrative AND a "
            "regime/yield narrative. A pick in 3+ lenses is uncommon and "
            "significant; 2 lenses is solid. Single-lens picks may be "
            "real but require betting on THAT specific thesis."
        ),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(summary, indent=2, default=float) + "\n")
    print(f"\nWrote {OUT.relative_to(ROOT)}  ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
