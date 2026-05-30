#!/usr/bin/env python3
"""
build_v5b_model.py — V5-15 (data/v5b_predictions.parquet).

V5 refit with:
  - V5-1b 5-tier EPC matcher (point-in-time strict for £/m², back-applied for features)
  - V5-1c outcode-level EPC stock features (~100% coverage)
  - All V5-2..V5-7 enrichment features

Parallel artifact comparing against V5-8 and V4.
"""
import csv
import json
import time
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_v4_model as v4m
import build_v2_model as v2m
import build_v5_model as v5

ROOT = Path(__file__).resolve().parent.parent
V5_TXNS_V3 = ROOT / "data" / "m25_transactions_epc_v3.parquet"  # V5-1b 5-tier
EPC_FEATURES = ROOT / "data" / "epc_features_by_outcode.csv"     # V5-1c stock
OUT_PRED = ROOT / "data" / "v5b_predictions.parquet"
OUT_METRICS = ROOT / "analysis" / "v5b_model_metrics.json"
OUT_DIAG = ROOT / "analysis" / "v5b_feature_diagnostic.json"


# V5b adds outcode-level EPC stock features on top of V5
V5B_ADDED_FEATURES = [
    "v5b_epc_median_floor_area",
    "v5b_epc_mean_energy_eff",
    "v5b_epc_share_detached",
    "v5b_epc_share_flat",
    "v5b_epc_share_post_2012",
    "v5b_epc_share_pre_1900",
]


def load_v5b_features():
    """V5 features + outcode-level EPC stock features."""
    feats = v5.load_v5_features()
    if EPC_FEATURES.exists():
        for r in csv.DictReader(EPC_FEATURES.open()):
            oc = r["outcode"]
            try:
                feats.setdefault(oc, {})["v5b_epc_median_floor_area"] = float(r["median_floor_area_m2"])
                feats[oc]["v5b_epc_mean_energy_eff"] = float(r["mean_energy_efficiency"])
                feats[oc]["v5b_epc_share_detached"] = float(r.get("share_bf_detached", 0))
                feats[oc]["v5b_epc_share_flat"] = float(r.get("share_pt_flat", 0))
                feats[oc]["v5b_epc_share_post_2012"] = float(r.get("share_age_post_2012", 0))
                feats[oc]["v5b_epc_share_pre_1900"] = float(r.get("share_age_pre_1900", 0))
            except (KeyError, ValueError):
                pass
    return feats


def main():
    t0 = time.time()
    print("=" * 70)
    print("V5b — V5 model + V5-1b 5-tier EPC + V5-1c outcode EPC stock")
    print("=" * 70)

    v4m.V4_NUM_FEATURES = v5.ORIG_V4_NUM_FEATURES + v5.V5_ADDED_FEATURES + V5B_ADDED_FEATURES
    v4m.load_v4_outcode_features = load_v5b_features
    v4m.OUT_PREDICTIONS = OUT_PRED
    v4m.OUT_METRICS = OUT_METRICS
    if V5_TXNS_V3.exists():
        v2m.M25_TXNS = V5_TXNS_V3
        print(f"\nUsing V5-1b 5-tier EPC parquet: {V5_TXNS_V3.name}")
    else:
        print(f"\nWARN: {V5_TXNS_V3} missing — using V5-1 baseline")
        v2m.M25_TXNS = v5.V5_TXNS_PATH
    print(f"Features: {len(v4m.V4_NUM_FEATURES)} num features")

    v4m.main()

    # Diagnostic vs V5 and V4
    V5_METRICS = ROOT / "analysis" / "v5_model_metrics.json"
    V4_METRICS = ROOT / "analysis" / "v4_model_metrics.json"
    v5_med = v4_med = None
    if V5_METRICS.exists():
        v5_med = json.loads(V5_METRICS.read_text())["summary"]["median_ape_median"]
    if V4_METRICS.exists():
        v4_med = json.loads(V4_METRICS.read_text())["summary"]["median_ape_median"]
    new = json.loads(OUT_METRICS.read_text())
    new_med = new["summary"]["median_ape_median"]
    print("\n" + "=" * 70)
    print("V5b vs V5 vs V4 production")
    print("=" * 70)
    print(f"  V4:  {v4_med:.4f} median APE" if v4_med else "  V4 metrics missing")
    print(f"  V5:  {v5_med:.4f} median APE" if v5_med else "  V5 metrics missing")
    print(f"  V5b: {new_med:.4f} median APE")
    if v5_med:
        delta_v5 = (new_med - v5_med) * 100
        print(f"  V5b vs V5: {delta_v5:+.2f}pp")
    if v4_med:
        delta_v4 = (new_med - v4_med) * 100
        print(f"  V5b vs V4: {delta_v4:+.2f}pp")

    diag = {
        "schema_version": 1,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "method": "V5b: V5 + V5-1b 5-tier EPC + V5-1c outcode EPC stock features",
        "v4_median_ape": v4_med, "v5_median_ape": v5_med, "v5b_median_ape": new_med,
        "v5b_vs_v5_delta_pp": (new_med - v5_med) * 100 if v5_med else None,
        "v5b_vs_v4_delta_pp": (new_med - v4_med) * 100 if v4_med else None,
        "n_features": len(v4m.V4_NUM_FEATURES),
    }
    OUT_DIAG.write_text(json.dumps(diag, indent=2, default=float) + "\n")
    print(f"\nWrote {OUT_DIAG.relative_to(ROOT)}")
    print(f"\nTotal V5b: {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
