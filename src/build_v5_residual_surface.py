#!/usr/bin/env python3
"""
build_v5_residual_surface.py — V5-10 (data/v5_residual_surface.parquet).

Builds hex-aggregated residual surface from V5 per-transaction predictions
(V4 model + V5 enrichment features + V5-1 EPC re-matching).
Mirrors V2/V4 residual surface schema for drop-in m5.html compatibility.
"""
import time
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_v2_residual_surface as v2r

ROOT = Path(__file__).resolve().parent.parent
V5_PRED = ROOT / "data" / "v5_predictions.parquet"
OUT = ROOT / "data" / "v5_residual_surface.parquet"


def main():
    t0 = time.time()
    print("=" * 60)
    print("V5-10 — V5 residual surface (hex)")
    print("=" * 60)
    if not V5_PRED.exists():
        print(f"ERROR: {V5_PRED} missing — run V5-8 first")
        return
    v2r.PREDICTIONS = V5_PRED
    v2r.OUT = OUT
    v2r.main()
    print(f"\nTotal: {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
