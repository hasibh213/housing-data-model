#!/usr/bin/env python3
"""
build_v5_temporal_backtest.py — V5-11 (analysis/v5_temporal_backtest.json).

V2-3 temporal backtest using V5 predictions.
"""
import time
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_v2_temporal_backtest as tb

ROOT = Path(__file__).resolve().parent.parent
V5_PRED = ROOT / "data" / "v5_predictions.parquet"
OUT = ROOT / "analysis" / "v5_temporal_backtest.json"


def main():
    t0 = time.time()
    print("=" * 60)
    print("V5-11 — V2-3 temporal backtest on V5 predictions")
    print("=" * 60)
    tb.PREDICTIONS = V5_PRED
    tb.OUT = OUT
    tb.main()
    print(f"\nRuntime: {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
