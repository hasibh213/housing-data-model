#!/usr/bin/env python3
"""
build_v5_placebo_per_event.py — V5-12 (analysis/v5_placebo_per_event.json).

V2-3 per-event placebo using V5 predictions.
"""
import time
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_v2_placebo_per_event as pe

ROOT = Path(__file__).resolve().parent.parent
V5_PRED = ROOT / "data" / "v5_predictions.parquet"
V5_TXNS = ROOT / "data" / "m25_transactions_epc_v2.parquet"
OUT = ROOT / "analysis" / "v5_placebo_per_event.json"


def main():
    t0 = time.time()
    print("=" * 60)
    print("V5-12 — V2-3 per-event placebo on V5 predictions")
    print("=" * 60)
    pe.PREDICTIONS = V5_PRED
    pe.TXNS_EPC = V5_TXNS
    pe.OUT = OUT
    pe.main()
    print(f"\nRuntime: {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
