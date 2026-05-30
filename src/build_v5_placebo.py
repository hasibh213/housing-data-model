#!/usr/bin/env python3
"""
build_v5_placebo.py — V5-9 (analysis/v5_placebo.json).

Re-runs V2-3 pooled placebo using V5 predictions (V4 model + V5 features
+ V5-1 EPC re-matched). Tests whether better property-mix controls
narrow the corridor-vs-placebo gap or strengthen it.

The V2-3 test was failing on V4 (treated +£730 vs placebo +£662 — within
noise). If V5's added Income, IMD, tenure mix features capture the
gentrification confounder, the matched placebo corridor should track
the treated corridor MORE CLOSELY, making the test even harder to pass
— but also making any surviving differential more credible.

Output: analysis/v5_placebo.json
"""
import json
import time
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_v2_placebo as v2p

ROOT = Path(__file__).resolve().parent.parent
V5_PRED = ROOT / "data" / "v5_predictions.parquet"
V5_TXNS = ROOT / "data" / "m25_transactions_epc_v2.parquet"
OUT = ROOT / "analysis" / "v5_placebo.json"


def main():
    t0 = time.time()
    print("=" * 70)
    print("V5-9 — V2-3 pooled placebo on V5 predictions")
    print("=" * 70)
    if not V5_PRED.exists():
        print(f"ERROR: {V5_PRED} missing — run V5-8 first")
        return

    # Monkey-patch v2p
    v2p.PREDICTIONS = V5_PRED
    v2p.TXNS_EPC = V5_TXNS
    v2p.OUT = OUT
    v2p.main()
    print(f"\nTotal V5-9 runtime: {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
