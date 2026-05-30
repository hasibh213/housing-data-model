#!/usr/bin/env python3
"""V5b per-event placebo."""
import time
from pathlib import Path
import sys; sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_v2_placebo_per_event as pe

ROOT = Path(__file__).resolve().parent.parent
V5B_PRED = ROOT / "data" / "v5b_predictions.parquet"
V5_TXNS_V3 = ROOT / "data" / "m25_transactions_epc_v3.parquet"
OUT = ROOT / "analysis" / "v5b_placebo_per_event.json"

def main():
    t0 = time.time()
    if not V5B_PRED.exists():
        print(f"ERROR: {V5B_PRED} missing")
        return
    pe.PREDICTIONS = V5B_PRED
    pe.TXNS_EPC = V5_TXNS_V3
    pe.OUT = OUT
    pe.main()
    print(f"Total: {(time.time()-t0)/60:.1f} min")

if __name__ == "__main__":
    main()
