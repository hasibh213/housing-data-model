#!/usr/bin/env python3
"""V5b placebo — uses V5b predictions + V5-1b EPC parquet."""
import time
from pathlib import Path
import sys; sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_v2_placebo as v2p

ROOT = Path(__file__).resolve().parent.parent
V5B_PRED = ROOT / "data" / "v5b_predictions.parquet"
V5_TXNS_V3 = ROOT / "data" / "m25_transactions_epc_v3.parquet"
OUT = ROOT / "analysis" / "v5b_placebo.json"

def main():
    t0 = time.time()
    if not V5B_PRED.exists():
        print(f"ERROR: {V5B_PRED} missing")
        return
    v2p.PREDICTIONS = V5B_PRED
    v2p.TXNS_EPC = V5_TXNS_V3
    v2p.OUT = OUT
    v2p.main()
    print(f"Total: {(time.time()-t0)/60:.1f} min")

if __name__ == "__main__":
    main()
