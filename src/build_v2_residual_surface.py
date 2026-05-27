#!/usr/bin/env python3
"""
build_v2_residual_surface.py — milestone V2-2 Stage 3.

Aggregates V2-2's per-transaction residuals to H3 hexes for the map. Per the
design doc: "residuals (actual − predicted £/m²) are aggregated to H3 hexes
for the residual surface and the map. Granularities are deliberate:
transaction level for fitting, postcode-centroid resolution for the
spatial-weights matrix and CV blocks, H3 hexes for display."

    data/v2_predictions.parquet  (per-txn residuals)
    data/outcode_centroids.json  (outcode -> lat/lng)
            |
            |  map each transaction to its outcode's H3 res-8 cell
            |  aggregate: n, mean / median / std residual (£/m² + % terms)
            v
    data/v2_residual_surface.parquet  (one row per hex; V2-5 will inline to web)

V2-2 detail-loss note: every transaction in an outcode shares the outcode
centroid, so multiple H3 hexes within a single outcode are not resolved.
With ~334 M25 outcodes mapping to ~300 unique H3 res-8 cells, the surface
is at outcode-grain resolution dressed as a hex grid. Acceptable for the
V2-2 residual map; V2-3's placebo design can refine if needed.
"""
import json
import time
from pathlib import Path

import duckdb
import h3
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PREDICTIONS = ROOT / "data" / "v2_predictions.parquet"
CENTROIDS = ROOT / "data" / "outcode_centroids.json"
OUT = ROOT / "data" / "v2_residual_surface.parquet"

H3_RES = 8  # matches v1's M3 hex grid (~0.74 km² per cell)


def main():
    duckdb.sql("PRAGMA disable_progress_bar")
    t0 = time.time()

    print(f"Loading {PREDICTIONS.name} ...")
    preds = duckdb.sql(f"""
        SELECT transaction_id, outcode, year, residual, residual_pct
        FROM '{PREDICTIONS}'
        WHERE residual IS NOT NULL
    """).df()
    print(f"  predictions: {len(preds):,}")

    centroids = json.loads(CENTROIDS.read_text())["outcodes"]

    # Map each transaction's outcode to its H3 res-8 cell.
    print(f"Mapping outcodes -> H3 res-{H3_RES} ...")
    # Build outcode -> h3 lookup once (cheap — 334 entries).
    outcode_to_h3 = {
        oc: h3.latlng_to_cell(c["lat"], c["lng"], H3_RES)
        for oc, c in centroids.items()
    }
    preds["h3"] = preds["outcode"].map(outcode_to_h3)
    # Drop any txn whose outcode somehow doesn't have a centroid (shouldn't
    # happen — build_v2_model already filters retired outcodes).
    preds = preds.dropna(subset=["h3"])
    print(f"  txns mapped to hexes: {len(preds):,}")
    print(f"  unique hexes: {preds['h3'].nunique()}")

    # ----- aggregate per hex -----
    print(f"Aggregating residuals per hex ...")
    agg = preds.groupby("h3").agg(
        n=("residual", "size"),
        mean_residual=("residual", "mean"),
        median_residual=("residual", "median"),
        std_residual=("residual", "std"),
        mean_residual_pct=("residual_pct", "mean"),
        median_residual_pct=("residual_pct", "median"),
    ).reset_index()

    # Hex centroid coords + boundary (for the map's polygon rendering).
    agg["lat"] = agg["h3"].map(lambda h: h3.cell_to_latlng(h)[0])
    agg["lng"] = agg["h3"].map(lambda h: h3.cell_to_latlng(h)[1])
    # Boundary as a flat list of [lat, lng] pairs — keeps the parquet schema
    # simple. The web layer reshapes to a closed polygon when it inlines.
    agg["boundary_lat"] = agg["h3"].map(
        lambda h: [pt[0] for pt in h3.cell_to_boundary(h)])
    agg["boundary_lng"] = agg["h3"].map(
        lambda h: [pt[1] for pt in h3.cell_to_boundary(h)])

    # Sanity: every numeric column finite
    bad = sum(1 for c in ["mean_residual", "median_residual", "std_residual",
                          "mean_residual_pct", "median_residual_pct"]
              if not np.isfinite(agg[c]).all())
    if bad:
        print(f"  WARN: {bad} columns contain non-finite values")

    # ----- write parquet -----
    OUT.parent.mkdir(parents=True, exist_ok=True)
    duckdb.from_df(agg).write_parquet(str(OUT))
    size_kb = OUT.stat().st_size / 1024

    # ----- summary -----
    print(f"\nResidual distribution across {len(agg)} hexes:")
    q = agg["mean_residual_pct"].quantile([0.1, 0.5, 0.9])
    print(f"  mean_residual_pct  p10={q[0.1]:+.1%}  "
          f"p50={q[0.5]:+.1%}  p90={q[0.9]:+.1%}")
    n_pos = (agg["mean_residual"] > 0).sum()
    n_neg = (agg["mean_residual"] < 0).sum()
    print(f"  hexes with mean residual > 0 (over-priced):  {n_pos} "
          f"({n_pos/len(agg):.1%})")
    print(f"  hexes with mean residual < 0 (under-priced): {n_neg} "
          f"({n_neg/len(agg):.1%})")
    print(f"\nWrote {OUT.relative_to(ROOT)} — {len(agg)} hexes, "
          f"{size_kb:.0f} KB  ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
