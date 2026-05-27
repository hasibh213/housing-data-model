#!/usr/bin/env python3
"""
build_v2_repeat_sales.py — milestone V2-5 (repeat-sales index half).

Pairs PPD transactions of the same property over time via the same
ppd.normalise_address join key the EPC pipeline uses (matching difficulty
correlates with that pipeline's outcome — a property hard to match across
time is hard to match to its EPC too). For each property sold ≥2 times,
computes the annualised price growth between consecutive sales, then
aggregates per outcode + per year. This is a Case-Shiller-style mix-free
index — it asks 'how much did the same property's price change?', so it
controls for composition (property-type mix changing over time) which the
median-£/m² index does not.

    data/m25.parquet              (all 4.7M PPD transactions, all years)
            |
            |  normalise addresses -> property_id (postcode + addr_key)
            |  pair consecutive sales of the same property
            |  compute annualised growth between consecutive sales
            |  aggregate per (outcode, year)
            v
    data/repeat_sales_index.parquet
        schema: outcode, year, n_pairs, median_growth, mean_growth,
                p25_growth, p75_growth

The V2-5 consolidated map consumes this alongside V2-2's residual surface;
disagreement between the two should be surfaced as a confidence signal
(the design doc V2-5 § requires this).
"""
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

import ppd

ROOT = Path(__file__).resolve().parent.parent
M25_PARQUET = ROOT / "data" / "m25.parquet"
OUT = ROOT / "data" / "repeat_sales_index.parquet"

# Repeat-pair filters:
MIN_GAP_DAYS = 365        # at least 1 year between sales — sub-year flips
                          # are usually flipping noise, not market signal
MAX_GAP_DAYS = 365 * 25   # >25 years apart is more likely an addressing
                          # match error than a genuine same-property pair
MIN_PRICE = 10_000        # exclude likely peppercorn / non-arm's-length sales
# Annualised-growth sanity filter: most legitimate London growth is in
# [-25%, +50%] / year. Pairs outside this window are almost certainly
# data errors or non-arm's-length transactions (auctions, family transfers).
MIN_ANNUAL_GROWTH = -0.25
MAX_ANNUAL_GROWTH = 0.50
MIN_PAIRS_PER_OUTCODE_YEAR = 5  # below this, the median is too noisy to report


def main():
    duckdb.sql("PRAGMA disable_progress_bar")
    t0 = time.time()

    # ----- load all PPD transactions for the M25 -----
    print(f"Loading {M25_PARQUET.name} ...")
    ppd_df = duckdb.sql(f"""
        SELECT transaction_id, price, date, year, outcode, postcode,
               paon, saon, street
        FROM '{M25_PARQUET}'
        WHERE postcode IS NOT NULL AND postcode <> ''
          AND CAST(price AS DOUBLE) >= {MIN_PRICE}
    """).df()
    print(f"  rows: {len(ppd_df):,}")

    # Coerce NA -> "" so ppd.normalise_address's `p or ''` short-circuit
    # works (same trick as build_m25_transactions_epc.py).
    _s = lambda v: "" if pd.isna(v) else str(v)
    print("Normalising addresses ...")
    ppd_df["addr_key"] = [
        ppd.normalise_address(paon=_s(r.paon), saon=_s(r.saon),
                              street=_s(r.street))
        for r in ppd_df.itertuples()
    ]
    # property_id: postcode + addr_key, lowercased + collapsed.
    ppd_df["property_id"] = ppd_df["postcode"] + "|" + ppd_df["addr_key"]
    # Empty addresses produce property_ids that collide across genuinely-
    # different properties (e.g. 'SW1A 1AA|' for any blank PPD row). Drop.
    ppd_df = ppd_df[ppd_df["addr_key"] != ""].copy()
    print(f"  rows with usable property_id: {len(ppd_df):,}")

    # ----- find properties sold >= 2 times -----
    print("Pairing repeat sales per property ...")
    ppd_df["date"] = pd.to_datetime(ppd_df["date"], errors="coerce")
    ppd_df = ppd_df.dropna(subset=["date"])
    counts = ppd_df.groupby("property_id").size()
    repeat_ids = counts[counts >= 2].index
    repeat = ppd_df[ppd_df["property_id"].isin(repeat_ids)].copy()
    print(f"  properties sold >=2 times: {len(repeat_ids):,}")
    print(f"  rows in repeat-sales pool: {len(repeat):,}")

    # ----- build consecutive-sale pairs -----
    # Sort per property by date, then within each property pair (sale_i,
    # sale_{i+1}). Vectorised via groupby + shift.
    repeat = repeat.sort_values(["property_id", "date"]).reset_index(drop=True)
    repeat["prev_date"] = repeat.groupby("property_id")["date"].shift(1)
    repeat["prev_price"] = repeat.groupby("property_id")["price"].shift(1)
    pairs = repeat.dropna(subset=["prev_date", "prev_price"]).copy()
    pairs["gap_days"] = (pairs["date"] - pairs["prev_date"]).dt.days
    pairs["price"] = pairs["price"].astype(float)
    pairs["prev_price"] = pairs["prev_price"].astype(float)
    pairs["growth_ratio"] = pairs["price"] / pairs["prev_price"]
    # Annualised growth = ratio^(1/years_gap) - 1.
    pairs["years_gap"] = pairs["gap_days"] / 365.25
    pairs["annual_growth"] = pairs["growth_ratio"].pow(1.0 / pairs["years_gap"]) - 1.0
    print(f"  raw consecutive-sale pairs: {len(pairs):,}")

    # ----- apply sanity filters -----
    before = len(pairs)
    pairs = pairs[
        (pairs["gap_days"] >= MIN_GAP_DAYS)
        & (pairs["gap_days"] <= MAX_GAP_DAYS)
        & (pairs["annual_growth"] >= MIN_ANNUAL_GROWTH)
        & (pairs["annual_growth"] <= MAX_ANNUAL_GROWTH)
        & np.isfinite(pairs["annual_growth"])
    ].copy()
    print(f"  after sanity filters ({MIN_GAP_DAYS}d..{MAX_GAP_DAYS}d, "
          f"{MIN_ANNUAL_GROWTH:+.0%}..{MAX_ANNUAL_GROWTH:+.0%}/yr): "
          f"{len(pairs):,}  (dropped {before - len(pairs):,})")

    # ----- aggregate per (outcode, year_of_second_sale) -----
    # Index the growth to the year of the LATER sale — that's when the price
    # change was observed.
    pairs["year_observed"] = pairs["date"].dt.year
    print("Aggregating per (outcode, year) ...")
    agg = pairs.groupby(["outcode", "year_observed"]).agg(
        n_pairs=("annual_growth", "size"),
        median_growth=("annual_growth", "median"),
        mean_growth=("annual_growth", "mean"),
        p25_growth=("annual_growth", lambda s: float(np.percentile(s, 25))),
        p75_growth=("annual_growth", lambda s: float(np.percentile(s, 75))),
    ).reset_index()
    # Drop sparse (outcode, year) cells with too few pairs.
    before = len(agg)
    agg = agg[agg["n_pairs"] >= MIN_PAIRS_PER_OUTCODE_YEAR].copy()
    print(f"  rows: {len(agg):,}  (dropped {before - len(agg)} sparse cells "
          f"with <{MIN_PAIRS_PER_OUTCODE_YEAR} pairs)")

    # ----- M25-wide index per year (for time-series chart in the V2-5 map) -----
    m25_index = pairs.groupby("year_observed").agg(
        m25_n_pairs=("annual_growth", "size"),
        m25_median_growth=("annual_growth", "median"),
    ).reset_index()
    print(f"\nM25-wide repeat-sales index (median annualised growth per year):")
    for _, row in m25_index.tail(8).iterrows():
        print(f"  {int(row['year_observed'])}  n={int(row['m25_n_pairs']):>7,}  "
              f"median_growth={row['m25_median_growth']:+.2%}")

    # ----- write parquet -----
    duckdb.from_df(agg).write_parquet(str(OUT))
    size_kb = OUT.stat().st_size / 1024
    elapsed = time.time() - t0
    try:
        rel = OUT.relative_to(ROOT)
    except ValueError:
        rel = OUT
    print(f"\nWrote {rel} — {len(agg):,} (outcode, year) cells, "
          f"{size_kb:.0f} KB  ({elapsed:.1f}s)")


if __name__ == "__main__":
    main()
