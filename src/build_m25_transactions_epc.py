#!/usr/bin/env python3
"""
build_m25_transactions_epc.py — milestone V2-1 finale.

Joins the M25 PPD parquet (~4.7M transactions) to the M25 EPC parquet
(~4.0M certificates) and writes the V2-2-ready working set:

    data/m25.parquet            (PPD,  per-transaction)
                |
                |  join: postcode + ppd.normalise_address  ==  EPC postcode + same normaliser
                |  multi-EPC: aggregate count + median floor area + disagreement %
                |  per PPD: pick the EPC nearest in inspection_date
                |  derive:  price_per_sqm  has_epc  epc_date_diff_days
                v
    data/m25_transactions_epc.parquet   (one row per PPD transaction, with EPC features)

The address normalisation uses ppd.normalise_address (the Python pipeline)
so this build's match set matches check_epc_join.py's M25-wide gate
(68.7 %) byte-for-byte. SQL inline regex would diverge on unicode-word
characters, so we pay ~15s of Python work to keep the contract.

V2-1 success criteria (design doc): "a transactions dataset with £/m²
attached and a per-outcode match-rate report". The per-outcode report is
in check_epc_join.py; this builds the dataset.
"""
import re
import time
from pathlib import Path

import duckdb
import pandas as pd

import ppd

ROOT = Path(__file__).resolve().parent.parent
M25_PARQUET = ROOT / "data" / "m25.parquet"
M25_EPC_PARQUET = ROOT / "data" / "m25_epc.parquet"
OUT = ROOT / "data" / "m25_transactions_epc.parquet"

# Design doc V2-1 §: ">10 % floor-area disagreement across a property's EPCs"
# is a flag (used as a feature in V2-2; not a hard filter here).
DISAGREEMENT_THRESHOLD = 0.10


def normalise_epc_text(s):
    """Mirror ppd.normalise_address's pipeline for the EPC free-text address.

    Identical to check_epc_join.py's normalise_text; lives here so the build
    is self-contained.
    """
    if not s:
        return ""
    s = s.lower()
    s = re.sub(r"\b(apartment|apt|unit)\b", "flat", s)
    s = re.sub(r"[^\w]+", " ", s, flags=re.UNICODE)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def main():
    duckdb.sql("PRAGMA disable_progress_bar")

    # ----- PPD: all years (pre-2008 sales kept with back-applied EPC) -----
    t0 = time.time()
    print("Loading PPD ...")
    ppd_df = duckdb.sql(f"""
        SELECT transaction_id, price, date, year, postcode, outcode, area,
               paon, saon, street, locality, property_type, old_new, duration,
               ppd_category
        FROM '{M25_PARQUET}'
        WHERE postcode IS NOT NULL AND postcode <> ''
    """).df()
    print(f"  PPD rows: {len(ppd_df):,}")

    print("Normalising PPD addresses ...")
    # Per-value coercion to plain string so ppd.normalise_address's `p or ""`
    # short-circuit holds. pd.isna handles None / pd.NA / NaN / NaT uniformly;
    # column-level fillna would force a dtype on inferred-numeric columns
    # (e.g. paon="14" round-trips through parquet as Int32).
    _s = lambda v: "" if pd.isna(v) else str(v)
    ppd_df["addr_key"] = [
        ppd.normalise_address(paon=_s(r.paon), saon=_s(r.saon), street=_s(r.street))
        for r in ppd_df.itertuples()
    ]
    ppd_df["join_key"] = ppd_df["postcode"] + "|" + ppd_df["addr_key"]

    # ----- EPC: all certs in M25 -----
    print("Loading EPC ...")
    epc_df = duckdb.sql(f"""
        SELECT certificate_number, address1, address2, address3,
               postcode, uprn, total_floor_area, current_energy_rating,
               current_energy_efficiency, inspection_date, property_type AS epc_property_type,
               construction_age_band, built_form, tenure, transaction_type
        FROM '{M25_EPC_PARQUET}'
        WHERE total_floor_area IS NOT NULL AND total_floor_area > 0
          AND inspection_date IS NOT NULL
    """).df()
    print(f"  EPC rows (with valid floor area + date): {len(epc_df):,}")

    print("Normalising EPC addresses ...")
    epc_df["addr_key"] = [
        normalise_epc_text(" ".join([_s(r.address1), _s(r.address2), _s(r.address3)]))
        for r in epc_df.itertuples()
    ]
    epc_df["join_key"] = epc_df["postcode"] + "|" + epc_df["addr_key"]

    # ----- aggregate per (postcode, addr_key) BEFORE joining to PPD -----
    # Median floor area; floor-area disagreement; certificate count.
    print("Aggregating EPC per property ...")
    agg = epc_df.groupby("join_key").agg(
        epc_count=("certificate_number", "size"),
        epc_median_floor_area=("total_floor_area", "median"),
        _fa_min=("total_floor_area", "min"),
        _fa_max=("total_floor_area", "max"),
    ).reset_index()
    agg["epc_floor_area_disagreement_pct"] = (
        (agg["_fa_max"] - agg["_fa_min"]) / agg["epc_median_floor_area"]
    ).where(agg["epc_count"] > 1, 0.0)
    agg = agg.drop(columns=["_fa_min", "_fa_max"])

    # ----- DuckDB join: PPD LEFT JOIN EPC, pick nearest-date per txn -----
    # Register the two DataFrames so DuckDB can do the heavy work.
    print("Joining PPD <-> EPC (date-nearest per transaction) ...")
    con = duckdb.connect()
    con.register("ppd_df", ppd_df)
    con.register("epc_df", epc_df[[
        "certificate_number", "inspection_date", "current_energy_rating",
        "current_energy_efficiency", "epc_property_type",
        "construction_age_band", "built_form", "tenure", "transaction_type",
        "uprn", "join_key",
    ]])
    con.register("agg_df", agg)

    con.sql(f"""
        COPY (
            WITH joined AS (
                SELECT
                    p.*,
                    e.certificate_number,
                    e.inspection_date,
                    e.current_energy_rating,
                    e.current_energy_efficiency,
                    e.epc_property_type,
                    e.construction_age_band,
                    e.built_form,
                    e.tenure,
                    e.transaction_type AS epc_transaction_type,
                    e.uprn AS epc_uprn,
                    -- nearest-date rank per PPD transaction. CAST both sides
                    -- to DATE: production parquets already are DATE but the
                    -- test fixture's parquet has VARCHAR / TIMESTAMP, so
                    -- date_diff fails without the cast.
                    row_number() OVER (
                        PARTITION BY p.transaction_id
                        ORDER BY abs(date_diff('day',
                                               CAST(p.date AS DATE),
                                               CAST(e.inspection_date AS DATE))) NULLS LAST
                    ) AS _rn
                FROM ppd_df p
                LEFT JOIN epc_df e ON p.join_key = e.join_key
            ),
            picked AS (
                SELECT * FROM joined WHERE _rn = 1
            )
            SELECT
                pk.transaction_id, pk.price, pk.date, pk.year,
                pk.postcode, pk.outcode, pk.area,
                pk.paon, pk.saon, pk.street, pk.locality,
                pk.property_type, pk.old_new, pk.duration, pk.ppd_category,
                -- EPC features (NULL where unmatched)
                pk.certificate_number          AS epc_certificate_number,
                pk.inspection_date             AS epc_inspection_date,
                pk.current_energy_rating       AS epc_current_energy_rating,
                pk.current_energy_efficiency   AS epc_current_energy_efficiency,
                pk.epc_property_type,
                pk.construction_age_band       AS epc_construction_age_band,
                pk.built_form                  AS epc_built_form,
                pk.tenure                      AS epc_tenure,
                pk.epc_transaction_type,
                pk.epc_uprn,
                COALESCE(a.epc_count, 0)                       AS epc_count,
                a.epc_median_floor_area,
                COALESCE(a.epc_floor_area_disagreement_pct, 0) AS epc_floor_area_disagreement_pct,
                a.epc_floor_area_disagreement_pct > {DISAGREEMENT_THRESHOLD}
                                               AS epc_floor_area_disagrees,
                pk.certificate_number IS NOT NULL              AS has_epc,
                CASE WHEN a.epc_median_floor_area > 0
                     THEN pk.price / a.epc_median_floor_area
                     ELSE NULL END             AS price_per_sqm,
                date_diff('day',
                          CAST(pk.inspection_date AS DATE),
                          CAST(pk.date AS DATE))                 AS epc_date_diff_days
            FROM picked pk
            LEFT JOIN agg_df a ON pk.join_key = a.join_key
        ) TO '{OUT}' (FORMAT parquet)
    """)

    # ----- summary -----
    n_total = duckdb.sql(f"SELECT count(*) FROM '{OUT}'").fetchone()[0]
    n_matched = duckdb.sql(f"SELECT count(*) FROM '{OUT}' WHERE has_epc").fetchone()[0]
    n_disagrees = duckdb.sql(
        f"SELECT count(*) FROM '{OUT}' WHERE epc_floor_area_disagrees"
    ).fetchone()[0]
    n_pricesqm = duckdb.sql(
        f"SELECT count(*) FROM '{OUT}' WHERE price_per_sqm IS NOT NULL"
    ).fetchone()[0]
    pricesqm_q = duckdb.sql(
        f"SELECT quantile_cont(price_per_sqm, [0.1, 0.5, 0.9]) "
        f"FROM '{OUT}' WHERE price_per_sqm IS NOT NULL"
    ).fetchone()[0]  # NULL if there are zero matched rows (e.g. a tiny test)
    size_mb = OUT.stat().st_size / 1e6
    try:
        rel = OUT.relative_to(ROOT)
    except ValueError:
        rel = OUT
    elapsed = time.time() - t0
    print(f"\nWrote {rel} — {n_total:,} rows, {size_mb:.0f} MB  "
          f"({elapsed:.1f}s end-to-end)")
    print(f"  matched (has_epc): {n_matched:,} ({n_matched/n_total:.1%})")
    print(f"  with price_per_sqm: {n_pricesqm:,} ({n_pricesqm/n_total:.1%})")
    print(f"  with floor-area disagreement >{DISAGREEMENT_THRESHOLD:.0%}: "
          f"{n_disagrees:,} ({n_disagrees/max(n_matched,1):.1%} of matched)")
    if pricesqm_q:
        print(f"  price_per_sqm p10/p50/p90: "
              f"£{pricesqm_q[0]:,.0f} / £{pricesqm_q[1]:,.0f} / £{pricesqm_q[2]:,.0f}")


if __name__ == "__main__":
    main()
