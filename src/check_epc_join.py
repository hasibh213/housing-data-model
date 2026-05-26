#!/usr/bin/env python3
"""
check_epc_join.py — V2-1 EPC join: M25-wide match-rate gate.

The pre-V2-1 design-doc gate (Open Questions): if the EPC ↔ PPD address join
matches <60 % of post-EPC-era PPD transactions across the M25, the £/m²
foundation is not reliable on its own and the model downgrades to a £-space
+ sparse-£/m² hybrid. This script answers that question.

    data/m25.parquet      (PPD,  ~4.7M rows)
                                |
                                |  join on  postcode  +  ppd.normalise_address
                                v
    data/m25_epc.parquet  (EPC,  ~4.0M rows)

Earlier (commit b191187) we tested KT3 alone at 77.9 % using the raw EPC CSVs.
This script uses the m25_epc.parquet built by build_epc_parquet.py and walks
every M25 outcode, producing:

- a per-outcode breakdown (sorted by transaction count)
- a transaction-weighted M25-wide overall match rate
- pass/fail counts against the 60 % floor and the 70 % target

Run after build_parquet.py and build_epc_parquet.py.
"""
import re
from pathlib import Path

import duckdb

import ppd

ROOT = Path(__file__).resolve().parent.parent
M25_PARQUET = ROOT / "data" / "m25.parquet"
M25_EPC_PARQUET = ROOT / "data" / "m25_epc.parquet"

YEAR_MIN = 2008             # EPCs mandatory from Oct 2008.
HIT_RATE_FLOOR = 0.60       # Design doc downgrade trigger.
HIT_RATE_TARGET = 0.70      # Design doc happy-path threshold.


def normalise_text(s):
    """Mirror ppd.normalise_address's pipeline for free-text EPC addresses."""
    if not s:
        return ""
    s = s.lower()
    s = re.sub(r"\b(apartment|apt|unit)\b", "flat", s)
    s = re.sub(r"[^\w]+", " ", s, flags=re.UNICODE)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def main():
    duckdb.sql("PRAGMA disable_progress_bar")

    # ----- PPD side: every M25 transaction post-2008 -----
    print("Loading PPD (M25 parquet, post-2008) ...")
    ppd_rows = duckdb.sql(f"""
        SELECT transaction_id, paon, saon, street, postcode, outcode, year
        FROM '{M25_PARQUET}'
        WHERE year >= {YEAR_MIN}
          AND postcode IS NOT NULL AND postcode <> ''
    """).df()
    ppd_rows["addr_key"] = [
        ppd.normalise_address(paon=r.paon, saon=r.saon, street=r.street)
        for r in ppd_rows.itertuples()
    ]
    ppd_rows["join_key"] = ppd_rows["postcode"] + "|" + ppd_rows["addr_key"]
    print(f"  PPD post-{YEAR_MIN} transactions: {len(ppd_rows):,}")

    # ----- EPC side: every M25 certificate -----
    print("Loading EPC (M25 parquet) ...")
    epc = duckdb.sql(f"""
        SELECT certificate_number, address1, address2, address3,
               postcode, outcode, total_floor_area, current_energy_rating,
               current_energy_efficiency, inspection_date
        FROM '{M25_EPC_PARQUET}'
    """).df()
    epc["addr_key"] = [
        normalise_text(" ".join(filter(None, [r.address1, r.address2, r.address3])))
        for r in epc.itertuples()
    ]
    epc["join_key"] = epc["postcode"] + "|" + epc["addr_key"]
    print(f"  EPC certificates: {len(epc):,}")

    # ----- match -----
    print("Joining ...")
    epc_keys = set(epc["join_key"])
    ppd_rows["matched"] = ppd_rows["join_key"].isin(epc_keys)

    # ----- per-outcode match rate -----
    by_outcode = ppd_rows.groupby("outcode").agg(
        transactions=("matched", "size"),
        matched=("matched", "sum"),
    )
    by_outcode["rate"] = by_outcode["matched"] / by_outcode["transactions"]
    by_outcode = by_outcode.sort_values("transactions", ascending=False)

    # ----- overall (transaction-weighted) -----
    overall_rate = ppd_rows["matched"].mean()
    overall_n = int(ppd_rows["matched"].sum())
    overall_total = len(ppd_rows)

    print(f"\n{'='*64}")
    print("M25-wide match rate (transaction-weighted)")
    print(f"{'='*64}")
    print(f"  {overall_rate:.1%}  ({overall_n:,} / {overall_total:,})")
    verdict_floor = "PASS" if overall_rate >= HIT_RATE_FLOOR else "FAIL"
    verdict_target = "PASS" if overall_rate >= HIT_RATE_TARGET else "FAIL"
    print(f"  vs 60 % downgrade floor: {verdict_floor}")
    print(f"  vs 70 % target:          {verdict_target}")

    # ----- per-outcode distribution -----
    n_outcodes = len(by_outcode)
    n_below_floor = (by_outcode["rate"] < HIT_RATE_FLOOR).sum()
    n_below_target = (by_outcode["rate"] < HIT_RATE_TARGET).sum()
    print(f"\nPer-outcode distribution ({n_outcodes} outcodes):")
    print(f"  below 60 % floor: {n_below_floor} outcodes "
          f"({n_below_floor/n_outcodes:.0%})")
    print(f"  below 70 % target: {n_below_target} outcodes "
          f"({n_below_target/n_outcodes:.0%})")

    # ----- per-area aggregate (E, SE, SW, KT, etc.) -----
    ppd_rows["area"] = ppd_rows["outcode"].str.extract(r"^([A-Z]+)", expand=False)
    by_area = ppd_rows.groupby("area").agg(
        transactions=("matched", "size"),
        matched=("matched", "sum"),
    )
    by_area["rate"] = by_area["matched"] / by_area["transactions"]
    by_area = by_area.sort_values("rate", ascending=True)
    print(f"\nPer-area rates (sorted worst -> best):")
    for area, row in by_area.iterrows():
        flag = " " if row["rate"] >= HIT_RATE_FLOOR else "!"
        print(f"  {flag} {area:<4} {row['rate']:.1%}  "
              f"({int(row['matched']):>7,} / {int(row['transactions']):>7,})")

    # ----- top 5 worst and best outcodes (by rate, min 200 transactions) -----
    sample = by_outcode[by_outcode["transactions"] >= 200].sort_values("rate")
    print(f"\n5 worst outcodes (>= 200 transactions):")
    for oc, row in sample.head(5).iterrows():
        print(f"  {oc:<5} {row['rate']:.1%}  "
              f"({int(row['matched'])}/{int(row['transactions'])})")
    print(f"5 best outcodes (>= 200 transactions):")
    for oc, row in sample.tail(5).iterrows():
        print(f"  {oc:<5} {row['rate']:.1%}  "
              f"({int(row['matched'])}/{int(row['transactions'])})")

    # ----- KT3 sanity (matches the commit b191187 evidence at 77.9%) -----
    if "KT3" in by_outcode.index:
        kt3 = by_outcode.loc["KT3"]
        print(f"\nKT3 sanity (assignment Part 1 evidence was 77.9 %): "
              f"{kt3['rate']:.1%}  "
              f"({int(kt3['matched'])}/{int(kt3['transactions'])})")


if __name__ == "__main__":
    main()
