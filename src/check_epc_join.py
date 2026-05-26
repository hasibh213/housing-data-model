#!/usr/bin/env python3
"""
check_epc_join.py — Assignment Part 1: EPC ↔ PPD address-join hit-rate test.

Tests plan-eng-review decision 6B (bulk EPC ZIP). The address-only join must
hit ≥70 % of PPD post-2008 transactions for KT3 to validate that the bulk
approach scales; below 70 % we need fuzzy matching before the V2-3 model.

Run:
    venv/bin/python src/check_epc_join.py

The script is parameterisable via the constants below — flip TEST_OUTCODE to
re-run for a different area without touching the join logic.
"""
import re
from pathlib import Path

import duckdb

import ppd

ROOT = Path(__file__).resolve().parent.parent
M25_PARQUET = ROOT / "data" / "m25.parquet"
EPC_GLOB = str(ROOT / "data" / "domestic-csv" / "certificates-*.csv")

TEST_OUTCODE = "KT3"
TEST_YEAR_MIN = 2008  # EPCs only mandatory from Oct 2008.
HIT_RATE_THRESHOLD = 0.70


def normalise_text(s: str) -> str:
    """Lowercase, fold flat synonyms, strip punctuation, collapse whitespace.

    Mirrors ppd.normalise_address's cleaning pipeline so a string built from
    EPC's free-text address1/2/3 lines lands on the same key as a PPD row
    built from structured paon/saon/street.
    """
    if not s:
        return ""
    s = s.lower()
    # Fold "apartment"/"apt"/"unit" -> "flat" so PPD's saon synonyms align
    # with EPC's free-text variants. Match ppd.normalise_address.
    s = re.sub(r"\b(apartment|apt|unit)\b", "flat", s)
    # Strip everything except word chars (\w is Unicode-aware in Python).
    s = re.sub(r"[^\w]+", " ", s, flags=re.UNICODE)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def main():
    # ----- PPD side: KT3 post-2008 transactions -----
    ppd_rows = duckdb.sql(f"""
        SELECT transaction_id, paon, saon, street, postcode, year, price,
               property_type, old_new
        FROM '{M25_PARQUET}'
        WHERE outcode = '{TEST_OUTCODE}' AND year >= {TEST_YEAR_MIN}
          AND postcode IS NOT NULL AND postcode <> ''
    """).df()
    print(f"PPD {TEST_OUTCODE} post-{TEST_YEAR_MIN}: {len(ppd_rows):,} transactions")

    ppd_rows["addr_key"] = [
        ppd.normalise_address(paon=r.paon, saon=r.saon, street=r.street)
        for r in ppd_rows.itertuples()
    ]
    ppd_rows["join_key"] = ppd_rows["postcode"] + "|" + ppd_rows["addr_key"]

    # ----- EPC side: all years, KT3 postcodes -----
    # union_by_name handles schema drift across the 15 yearly files;
    # all_varchar keeps a bad UPRN or rating from aborting the scan.
    epc = duckdb.sql(f"""
        SELECT certificate_number, address1, address2, address3,
               postcode, uprn, current_energy_rating, current_energy_efficiency,
               inspection_date
        FROM read_csv('{EPC_GLOB}', all_varchar=true, union_by_name=true,
                      header=true)
        WHERE postcode LIKE '{TEST_OUTCODE} %'
    """).df()
    print(f"EPC certs in {TEST_OUTCODE}: {len(epc):,}")

    epc["addr_key"] = [
        normalise_text(" ".join(filter(None, [r.address1, r.address2, r.address3])))
        for r in epc.itertuples()
    ]
    epc["join_key"] = epc["postcode"] + "|" + epc["addr_key"]

    # ----- hit rate -----
    epc_keys = set(epc["join_key"])
    ppd_rows["matched"] = ppd_rows["join_key"].isin(epc_keys)
    hit_rate = ppd_rows["matched"].mean()
    n_hit = int(ppd_rows["matched"].sum())
    n_total = len(ppd_rows)

    verdict = "PASS" if hit_rate >= HIT_RATE_THRESHOLD else "FAIL"
    print(f"\nHit rate: {hit_rate:.1%}  ({n_hit:,}/{n_total:,})  "
          f"→ {verdict} (threshold {HIT_RATE_THRESHOLD:.0%})")

    # ----- distribution: how many EPCs match per PPD row? -----
    epc_counts_by_key = epc.groupby("join_key").size()
    ppd_rows["epc_matches"] = ppd_rows["join_key"].map(epc_counts_by_key).fillna(0).astype(int)
    print("\nEPC-matches-per-PPD-row distribution:")
    print(ppd_rows["epc_matches"].value_counts().sort_index().to_string())

    # ----- failure analysis: 15 unmatched PPD samples -----
    print("\n--- 15 unmatched PPD rows (sample) ---")
    unmatched = ppd_rows[~ppd_rows["matched"]].head(15)
    for _, p in unmatched.iterrows():
        print(f"  '{p['paon']!s:<20}' / '{p['saon']!s:<15}' / "
              f"'{p['street']!s:<25}' / {p['postcode']} "
              f"-> key='{p['addr_key']}'")

    # ----- sanity: 5 matched pairs -----
    print("\n--- 5 matched pairs (sanity) ---")
    matched = ppd_rows[ppd_rows["matched"]].head(5)
    for _, p in matched.iterrows():
        e = epc[epc["join_key"] == p["join_key"]].iloc[0]
        print(f"  PPD: paon='{p['paon']}', saon='{p['saon']}', "
              f"street='{p['street']}', {p['postcode']}, £{int(p['price']):,}, {p['year']}")
        print(f"  EPC: '{e['address1']}', '{e['address2']}', '{e['address3']}', "
              f"{e['postcode']}, {e['current_energy_rating']} ({e['current_energy_efficiency']})")
        print()


if __name__ == "__main__":
    main()
