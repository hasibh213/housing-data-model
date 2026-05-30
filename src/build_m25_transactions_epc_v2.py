#!/usr/bin/env python3
"""
build_m25_transactions_epc_v2.py — V5-1 (data/m25_transactions_epc_v2.parquet).

Multi-pass EPC matching to raise match rate from V2-1's 25.4% baseline.
Preserves the V2-3 point-in-time guard (inspection_date <= sale_date).

Each transaction gets the best available match across these passes:

  Tier 1: EXACT (current V2-1 behaviour)
          Match on postcode + (saon+paon+street) normalized.

  Tier 2: TOKEN-SUBSET
          Match on postcode + (paon+street) normalized, where the PPD
          token set is a SUBSET of the EPC token set. Handles cases where
          EPC packs locality ('Chafford Hundred') into address2 that PPD
          stores in `locality`, etc. Restricted to property_type in
          (D, S, T) — houses — where SAON is generally absent.

  Tier 3: BUILDING-LEVEL FALLBACK (for flats only)
          For property_type=F where Tier 1+2 failed: match on
          postcode + (paon+street), aggregate over ALL EPCs in that
          building. Sale gets the building's MEDIAN floor area, MODE
          energy rating, MODE construction age band, etc.
          A flag `epc_match_tier=3` (and `epc_is_building_level=True`)
          signals downstream models that this is a building average, not
          a unit-level match — so noise will be higher and per-unit
          variance is lost.

Notes on correctness:
  - We do NOT fall back houses to building level (they ARE the building).
  - We do NOT mix unit-level + building-level features within a single
    transaction record — it's one or the other.
  - The point-in-time guard applies to all tiers identically.

Output: data/m25_transactions_epc_v2.parquet (same columns as
m25_transactions_epc.parquet + new epc_match_tier, epc_is_building_level).
"""
import re
import time
from pathlib import Path

import duckdb
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ppd

ROOT = Path(__file__).resolve().parent.parent
M25_PARQUET = ROOT / "data" / "m25.parquet"
M25_EPC_PARQUET = ROOT / "data" / "m25_epc.parquet"
OUT = ROOT / "data" / "m25_transactions_epc_v2.parquet"

DISAGREEMENT_THRESHOLD = 0.10

# Tokens to discard when computing the token-set match — locality / generic words.
_TOKEN_STOPWORDS = {
    "london", "city", "borough", "the", "and",
}
# Common street-type abbreviation folding so "rd" matches "road" etc.
_STREET_ABBREVS = {
    "rd": "road", "st": "street", "ave": "avenue", "av": "avenue",
    "ln": "lane", "ct": "court", "cl": "close", "cres": "crescent",
    "dr": "drive", "pl": "place", "sq": "square", "ter": "terrace",
    "pk": "park", "gdns": "gardens", "grn": "green", "hl": "hill",
    "yd": "yard", "br": "bridge", "ho": "house",
}
_PUNCT_RE = re.compile(r"[^\w]+", re.UNICODE)
_SPACES_RE = re.compile(r"\s+")
_UNIT_WORDS_RE = re.compile(r"\b(apartment|apt|unit|flat)\b")
_NUM_WORD_RE = re.compile(r"\d+[a-z]?")


def normalise_epc_text(s):
    if not s:
        return ""
    s = s.lower()
    s = _UNIT_WORDS_RE.sub("flat", s)
    s = _PUNCT_RE.sub(" ", s)
    s = _SPACES_RE.sub(" ", s).strip()
    return s


def tokenize(s):
    """Return canonicalized non-empty token list (no stopwords, abbrevs folded)."""
    if not s:
        return []
    s = s.lower()
    s = _PUNCT_RE.sub(" ", s)
    tokens = []
    for t in s.split():
        if t in _TOKEN_STOPWORDS:
            continue
        tokens.append(_STREET_ABBREVS.get(t, t))
    return tokens


def building_key(paon, street):
    """Building-level key: house-number + FIRST 2 street tokens (no flat/saon).

    Symmetric with epc_building_key: capping at 2 street tokens avoids
    pulling locality from EPC address2/3 while matching the street name.
    """
    paon_str = str(paon or "").strip().lower()
    paon_str = _UNIT_WORDS_RE.sub(" ", paon_str)
    paon_str = _PUNCT_RE.sub(" ", paon_str).strip()
    nums = _NUM_WORD_RE.findall(paon_str)
    bnum = nums[0] if nums else paon_str.split()[0] if paon_str else ""
    street_toks = tokenize(street or "")[:2]
    return (bnum + " " + " ".join(street_toks)).strip()


def main():
    duckdb.sql("PRAGMA disable_progress_bar")
    t0 = time.time()

    print("Step 1: load PPD (full M25)")
    ppd_df = duckdb.sql(f"""
        SELECT transaction_id, price, date, year, postcode, outcode, area,
               paon, saon, street, locality, property_type, old_new, duration,
               ppd_category
        FROM '{M25_PARQUET}'
        WHERE postcode IS NOT NULL AND postcode <> ''
    """).df()
    print(f"  PPD rows: {len(ppd_df):,}")

    _s = lambda v: "" if pd.isna(v) else str(v)

    print("\nStep 2: build PPD address keys (3 variants)")
    ppd_df["addr_key_exact"] = [
        ppd.normalise_address(paon=_s(r.paon), saon=_s(r.saon), street=_s(r.street))
        for r in ppd_df.itertuples()
    ]
    ppd_df["addr_tokens_house"] = [
        tuple(sorted(set(tokenize(_s(r.paon) + " " + _s(r.street) + " " + _s(r.locality)))))
        for r in ppd_df.itertuples()
    ]
    ppd_df["addr_key_building"] = [
        building_key(_s(r.paon), _s(r.street))
        for r in ppd_df.itertuples()
    ]
    ppd_df["jk_exact"] = ppd_df["postcode"] + "|" + ppd_df["addr_key_exact"]
    ppd_df["jk_building"] = ppd_df["postcode"] + "|" + ppd_df["addr_key_building"]

    print("\nStep 3: load EPC")
    epc_df = duckdb.sql(f"""
        SELECT certificate_number, address1, address2, address3,
               postcode, uprn, total_floor_area, current_energy_rating,
               current_energy_efficiency, inspection_date, property_type AS epc_property_type,
               construction_age_band, built_form, tenure, transaction_type
        FROM '{M25_EPC_PARQUET}'
        WHERE total_floor_area IS NOT NULL AND total_floor_area > 0
          AND inspection_date IS NOT NULL
    """).df()
    print(f"  EPC rows: {len(epc_df):,}")

    print("\nStep 4: build EPC address keys (3 variants)")
    epc_df["addr_key_exact"] = [
        normalise_epc_text(" ".join([_s(r.address1), _s(r.address2), _s(r.address3)]))
        for r in epc_df.itertuples()
    ]
    epc_df["addr_tokens_full"] = [
        tuple(sorted(set(tokenize(_s(r.address1) + " " + _s(r.address2) + " " + _s(r.address3)))))
        for r in epc_df.itertuples()
    ]
    # EPC building key: skip leading apartment identifier, then take building
    # number + FIRST 2 street tokens (to avoid pulling locality/town from
    # address2/3 — the dominant Tier 2 miss pattern). Match symmetrically
    # against PPD's number + first-2-street-tokens.
    def epc_building_key(a1, a2):
        joined = (_s(a1) + " " + _s(a2)).strip()
        joined = joined.replace(",", " ")
        tokens = joined.split()
        i = 0
        if tokens and tokens[i].lower() in ("apartment", "apt", "unit", "flat"):
            i += 2
        rest = tokens[i:] if i <= len(tokens) else []
        bnum = ""
        street_toks = []
        for tok in rest:
            t = tok.lower()
            if not bnum and _NUM_WORD_RE.fullmatch(t):
                bnum = t
            elif t not in _TOKEN_STOPWORDS and not _NUM_WORD_RE.fullmatch(t):
                street_toks.append(_STREET_ABBREVS.get(t, t))
            if bnum and len(street_toks) >= 2:
                break  # Stop after building# + 2 street tokens
        street_toks = list(dict.fromkeys(street_toks))[:2]
        return (bnum + " " + " ".join(street_toks)).strip()

    epc_df["addr_key_building"] = [
        epc_building_key(r.address1, r.address2) for r in epc_df.itertuples()
    ]
    epc_df["jk_exact"] = epc_df["postcode"] + "|" + epc_df["addr_key_exact"]
    epc_df["jk_building"] = epc_df["postcode"] + "|" + epc_df["addr_key_building"]

    print("\nStep 5: TIER 1 — exact match (current V2-1 behaviour, point-in-time)")
    con = duckdb.connect()
    con.register("ppd_df", ppd_df)
    con.register("epc_df", epc_df)

    tier1 = con.sql(f"""
        WITH pairs AS (
            SELECT p.transaction_id, e.certificate_number, e.inspection_date,
                   e.total_floor_area, e.current_energy_rating,
                   e.current_energy_efficiency, e.epc_property_type,
                   e.construction_age_band, e.built_form, e.tenure,
                   e.transaction_type AS epc_transaction_type, e.uprn AS epc_uprn,
                   date_diff('day', CAST(e.inspection_date AS DATE),
                             CAST(p.date AS DATE)) AS epc_date_diff_days
            FROM ppd_df p JOIN epc_df e ON p.jk_exact = e.jk_exact
            WHERE CAST(e.inspection_date AS DATE) <= CAST(p.date AS DATE)
        ),
        agg AS (
            SELECT transaction_id,
                   count(*) AS epc_count,
                   median(total_floor_area) AS epc_median_floor_area,
                   CASE WHEN count(*) > 1 AND median(total_floor_area) > 0
                        THEN (max(total_floor_area) - min(total_floor_area))
                             / median(total_floor_area) ELSE 0 END AS epc_floor_area_disagreement_pct
            FROM pairs WHERE total_floor_area > 0 GROUP BY transaction_id
        ),
        ranked AS (
            SELECT v.*, row_number() OVER (
                PARTITION BY v.transaction_id ORDER BY v.epc_date_diff_days ASC) AS _rn
            FROM pairs v
        ),
        picked AS (SELECT * FROM ranked WHERE _rn = 1)
        SELECT picked.transaction_id,
               picked.certificate_number AS epc_certificate_number,
               picked.inspection_date AS epc_inspection_date,
               picked.current_energy_rating AS epc_current_energy_rating,
               picked.current_energy_efficiency AS epc_current_energy_efficiency,
               picked.epc_property_type, picked.construction_age_band AS epc_construction_age_band,
               picked.built_form AS epc_built_form, picked.tenure AS epc_tenure,
               picked.epc_transaction_type, picked.epc_uprn,
               agg.epc_count, agg.epc_median_floor_area,
               agg.epc_floor_area_disagreement_pct,
               picked.epc_date_diff_days,
               picked.total_floor_area AS epc_unit_floor_area,
               1 AS epc_match_tier,
               FALSE AS epc_is_building_level
        FROM picked LEFT JOIN agg USING (transaction_id)
    """).df()
    print(f"  Tier 1 matched: {len(tier1):,} transactions ({100*len(tier1)/len(ppd_df):.1f}%)")

    # Find unmatched
    matched_ids = set(tier1["transaction_id"].values)
    unmatched_ppd = ppd_df[~ppd_df["transaction_id"].isin(matched_ids)].copy()
    print(f"  Remaining unmatched: {len(unmatched_ppd):,}")

    print("\nStep 6a: TIER 2 — building-level for HOUSES (D/S/T)")
    # Houses: building == unit. The miss pattern is EPC having extra tokens
    # (locality, town) in address2/3 that PPD has in `locality`. Matching on
    # building_key (postcode + paon-number + street) gets a clean hit.
    house_unmatched = unmatched_ppd[unmatched_ppd["property_type"].isin(["D", "S", "T"])].copy()
    print(f"  Unmatched houses: {len(house_unmatched):,}")
    con_h = duckdb.connect()
    con_h.register("house_df", house_unmatched)
    con_h.register("epc_df", epc_df)
    tier2 = con_h.sql(f"""
        WITH pairs AS (
            SELECT p.transaction_id, p.date AS sale_date,
                   e.certificate_number, e.inspection_date,
                   e.total_floor_area, e.current_energy_rating,
                   e.current_energy_efficiency, e.epc_property_type,
                   e.construction_age_band, e.built_form, e.tenure,
                   e.transaction_type AS epc_transaction_type, e.uprn AS epc_uprn,
                   date_diff('day', CAST(e.inspection_date AS DATE),
                             CAST(p.date AS DATE)) AS epc_date_diff_days
            FROM house_df p JOIN epc_df e ON p.jk_building = e.jk_building
            WHERE CAST(e.inspection_date AS DATE) <= CAST(p.date AS DATE)
              AND e.epc_property_type IN ('House', 'Bungalow', 'Park home')
        ),
        agg AS (
            SELECT transaction_id,
                   count(*) AS epc_count,
                   median(total_floor_area) AS epc_median_floor_area,
                   CASE WHEN count(*) > 1 AND median(total_floor_area) > 0
                        THEN (max(total_floor_area) - min(total_floor_area))
                             / median(total_floor_area) ELSE 0 END AS epc_floor_area_disagreement_pct
            FROM pairs WHERE total_floor_area > 0 GROUP BY transaction_id
        ),
        ranked AS (
            SELECT v.*, row_number() OVER (
                PARTITION BY v.transaction_id ORDER BY v.epc_date_diff_days ASC) AS _rn
            FROM pairs v
        ),
        picked AS (SELECT * FROM ranked WHERE _rn = 1)
        SELECT picked.transaction_id, picked.certificate_number AS epc_certificate_number,
               picked.inspection_date AS epc_inspection_date,
               picked.current_energy_rating AS epc_current_energy_rating,
               picked.current_energy_efficiency AS epc_current_energy_efficiency,
               picked.epc_property_type,
               picked.construction_age_band AS epc_construction_age_band,
               picked.built_form AS epc_built_form, picked.tenure AS epc_tenure,
               picked.epc_transaction_type, picked.epc_uprn,
               agg.epc_count, agg.epc_median_floor_area,
               agg.epc_floor_area_disagreement_pct,
               picked.epc_date_diff_days,
               picked.total_floor_area AS epc_unit_floor_area,
               2 AS epc_match_tier,
               FALSE AS epc_is_building_level
        FROM picked LEFT JOIN agg USING (transaction_id)
    """).df()
    print(f"  Tier 2 matched: {len(tier2):,} house transactions ({100*len(tier2)/len(ppd_df):.1f}%)")
    # Remove tier2-matched from remaining unmatched
    matched_ids.update(tier2["transaction_id"].values)

    print("\nStep 6b: TIER 3 — building-level fallback (flats only)")
    flat_unmatched = unmatched_ppd[
        (unmatched_ppd["property_type"] == "F") &
        (~unmatched_ppd["transaction_id"].isin(matched_ids))
    ].copy()
    print(f"  Unmatched flats: {len(flat_unmatched):,}")

    con2 = duckdb.connect()
    con2.register("flat_df", flat_unmatched)
    con2.register("epc_df", epc_df)
    tier3 = con2.sql(f"""
        WITH pairs AS (
            SELECT p.transaction_id, p.date AS sale_date,
                   e.certificate_number, e.inspection_date,
                   e.total_floor_area, e.current_energy_rating,
                   e.current_energy_efficiency, e.epc_property_type,
                   e.construction_age_band, e.built_form, e.tenure,
                   e.transaction_type AS epc_transaction_type, e.uprn AS epc_uprn,
                   date_diff('day', CAST(e.inspection_date AS DATE),
                             CAST(p.date AS DATE)) AS epc_date_diff_days
            FROM flat_df p JOIN epc_df e ON p.jk_building = e.jk_building
            WHERE CAST(e.inspection_date AS DATE) <= CAST(p.date AS DATE)
              AND e.epc_property_type IN ('Flat', 'Maisonette')
        ),
        agg AS (
            SELECT transaction_id,
                   count(*) AS epc_count,
                   median(total_floor_area) AS epc_median_floor_area,
                   CASE WHEN count(*) > 1 AND median(total_floor_area) > 0
                        THEN (max(total_floor_area) - min(total_floor_area))
                             / median(total_floor_area) ELSE 0 END AS epc_floor_area_disagreement_pct,
                   mode(current_energy_rating) AS epc_energy_rating_mode,
                   median(current_energy_efficiency) AS epc_energy_efficiency_median,
                   mode(construction_age_band) AS epc_age_band_mode,
                   mode(built_form) AS epc_built_form_mode,
                   min(epc_date_diff_days) AS min_date_diff
            FROM pairs WHERE total_floor_area > 0
            GROUP BY transaction_id
        ),
        any_uprn AS (
            -- Pick one representative EPC per transaction (closest in time) for
            -- the cert number + uprn columns, even though we use building median for area.
            SELECT v.*, row_number() OVER (
                PARTITION BY v.transaction_id ORDER BY v.epc_date_diff_days ASC) AS _rn
            FROM pairs v
        )
        SELECT a.transaction_id,
               NULL AS epc_certificate_number,
               picked.inspection_date AS epc_inspection_date,
               a.epc_energy_rating_mode AS epc_current_energy_rating,
               CAST(a.epc_energy_efficiency_median AS INTEGER) AS epc_current_energy_efficiency,
               picked.epc_property_type,
               a.epc_age_band_mode AS epc_construction_age_band,
               a.epc_built_form_mode AS epc_built_form,
               picked.tenure AS epc_tenure,
               picked.epc_transaction_type, picked.epc_uprn,
               a.epc_count, a.epc_median_floor_area,
               a.epc_floor_area_disagreement_pct,
               a.min_date_diff AS epc_date_diff_days,
               a.epc_median_floor_area AS epc_unit_floor_area,
               3 AS epc_match_tier,
               TRUE AS epc_is_building_level
        FROM agg a
        JOIN any_uprn picked ON a.transaction_id = picked.transaction_id AND picked._rn = 1
    """).df()
    print(f"  Tier 3 matched: {len(tier3):,} flat transactions ({100*len(tier3)/len(ppd_df):.1f}%)")

    print("\nStep 7: combine all tiers + add PPD fields")
    combined = pd.concat([tier1, tier2, tier3], ignore_index=True)
    # Join back to PPD for the full row schema
    full = ppd_df[[
        "transaction_id", "price", "date", "year",
        "postcode", "outcode", "area",
        "paon", "saon", "street", "locality",
        "property_type", "old_new", "duration", "ppd_category",
    ]].merge(combined, on="transaction_id", how="left")
    # Derived columns
    full["has_epc"] = full["epc_match_tier"].notna()
    full["epc_match_tier"] = full["epc_match_tier"].fillna(0).astype("int32")
    full["epc_is_building_level"] = full["epc_is_building_level"].fillna(False)
    full["epc_floor_area_disagrees"] = (
        full["epc_floor_area_disagreement_pct"].fillna(0) > DISAGREEMENT_THRESHOLD
    )
    # price_per_sqm using epc_median_floor_area
    full["price_per_sqm"] = full.apply(
        lambda r: (r["price"] / r["epc_median_floor_area"])
                  if r["has_epc"] and r["epc_median_floor_area"] and r["epc_median_floor_area"] > 0
                  else None,
        axis=1
    )

    # Stats
    total = len(full)
    t1 = (full["epc_match_tier"] == 1).sum()
    t3 = (full["epc_match_tier"] == 3).sum()
    total_match = t1 + t3
    t2 = (full["epc_match_tier"] == 2).sum()
    total_match = t1 + t2 + t3
    print(f"\n=== FINAL MATCH RATE ===")
    print(f"  Tier 1 (exact, unit-level):     {t1:>9,} ({100*t1/total:5.1f}%)")
    print(f"  Tier 2 (building-level houses): {t2:>9,} ({100*t2/total:5.1f}%)")
    print(f"  Tier 3 (building-level flats):  {t3:>9,} ({100*t3/total:5.1f}%)")
    print(f"  Total matched:                  {total_match:>9,} ({100*total_match/total:5.1f}%)")
    print(f"  Unmatched:                      {total-total_match:>9,} ({100*(total-total_match)/total:5.1f}%)")
    print(f"\n  vs V2-1 baseline: 25.4% → {100*total_match/total:.1f}%  (Δ +{100*total_match/total - 25.4:.1f}pp)")

    print(f"\nStep 8: write parquet")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    full.to_parquet(OUT, index=False)
    print(f"  wrote {OUT.relative_to(ROOT)}  ({len(full):,} rows, {OUT.stat().st_size/1024/1024:.1f} MB)")
    print(f"\nTotal runtime: {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
