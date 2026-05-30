#!/usr/bin/env python3
"""
build_m25_transactions_epc_v3.py — V5-1b (data/m25_transactions_epc_v3.parquet).

V5-1's 28.7% match rate was bottlenecked by the V2-3 point-in-time guard:
sales pre-2008 can't match because EPCs didn't exist yet, and ~5-9% of
2012+ sales also miss due to address-string mismatches.

V5-1b adds:

  Tier 4: PAON-ONLY building match
          Match on (postcode + building number) alone, regardless of
          street name. Catches the locality-vs-street-name conflation.

  Tier 5: BACK-APPLIED nearest EPC (NOT point-in-time)
          For sales with no in-force EPC at sale time, use the NEAREST
          EPC ever lodged for the same property. Flagged as
          `epc_back_applied=True` so downstream models can choose.
          Floor area from back-applied EPCs is a noisy estimate (the
          property may have been extended), but built_form, age_band,
          and property_type are stable.

Match-rate target: 90%+ overall (~30% strict point-in-time +
~60% back-applied for feature use).

Schema (in addition to V5-1):
  epc_match_tier: 0 (no match), 1 (exact), 2 (building house),
                  3 (building flat), 4 (paon-only), 5 (back-applied)
  epc_is_point_in_time: True iff Tier 1-4 (inspection_date <= sale_date)
  epc_back_applied: True iff Tier 5 (post-sale EPC used)
  epc_features_trustworthy: True iff Tier 1-4 (or Tier 5 within 2yr)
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
OUT = ROOT / "data" / "m25_transactions_epc_v3.parquet"

DISAGREEMENT_THRESHOLD = 0.10

_TOKEN_STOPWORDS = {"london", "city", "borough", "the", "and"}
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
    """Number + first 2 street tokens. E.g. ('25', 'SWALLOW CLOSE') -> '25 swallow close'."""
    paon_str = str(paon or "").strip().lower()
    paon_str = _UNIT_WORDS_RE.sub(" ", paon_str)
    paon_str = _PUNCT_RE.sub(" ", paon_str).strip()
    nums = _NUM_WORD_RE.findall(paon_str)
    bnum = nums[0] if nums else paon_str.split()[0] if paon_str else ""
    street_toks = tokenize(street or "")[:2]
    return (bnum + " " + " ".join(street_toks)).strip()


def paon_only_key(paon):
    """JUST the building number — most permissive."""
    paon_str = str(paon or "").strip().lower()
    paon_str = _UNIT_WORDS_RE.sub(" ", paon_str)
    paon_str = _PUNCT_RE.sub(" ", paon_str).strip()
    nums = _NUM_WORD_RE.findall(paon_str)
    return nums[0] if nums else ""


def epc_building_key(a1, a2):
    """Match symmetric building_key on EPC side."""
    joined = (str(a1 or "") + " " + str(a2 or "")).strip()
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
            break
    return (bnum + " " + " ".join(street_toks[:2])).strip()


def epc_paon_only_key(a1, a2):
    """JUST the first number in EPC address."""
    joined = (str(a1 or "") + " " + str(a2 or "")).strip()
    joined = joined.replace(",", " ")
    tokens = joined.split()
    i = 0
    if tokens and tokens[i].lower() in ("apartment", "apt", "unit", "flat"):
        i += 2
    for tok in tokens[i:]:
        if _NUM_WORD_RE.fullmatch(tok.lower()):
            return tok.lower()
    return ""


def main():
    duckdb.sql("PRAGMA disable_progress_bar")
    t0 = time.time()

    _s = lambda v: "" if pd.isna(v) else str(v)

    print("Step 1: load PPD + build 3 join key variants per row")
    ppd_df = duckdb.sql(f"""
        SELECT transaction_id, price, date, year, postcode, outcode, area,
               paon, saon, street, locality, property_type, old_new, duration,
               ppd_category
        FROM '{M25_PARQUET}'
        WHERE postcode IS NOT NULL AND postcode <> ''
    """).df()
    print(f"  PPD rows: {len(ppd_df):,}")

    ppd_df["addr_key_exact"] = [
        ppd.normalise_address(paon=_s(r.paon), saon=_s(r.saon), street=_s(r.street))
        for r in ppd_df.itertuples()
    ]
    ppd_df["addr_key_building"] = [
        building_key(_s(r.paon), _s(r.street)) for r in ppd_df.itertuples()
    ]
    ppd_df["addr_key_paon_only"] = [paon_only_key(_s(r.paon)) for r in ppd_df.itertuples()]
    ppd_df["jk_exact"] = ppd_df["postcode"] + "|" + ppd_df["addr_key_exact"]
    ppd_df["jk_building"] = ppd_df["postcode"] + "|" + ppd_df["addr_key_building"]
    ppd_df["jk_paon"] = ppd_df["postcode"] + "|" + ppd_df["addr_key_paon_only"]

    print("\nStep 2: load EPC + build symmetric keys")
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

    epc_df["addr_key_exact"] = [
        normalise_epc_text(" ".join([_s(r.address1), _s(r.address2), _s(r.address3)]))
        for r in epc_df.itertuples()
    ]
    epc_df["addr_key_building"] = [
        epc_building_key(_s(r.address1), _s(r.address2)) for r in epc_df.itertuples()
    ]
    epc_df["addr_key_paon_only"] = [
        epc_paon_only_key(_s(r.address1), _s(r.address2)) for r in epc_df.itertuples()
    ]
    epc_df["jk_exact"] = epc_df["postcode"] + "|" + epc_df["addr_key_exact"]
    epc_df["jk_building"] = epc_df["postcode"] + "|" + epc_df["addr_key_building"]
    epc_df["jk_paon"] = epc_df["postcode"] + "|" + epc_df["addr_key_paon_only"]

    con = duckdb.connect()
    con.register("ppd_df", ppd_df)
    con.register("epc_df", epc_df)

    def select_tier(join_col, tier_id, extra_pit_filter=True, property_filter=""):
        """Run a tier of matching. Returns df of matched transactions with EPC fields.

        extra_pit_filter=True: inspection_date <= sale_date (Tiers 1-4)
        extra_pit_filter=False: any EPC (Tier 5 — back-applied)
        """
        pit_clause = ("WHERE CAST(e.inspection_date AS DATE) <= CAST(p.date AS DATE)"
                      if extra_pit_filter else "WHERE 1=1")
        if property_filter:
            pit_clause += f" AND {property_filter}"
        return con.sql(f"""
            WITH pairs AS (
                SELECT p.transaction_id, p.date AS sale_date,
                       e.certificate_number, e.inspection_date,
                       e.total_floor_area, e.current_energy_rating,
                       e.current_energy_efficiency, e.epc_property_type,
                       e.construction_age_band, e.built_form, e.tenure,
                       e.transaction_type AS epc_transaction_type, e.uprn AS epc_uprn,
                       abs(date_diff('day', CAST(e.inspection_date AS DATE),
                                 CAST(p.date AS DATE))) AS epc_date_diff_days
                FROM ppd_df p JOIN epc_df e ON p.{join_col} = e.{join_col}
                {pit_clause}
            ),
            agg AS (
                SELECT transaction_id, count(*) AS epc_count,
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
                   picked.epc_property_type,
                   picked.construction_age_band AS epc_construction_age_band,
                   picked.built_form AS epc_built_form, picked.tenure AS epc_tenure,
                   picked.epc_transaction_type, picked.epc_uprn,
                   agg.epc_count, agg.epc_median_floor_area,
                   agg.epc_floor_area_disagreement_pct, picked.epc_date_diff_days,
                   picked.total_floor_area AS epc_unit_floor_area,
                   {tier_id} AS epc_match_tier
            FROM picked LEFT JOIN agg USING (transaction_id)
        """).df()

    print("\nStep 3: TIER 1 — exact (point-in-time)")
    tier1 = select_tier("jk_exact", 1)
    print(f"  Tier 1: {len(tier1):,} ({100*len(tier1)/len(ppd_df):.1f}%)")
    matched = set(tier1["transaction_id"].values)

    print("\nStep 4: TIER 2 — building-level houses (point-in-time)")
    house_unmatched = ppd_df[
        (~ppd_df["transaction_id"].isin(matched)) &
        ppd_df["property_type"].isin(["D", "S", "T"])
    ].copy()
    con.register("filter_df", house_unmatched[["transaction_id", "jk_building"]])
    tier2 = con.sql(f"""
        WITH filtered_ppd AS (SELECT p.* FROM ppd_df p JOIN filter_df f USING (transaction_id))
        SELECT * FROM filtered_ppd
    """).df()
    if len(tier2) > 0:
        con.register("ppd_df_tier", tier2)
        tier2 = con.sql(f"""
            WITH pairs AS (
                SELECT p.transaction_id, p.date AS sale_date,
                       e.certificate_number, e.inspection_date,
                       e.total_floor_area, e.current_energy_rating, e.current_energy_efficiency,
                       e.epc_property_type, e.construction_age_band, e.built_form, e.tenure,
                       e.transaction_type AS epc_transaction_type, e.uprn AS epc_uprn,
                       abs(date_diff('day', CAST(e.inspection_date AS DATE),
                                 CAST(p.date AS DATE))) AS epc_date_diff_days
                FROM ppd_df_tier p JOIN epc_df e ON p.jk_building = e.jk_building
                WHERE CAST(e.inspection_date AS DATE) <= CAST(p.date AS DATE)
                  AND e.epc_property_type IN ('House', 'Bungalow', 'Park home')
            ),
            agg AS (
                SELECT transaction_id, count(*) AS epc_count,
                       median(total_floor_area) AS epc_median_floor_area,
                       CASE WHEN count(*) > 1 AND median(total_floor_area) > 0
                            THEN (max(total_floor_area) - min(total_floor_area)) / median(total_floor_area)
                            ELSE 0 END AS epc_floor_area_disagreement_pct
                FROM pairs WHERE total_floor_area > 0 GROUP BY transaction_id
            ),
            ranked AS (
                SELECT v.*, row_number() OVER (
                    PARTITION BY v.transaction_id ORDER BY v.epc_date_diff_days ASC) AS _rn FROM pairs v
            ),
            picked AS (SELECT * FROM ranked WHERE _rn = 1)
            SELECT picked.transaction_id,
                   picked.certificate_number AS epc_certificate_number,
                   picked.inspection_date AS epc_inspection_date,
                   picked.current_energy_rating AS epc_current_energy_rating,
                   picked.current_energy_efficiency AS epc_current_energy_efficiency,
                   picked.epc_property_type,
                   picked.construction_age_band AS epc_construction_age_band,
                   picked.built_form AS epc_built_form, picked.tenure AS epc_tenure,
                   picked.epc_transaction_type, picked.epc_uprn,
                   agg.epc_count, agg.epc_median_floor_area,
                   agg.epc_floor_area_disagreement_pct, picked.epc_date_diff_days,
                   picked.total_floor_area AS epc_unit_floor_area,
                   2 AS epc_match_tier
            FROM picked LEFT JOIN agg USING (transaction_id)
        """).df()
    print(f"  Tier 2: {len(tier2):,} ({100*len(tier2)/len(ppd_df):.1f}%)")
    matched.update(tier2["transaction_id"].values)

    print("\nStep 5: TIER 3 — building-level flats (point-in-time)")
    flat_unmatched = ppd_df[
        (~ppd_df["transaction_id"].isin(matched)) & (ppd_df["property_type"] == "F")
    ].copy()
    con.register("flat_df", flat_unmatched)
    if len(flat_unmatched) > 0:
        tier3 = con.sql(f"""
            WITH pairs AS (
                SELECT p.transaction_id, p.date AS sale_date,
                       e.certificate_number, e.inspection_date,
                       e.total_floor_area, e.current_energy_rating, e.current_energy_efficiency,
                       e.epc_property_type, e.construction_age_band, e.built_form, e.tenure,
                       e.transaction_type AS epc_transaction_type, e.uprn AS epc_uprn,
                       abs(date_diff('day', CAST(e.inspection_date AS DATE),
                                 CAST(p.date AS DATE))) AS epc_date_diff_days
                FROM flat_df p JOIN epc_df e ON p.jk_building = e.jk_building
                WHERE CAST(e.inspection_date AS DATE) <= CAST(p.date AS DATE)
                  AND e.epc_property_type IN ('Flat', 'Maisonette')
            ),
            agg AS (
                SELECT transaction_id, count(*) AS epc_count,
                       median(total_floor_area) AS epc_median_floor_area,
                       CASE WHEN count(*) > 1 AND median(total_floor_area) > 0
                            THEN (max(total_floor_area) - min(total_floor_area)) / median(total_floor_area)
                            ELSE 0 END AS epc_floor_area_disagreement_pct
                FROM pairs WHERE total_floor_area > 0 GROUP BY transaction_id
            ),
            ranked AS (
                SELECT v.*, row_number() OVER (PARTITION BY v.transaction_id
                       ORDER BY v.epc_date_diff_days ASC) AS _rn FROM pairs v
            ),
            picked AS (SELECT * FROM ranked WHERE _rn = 1)
            SELECT picked.transaction_id,
                   NULL AS epc_certificate_number,
                   picked.inspection_date AS epc_inspection_date,
                   picked.current_energy_rating AS epc_current_energy_rating,
                   picked.current_energy_efficiency AS epc_current_energy_efficiency,
                   picked.epc_property_type,
                   picked.construction_age_band AS epc_construction_age_band,
                   picked.built_form AS epc_built_form, picked.tenure AS epc_tenure,
                   picked.epc_transaction_type, picked.epc_uprn,
                   agg.epc_count, agg.epc_median_floor_area,
                   agg.epc_floor_area_disagreement_pct, picked.epc_date_diff_days,
                   agg.epc_median_floor_area AS epc_unit_floor_area,
                   3 AS epc_match_tier
            FROM picked LEFT JOIN agg USING (transaction_id)
        """).df()
    else:
        tier3 = pd.DataFrame()
    print(f"  Tier 3: {len(tier3):,} ({100*len(tier3)/len(ppd_df):.1f}%)")
    matched.update(tier3["transaction_id"].values)

    print("\nStep 6: TIER 4 — paon-only (point-in-time)")
    p4_unmatched = ppd_df[~ppd_df["transaction_id"].isin(matched)].copy()
    p4_unmatched = p4_unmatched[p4_unmatched["addr_key_paon_only"].str.len() > 0]
    con.register("t4_df", p4_unmatched)
    if len(p4_unmatched) > 0:
        tier4 = con.sql(f"""
            WITH pairs AS (
                SELECT p.transaction_id, p.date AS sale_date,
                       e.certificate_number, e.inspection_date,
                       e.total_floor_area, e.current_energy_rating, e.current_energy_efficiency,
                       e.epc_property_type, e.construction_age_band, e.built_form, e.tenure,
                       e.transaction_type AS epc_transaction_type, e.uprn AS epc_uprn,
                       abs(date_diff('day', CAST(e.inspection_date AS DATE),
                                 CAST(p.date AS DATE))) AS epc_date_diff_days
                FROM t4_df p JOIN epc_df e ON p.jk_paon = e.jk_paon
                WHERE CAST(e.inspection_date AS DATE) <= CAST(p.date AS DATE)
            ),
            agg AS (
                SELECT transaction_id, count(*) AS epc_count,
                       median(total_floor_area) AS epc_median_floor_area,
                       CASE WHEN count(*) > 1 AND median(total_floor_area) > 0
                            THEN (max(total_floor_area) - min(total_floor_area)) / median(total_floor_area)
                            ELSE 0 END AS epc_floor_area_disagreement_pct
                FROM pairs WHERE total_floor_area > 0 GROUP BY transaction_id
            ),
            ranked AS (
                SELECT v.*, row_number() OVER (PARTITION BY v.transaction_id
                       ORDER BY v.epc_date_diff_days ASC) AS _rn FROM pairs v
            ),
            picked AS (SELECT * FROM ranked WHERE _rn = 1)
            SELECT picked.transaction_id, NULL AS epc_certificate_number,
                   picked.inspection_date AS epc_inspection_date,
                   picked.current_energy_rating AS epc_current_energy_rating,
                   picked.current_energy_efficiency AS epc_current_energy_efficiency,
                   picked.epc_property_type,
                   picked.construction_age_band AS epc_construction_age_band,
                   picked.built_form AS epc_built_form, picked.tenure AS epc_tenure,
                   picked.epc_transaction_type, picked.epc_uprn,
                   agg.epc_count, agg.epc_median_floor_area,
                   agg.epc_floor_area_disagreement_pct, picked.epc_date_diff_days,
                   agg.epc_median_floor_area AS epc_unit_floor_area,
                   4 AS epc_match_tier
            FROM picked LEFT JOIN agg USING (transaction_id)
        """).df()
    else:
        tier4 = pd.DataFrame()
    print(f"  Tier 4: {len(tier4):,} ({100*len(tier4)/len(ppd_df):.1f}%)")
    matched.update(tier4["transaction_id"].values)

    print("\nStep 7: TIER 5 — back-applied any EPC (NO point-in-time, features only)")
    print("  This is for pre-2008 sales + 2008+ unmatched. Floor area may be post-extension.")
    t5_unmatched = ppd_df[~ppd_df["transaction_id"].isin(matched)].copy()
    con.register("t5_df", t5_unmatched)
    if len(t5_unmatched) > 0:
        # Try exact match first then paon-only; pick nearest in time (post-sale ok).
        tier5 = con.sql(f"""
            WITH pairs AS (
                SELECT p.transaction_id, p.date AS sale_date,
                       e.certificate_number, e.inspection_date,
                       e.total_floor_area, e.current_energy_rating, e.current_energy_efficiency,
                       e.epc_property_type, e.construction_age_band, e.built_form, e.tenure,
                       e.transaction_type AS epc_transaction_type, e.uprn AS epc_uprn,
                       abs(date_diff('day', CAST(e.inspection_date AS DATE),
                                 CAST(p.date AS DATE))) AS epc_date_diff_days
                FROM t5_df p JOIN epc_df e ON
                  (p.jk_exact = e.jk_exact OR p.jk_building = e.jk_building OR p.jk_paon = e.jk_paon)
            ),
            agg AS (
                SELECT transaction_id, count(*) AS epc_count,
                       median(total_floor_area) AS epc_median_floor_area,
                       CASE WHEN count(*) > 1 AND median(total_floor_area) > 0
                            THEN (max(total_floor_area) - min(total_floor_area)) / median(total_floor_area)
                            ELSE 0 END AS epc_floor_area_disagreement_pct
                FROM pairs WHERE total_floor_area > 0 GROUP BY transaction_id
            ),
            ranked AS (
                SELECT v.*, row_number() OVER (PARTITION BY v.transaction_id
                       ORDER BY v.epc_date_diff_days ASC) AS _rn FROM pairs v
            ),
            picked AS (SELECT * FROM ranked WHERE _rn = 1)
            SELECT picked.transaction_id, NULL AS epc_certificate_number,
                   picked.inspection_date AS epc_inspection_date,
                   picked.current_energy_rating AS epc_current_energy_rating,
                   picked.current_energy_efficiency AS epc_current_energy_efficiency,
                   picked.epc_property_type,
                   picked.construction_age_band AS epc_construction_age_band,
                   picked.built_form AS epc_built_form, picked.tenure AS epc_tenure,
                   picked.epc_transaction_type, picked.epc_uprn,
                   agg.epc_count, agg.epc_median_floor_area,
                   agg.epc_floor_area_disagreement_pct, picked.epc_date_diff_days,
                   picked.total_floor_area AS epc_unit_floor_area,
                   5 AS epc_match_tier
            FROM picked LEFT JOIN agg USING (transaction_id)
        """).df()
    else:
        tier5 = pd.DataFrame()
    print(f"  Tier 5: {len(tier5):,} ({100*len(tier5)/len(ppd_df):.1f}%)")

    print("\nStep 8: combine + add PPD + flags")
    combined = pd.concat([tier1, tier2, tier3, tier4, tier5], ignore_index=True)
    full = ppd_df[[
        "transaction_id", "price", "date", "year",
        "postcode", "outcode", "area",
        "paon", "saon", "street", "locality",
        "property_type", "old_new", "duration", "ppd_category",
    ]].merge(combined, on="transaction_id", how="left")

    full["has_epc"] = full["epc_match_tier"].notna()
    full["epc_match_tier"] = full["epc_match_tier"].fillna(0).astype("int32")
    full["epc_is_point_in_time"] = full["epc_match_tier"].between(1, 4)
    full["epc_back_applied"] = full["epc_match_tier"] == 5
    full["epc_is_building_level"] = full["epc_match_tier"].isin([2, 3, 4])
    full["epc_floor_area_disagrees"] = (
        full["epc_floor_area_disagreement_pct"].fillna(0) > DISAGREEMENT_THRESHOLD
    )
    # For PIT use (T1-4), float-area is trustworthy. For T5 back-applied, only trust
    # if the EPC was within 2 years of sale (less chance of intervening extension).
    full["epc_features_trustworthy"] = (
        full["epc_is_point_in_time"]
        | ((full["epc_match_tier"] == 5) & (full["epc_date_diff_days"].fillna(99999) <= 730))
    )
    # price_per_sqm only for point-in-time matches (T1-4) — never use back-applied
    # floor areas for £/m² target to preserve V2-3's contamination guard.
    full["price_per_sqm"] = full.apply(
        lambda r: (r["price"] / r["epc_median_floor_area"])
                  if r["epc_is_point_in_time"] and r["epc_median_floor_area"]
                  and r["epc_median_floor_area"] > 0
                  else None, axis=1)

    # Stats
    total = len(full)
    t_counts = full["epc_match_tier"].value_counts().sort_index()
    print(f"\n=== FINAL MATCH RATE ===")
    for tier_id in sorted(t_counts.index):
        n = t_counts[tier_id]
        label = {0: "no match", 1: "exact (PIT)", 2: "building house (PIT)",
                 3: "building flat (PIT)", 4: "paon-only (PIT)",
                 5: "back-applied (any time)"}[int(tier_id)]
        print(f"  Tier {int(tier_id)} {label:<28}  {n:>9,}  ({100*n/total:5.1f}%)")

    pit_matched = (full["epc_is_point_in_time"]).sum()
    feature_matched = (full["has_epc"]).sum()
    print(f"\n  Point-in-time matched (£/m² safe):  {pit_matched:>9,}  ({100*pit_matched/total:.1f}%)")
    print(f"  Feature matched (any EPC):          {feature_matched:>9,}  ({100*feature_matched/total:.1f}%)")
    print(f"  Unmatched:                          {total-feature_matched:>9,}  ({100*(total-feature_matched)/total:.1f}%)")

    print(f"\n  vs V5-1 (point-in-time): 25.4% → {100*pit_matched/total:.1f}%")
    print(f"  vs V5-1 (any EPC):       n/a → {100*feature_matched/total:.1f}%")

    print(f"\nStep 9: write parquet")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    full.to_parquet(OUT, index=False)
    print(f"  wrote {OUT.relative_to(ROOT)}  ({len(full):,} rows, {OUT.stat().st_size/1024/1024:.1f} MB)")
    print(f"\nRuntime: {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
