#!/usr/bin/env python3
"""
ppd.py — shared foundation for the housing-data-model pipelines.

Created in milestone V2-0. v1's build_m1/m2/m4.py each opened their own copy of
the Price Paid Data column list, the DuckDB scan, the haversine distance and the
matched-control selector. v2 adds several more pipelines on top, so the shared
pieces live here once and every pipeline imports them.

    data/pp-complete.csv  (5.4 GB, HM Land Registry Price Paid Data)
            |
            |  outcode_medians()          build_parquet.py
            v                                    |
    per-outcode yearly medians                   v
            |                             data/m25.parquet
            |  match_controls()                  |
            v                                    v
    matched-control difference-in-differences    v2 model pipelines
    (build_m1; V2-3 placebo test)

    normalise_address()  -->  EPC join (V2-1) . repeat-sales pairing (V2-5)

What is NOT here: the diff-in-differences ratio / parallel-trends maths.
build_m1 and build_m2 use different thresholds for it, so it is not genuinely
shared — each pipeline keeps its own. Only match_controls (the selection step)
is common, and the characterization test in tests/test_ppd.py pins it to v1's
output.
"""
from __future__ import annotations

import math
import re

import duckdb
import numpy as np

# --- Price Paid Data ------------------------------------------------------

# The 16 columns of HM Land Registry Price Paid Data, in file order. The CSV is
# headerless, so this list is the authoritative schema.
PPD_NAMES = [
    "transaction_id", "price", "date", "postcode", "property_type",
    "old_new", "duration", "paon", "saon", "street", "locality",
    "town", "district", "county", "ppd_category", "record_status",
]

# Charing Cross — the conventional centre of London, for distance-to-centre.
CENTRE = (51.5074, -0.1278)


# --- geography ------------------------------------------------------------

def haversine_km(lat1, lng1, lat2, lng2):
    """Great-circle distance between two lat/lng points, in kilometres."""
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lng2 - lng1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def haversine_m(lat1, lng1, lat2, lng2):
    """Great-circle distance between two lat/lng points, in metres."""
    return haversine_km(lat1, lng1, lat2, lng2) * 1000.0


# --- the scan -------------------------------------------------------------

def outcode_medians(data_path, outcodes, year_min, year_max,
                    category="A", old_new="N"):
    """
    Scan Price Paid Data and return a per-outcode yearly median-price table.

    Returns a pandas DataFrame indexed by year, one column per outcode, holding
    the median sale price. This is the scan build_m1/m2/m4 each opened inline.

    data_path   path to pp-complete.csv
    outcodes    iterable of outward codes to keep, e.g. ["KT3", "SW19"]
    year_min    earliest sale year, inclusive
    year_max    latest sale year, inclusive
    category    PPD category filter; "A" = standard price-paid, None = all
    old_new     "N" existing homes, "Y" new-builds, None = both. v2 keeps "N"
                only for the V2-3 diff-in-differences; the valuation model
                passes None to include new-builds.
    """
    names = "[" + ", ".join(f"'{n}'" for n in PPD_NAMES) + "]"
    ocs = ", ".join(f"'{o}'" for o in outcodes)
    where = [
        f"split_part(postcode, ' ', 1) IN ({ocs})",
        f"CAST(substr(date, 1, 4) AS INTEGER) BETWEEN {year_min} AND {year_max}",
    ]
    if category is not None:
        where.append(f"ppd_category = '{category}'")
    if old_new is not None:
        where.append(f"old_new = '{old_new}'")
    query = f"""
        SELECT CAST(substr(date, 1, 4) AS INTEGER) AS year,
               split_part(postcode, ' ', 1)        AS outcode,
               median(CAST(price AS BIGINT))       AS median_price
        FROM read_csv('{data_path}', header = false, all_varchar = true,
                      names = {names})
        WHERE {' AND '.join(where)}
        GROUP BY 1, 2
        ORDER BY 1, 2
    """
    raw = duckdb.sql(query).df()
    return raw.pivot(index="year", columns="outcode", values="median_price")


# --- matched controls -----------------------------------------------------

def match_controls(target, pool, dist, pre_price, k):
    """
    Select the k matched-control outcodes for `target` from `pool`.

    Each outcode is placed in a 2-D space of standardised distance-to-centre
    and standardised pre-treatment price level; the k pool members nearest the
    target in that space are returned. Standardisation uses the pool's own mean
    and std. This is build_m1.py's selection logic lifted verbatim — the
    characterization test in tests/test_ppd.py pins it to v1's output.

    target      outcode to match (need not be in `pool`)
    pool        list of candidate control outcodes
    dist        {outcode: distance-to-centre km} for target and all pool members
    pre_price   {outcode: pre-treatment mean price} likewise
    k           number of controls to return
    """
    d_vals = np.array([dist[c] for c in pool])
    p_vals = np.array([pre_price[c] for c in pool])
    d_mean, d_std = d_vals.mean(), d_vals.std()
    p_mean, p_std = p_vals.mean(), p_vals.std()

    def z(oc):
        return ((dist[oc] - d_mean) / d_std, (pre_price[oc] - p_mean) / p_std)

    zt = z(target)
    scored = sorted(pool, key=lambda c: math.hypot(z(c)[0] - zt[0],
                                                   z(c)[1] - zt[1]))
    return scored[:k]


# --- address normalisation ------------------------------------------------

_UNIT_WORDS = re.compile(r"\b(?:apartment|apt|unit)\b")
_PUNCT = re.compile(r"[^\w\s]")
_SPACES = re.compile(r"\s+")


def normalise_address(paon="", saon="", street=""):
    """
    Build the address-matching key that joins Price Paid Data to EPC records
    (V2-1) and pairs repeat sales (V2-5).

    Rule (from the v2 design doc's Assignment): concatenate the
    building/sub-building and street fields, lowercase, fold the unit words
    APARTMENT/APT/UNIT to FLAT, strip punctuation, collapse whitespace. Flat and
    building numbers are preserved, so "flat 2 14 high street" and
    "flat 5 14 high street" stay distinct.

    paon    Primary Addressable Object Name (house number/name)
    saon    Secondary Addressable Object Name (flat/unit), often empty
    street  street name
    """
    parts = [str(p or "").strip() for p in (saon, paon, street)]
    key = " ".join(p for p in parts if p).lower()
    key = _UNIT_WORDS.sub("flat", key)
    key = _PUNCT.sub(" ", key)
    key = _SPACES.sub(" ", key).strip()
    return key
