#!/usr/bin/env python3
"""
build_m5.py — milestone V2-5 (consolidated map data assembler).

Assembles the single inlined JSON the V2-5 page consumes:

    data/m25.parquet, data/m25_transactions_epc.parquet,
    data/v2_residual_surface.parquet, data/repeat_sales_index.parquet,
    data/outcode_centroids.json, data/outcode_journey_times.json,
    data/events.json, analysis/v2_model_metrics.json
                |
                v
    web/m5_data.json   (the V2-5 single source-of-truth, inlined by bundle.py)

Payload budget: ~5 MB (design doc V2-5 §). Realistic projection given the
inputs: residual surface ~60 KB, confidence layer ~15 KB, events ~15 KB,
repeat-sales (filtered to recent years) ~250 KB, journey-times ~500 KB
peak-only, model meta ~5 KB. Total ~850 KB — well under budget.

The map is Leaflet (v1 stack), not MapLibre. The design doc named MapLibre
but the rest of the v2 web layer is Leaflet-based; staying on Leaflet means
no new CDN dependency, no new vector-tile pipeline, and visual consistency
with v1's m3/m4 pages until V2-5.1 if someone wants to migrate.
"""
import csv
import json
import time
from pathlib import Path

import duckdb
import h3
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
M25_TXNS_EPC = ROOT / "data" / "m25_transactions_epc.parquet"
RESIDUAL_SURFACE = ROOT / "data" / "v5_residual_surface.parquet"  # V5-8: V5 is default (V4 below as legacy)
RESIDUAL_SURFACE_V2_LEGACY = ROOT / "data" / "v4_residual_surface.parquet"  # V4 legacy for toggle
REPEAT_SALES = ROOT / "data" / "repeat_sales_index.parquet"
CENTROIDS = ROOT / "data" / "outcode_centroids.json"
OUTCODE_POLYGONS = ROOT / "data" / "outcode_polygons.geojson"   # V3-0 T3
CPI_CSV = ROOT / "data" / "cpi.csv"                              # V3-0 T4
JOURNEY_TIMES = ROOT / "data" / "outcode_journey_times.json"
EVENTS = ROOT / "data" / "events.json"
MODEL_METRICS = ROOT / "analysis" / "v2_model_metrics.json"
PLACEBO = ROOT / "analysis" / "v2_placebo.json"
PLACEBO_PER_EVENT = ROOT / "analysis" / "v2_placebo_per_event.json"
TEMPORAL = ROOT / "analysis" / "v2_temporal_backtest.json"
V3_FORMAL_TEST = ROOT / "analysis" / "v3_formal_test.json"       # V3-1
V3_DASHBOARD = ROOT / "web" / "v3_dashboard.json"                # V3-2
V3_RADIUS_SENSITIVITY = ROOT / "analysis" / "v3_radius_sensitivity.json"  # V3-0 T1
V4_FORMAL_CONSTRUCTION = ROOT / "analysis" / "v4_formal_test_construction.json"  # V4-1
V4_POLICY_TEST = ROOT / "analysis" / "v4_policy_test.json"  # V4-5
V4_INVESTOR_SHARE_CSV = ROOT / "data" / "investor_share.csv"  # V4-2
V4_JOBS_ACCESSIBILITY_CSV = ROOT / "data" / "jobs_accessibility.csv"  # V4-3
V4_OFSTED_CSV = ROOT / "data" / "ofsted_by_outcode.csv"  # V4-4
V4_YOUNG_SHARE_CSV = ROOT / "data" / "young_share_by_outcode.csv"  # V4-19
V4_STATION_DIST = ROOT / "data" / "outcode_station_distance.json"  # V2-4-lite
V4_SHORTLIST_V3 = ROOT / "analysis" / "v4_investment_shortlist_v3.json"  # V4-24
V4_STATION_PREMIUM = ROOT / "analysis" / "v4_station_premium_over_time.json"  # V4-18
V4_YOUNG_SHARE_JSON = ROOT / "analysis" / "v4_young_share_correlations.json"  # V4-19
V4_YOUNG_STATION = ROOT / "analysis" / "v4_young_station_interaction.json"  # V4-20
OUT = ROOT / "web" / "m5_data.json"

# Compress the payload by limiting repeat-sales to recent decade.
REPEAT_SALES_MIN_YEAR = 2010


def main():
    duckdb.sql("PRAGMA disable_progress_bar")
    t0 = time.time()

    print("Assembling V2-5 consolidated map data ...")

    # ----- residual surface (V5 default + V4 legacy for toggle) ----------------
    def _load_hex_surface(path, label):
        print(f"  loading {path.name} ({label}) ...")
        df = duckdb.sql(f"""
            SELECT h3, n, mean_residual, median_residual, mean_residual_pct,
                   median_residual_pct, lat, lng,
                   boundary_lat, boundary_lng
            FROM '{path}'
        """).df()
        hexes = []
        for _, row in df.iterrows():
            hexes.append({
                "h3": row["h3"],
                "n": int(row["n"]),
                "mean_residual": float(round(row["mean_residual"], 1)),
                "median_residual_pct": float(round(row["median_residual_pct"], 4)),
                "mean_residual_pct": float(round(row["mean_residual_pct"], 4)),
                "boundary": [[round(float(la), 5), round(float(ln), 5)]
                             for la, ln in zip(row["boundary_lat"],
                                               row["boundary_lng"])],
            })
        print(f"    {len(hexes)} hexes")
        return hexes

    residual_hexes = _load_hex_surface(RESIDUAL_SURFACE, "V5 default")
    residual_hexes_v2_legacy = (
        _load_hex_surface(RESIDUAL_SURFACE_V2_LEGACY, "V4 legacy")
        if RESIDUAL_SURFACE_V2_LEGACY.exists() else []
    )

    # ----- outcode centroids + per-outcode confidence (EPC match rate) -----
    print(f"  loading {CENTROIDS.name} + computing confidence layer ...")
    centroids = json.loads(CENTROIDS.read_text())["outcodes"]
    confidence = duckdb.sql(f"""
        SELECT outcode,
               count(*) AS n_txns,
               avg(CAST(has_epc AS DOUBLE)) AS epc_match_rate
        FROM '{M25_TXNS_EPC}'
        GROUP BY outcode
    """).df().set_index("outcode")
    # V4-26: load young_share + station_distance + quadrant classification
    young_share = {}
    if V4_YOUNG_SHARE_CSV.exists():
        with V4_YOUNG_SHARE_CSV.open() as f:
            for r in csv.DictReader(f):
                try:
                    young_share[r["outcode"]] = float(r["share_20_34"])
                except (KeyError, ValueError):
                    pass
    station_dist = {}
    if V4_STATION_DIST.exists():
        for oc, info in json.loads(V4_STATION_DIST.read_text())["outcodes"].items():
            if info.get("dist_km") is not None:
                station_dist[oc] = float(info["dist_km"])
    common = set(young_share) & set(station_dist)
    young_med = float(np.median([young_share[oc] for oc in common])) if common else 0.22
    dist_med = float(np.median([station_dist[oc] for oc in common])) if common else 2.0
    print(f"  V4-26 quadrant cuts: young_med={young_med:.3f}, dist_med={dist_med:.2f}km")

    outcodes_payload = {}
    for oc, c in centroids.items():
        rec = {
            "lat": round(c["lat"], 5),
            "lng": round(c["lng"], 5),
        }
        if oc in confidence.index:
            r = confidence.loc[oc]
            rec["n_txns"] = int(r["n_txns"])
            rec["epc_match_rate"] = float(round(r["epc_match_rate"], 4))
        # V4-26: surface young_share + quadrant in tooltip data
        if oc in young_share:
            rec["young_share_20_34"] = round(young_share[oc], 4)
        if oc in station_dist:
            rec["station_dist_km"] = round(station_dist[oc], 2)
        if oc in young_share and oc in station_dist:
            y, d = young_share[oc], station_dist[oc]
            if y > young_med and d <= dist_med:
                rec["quadrant"] = "Q1"
                rec["regime_flag"] = "RED"  # central young — WFH headwind
            elif y > young_med and d > dist_med:
                rec["quadrant"] = "Q2"
                rec["regime_flag"] = "AMBER"
            elif y <= young_med and d <= dist_med:
                rec["quadrant"] = "Q3"
                rec["regime_flag"] = "AMBER"
            else:
                rec["quadrant"] = "Q4"
                rec["regime_flag"] = "GREEN"  # outer family — WFH tailwind
        outcodes_payload[oc] = rec
    print(f"    {len(outcodes_payload)} outcodes")
    n_green = sum(1 for r in outcodes_payload.values() if r.get("regime_flag") == "GREEN")
    n_red = sum(1 for r in outcodes_payload.values() if r.get("regime_flag") == "RED")
    n_amber = sum(1 for r in outcodes_payload.values() if r.get("regime_flag") == "AMBER")
    print(f"    regime flags: GREEN={n_green}, AMBER={n_amber}, RED={n_red}")

    # ----- events / corridor -----
    print(f"  loading {EVENTS.name} ...")
    events_doc = json.loads(EVENTS.read_text())
    events_payload = []
    for ev in events_doc["events"]:
        events_payload.append({
            "id": ev["id"],
            "name": ev["name"],
            "kind": ev["kind"],
            "opening": ev["dates"]["opening"],
            "treated_outcodes": ev["treated_outcodes"],
            "treated_stations": [
                {
                    "name": s["name"],
                    "lat": round(s["lat"], 5),
                    "lng": round(s["lng"], 5),
                    "kind": s["kind"],
                }
                for s in ev["treated_stations"]
            ],
        })
    print(f"    {len(events_payload)} events")

    # ----- repeat-sales index (recent decade only, for payload budget) -----
    print(f"  loading {REPEAT_SALES.name} (>= {REPEAT_SALES_MIN_YEAR}) ...")
    rs = duckdb.sql(f"""
        SELECT outcode, year_observed, n_pairs,
               median_growth, mean_growth, p25_growth, p75_growth
        FROM '{REPEAT_SALES}'
        WHERE year_observed >= {REPEAT_SALES_MIN_YEAR}
        ORDER BY outcode, year_observed
    """).df()
    # Compact representation: per-outcode dict of [year, median_growth] pairs.
    repeat_sales_by_outcode = {}
    for outcode, grp in rs.groupby("outcode"):
        repeat_sales_by_outcode[outcode] = [
            [int(y), float(round(g, 4))]
            for y, g in zip(grp["year_observed"], grp["median_growth"])
        ]
    print(f"    {len(repeat_sales_by_outcode)} outcodes × ~{len(rs)//max(1,len(repeat_sales_by_outcode))} years")

    # ----- M25-wide repeat-sales index (time-series chart) -----
    m25_index = duckdb.sql(f"""
        SELECT year_observed, sum(n_pairs) AS n_pairs,
               -- weighted median proxy: mean of per-outcode medians weighted
               -- by n_pairs (true median across all pairs would need raw data)
               sum(median_growth * n_pairs) / sum(n_pairs) AS m25_growth
        FROM '{REPEAT_SALES}'
        WHERE year_observed >= {REPEAT_SALES_MIN_YEAR}
        GROUP BY year_observed
        ORDER BY year_observed
    """).df()
    m25_timeseries = [
        [int(y), float(round(g, 4)), int(n)]
        for y, g, n in zip(m25_index["year_observed"],
                           m25_index["m25_growth"],
                           m25_index["n_pairs"])
    ]
    print(f"    M25-wide index: {len(m25_timeseries)} years")

    # ----- journey-times (peak only, compact form) -----
    print(f"  loading {JOURNEY_TIMES.name} (peak only) ...")
    jt_doc = json.loads(JOURNEY_TIMES.read_text())
    journey_times_by_outcode = {}
    for oc, dests in jt_doc["outcodes"].items():
        journey_times_by_outcode[oc] = {
            d: (round(t["peak_min"], 1) if t.get("peak_min") is not None else None)
            for d, t in dests.items()
        }
    print(f"    {len(journey_times_by_outcode)} outcodes × {len(jt_doc['destinations'])} destinations")

    # ----- model + V2-3 verdict metadata (small, for the page's about panel) -----
    # V5-8: V5 is the canonical baseline. Prefer V5 placebo + per-event outputs
    # if they exist; fall back to V4 then V2 for backward compat.
    V5_MODEL_METRICS = ROOT / "analysis" / "v5_model_metrics.json"
    V5_PLACEBO = ROOT / "analysis" / "v5_placebo.json"
    V5_PLACEBO_PE = ROOT / "analysis" / "v5_placebo_per_event.json"
    V4_MODEL_METRICS = ROOT / "analysis" / "v4_model_metrics.json"
    V4_PLACEBO = ROOT / "analysis" / "v4_placebo.json"
    V4_PLACEBO_PE = ROOT / "analysis" / "v4_placebo_per_event.json"
    model_meta_path = (V5_MODEL_METRICS if V5_MODEL_METRICS.exists()
                       else V4_MODEL_METRICS if V4_MODEL_METRICS.exists()
                       else MODEL_METRICS)
    placebo_path = (V5_PLACEBO if V5_PLACEBO.exists()
                    else V4_PLACEBO if V4_PLACEBO.exists()
                    else PLACEBO)
    placebo_pe_path = (V5_PLACEBO_PE if V5_PLACEBO_PE.exists()
                       else V4_PLACEBO_PE if V4_PLACEBO_PE.exists()
                       else PLACEBO_PER_EVENT)
    print(f"  V2-3 verdict source: {model_meta_path.name} / "
          f"{placebo_path.name} / {placebo_pe_path.name}")
    model_meta = json.loads(model_meta_path.read_text())
    placebo = json.loads(placebo_path.read_text())
    placebo_pe = json.loads(placebo_pe_path.read_text())
    temporal = json.loads(TEMPORAL.read_text())  # temporal not yet refit on V4

    # V3 additions (if built)
    v3_formal = (json.loads(V3_FORMAL_TEST.read_text())
                 if V3_FORMAL_TEST.exists() else None)
    v3_radius = (json.loads(V3_RADIUS_SENSITIVITY.read_text())
                 if V3_RADIUS_SENSITIVITY.exists() else None)

    verdict = {
        "tool_positioning": "screen-and-flag",
        "per_fold_median_ape": model_meta["summary"]["median_ape_median"],
        "placebo_pooled": {
            "treated_mean_residual":
                placebo["treated_corridor"]["mean_residual"],
            "placebo_mean_residual":
                placebo["placebo_corridor"]["mean_residual"],
            "ci_95": placebo["placebo_corridor"]["mean_residual_ci_95"],
            "overall_pass": placebo["pass_condition"]["overall_pass"],
        },
        "placebo_per_event": {
            "n_events": placebo_pe["meta_summary"]["n_events"],
            "n_pass_overall": placebo_pe["meta_summary"]["n_pass_overall"],
            "n_pass_without_caveat":
                placebo_pe["meta_summary"]["n_pass_without_sample_caveat"],
            "n_failed_direction":
                placebo_pe["meta_summary"]["n_failed_direction"],
        },
        "temporal_backtest": {
            "spearman_rho": temporal["correlation"]["spearman_rho"],
            "permutation_p": temporal["correlation"]["permutation_p_one_sided"],
            "passes": temporal["pass_condition"]["overall_pass"],
        },
        "v3_formal_test": (None if v3_formal is None else {
            "events_analysed": v3_formal["events_analysed"],
            "events_passing": v3_formal["events_passing"],
            "n_events_required": v3_formal["test_specification"]["n_events_required"],
            "median_step_pct": v3_formal["median_step_pct_across_events"],
            "overall_pass": v3_formal["overall_pass"],
            "preregistered": True,
        }),
        "v3_radius_sensitivity": (None if v3_radius is None else {
            "bandwidth_stable": v3_radius["bandwidth_stable"],
            "max_swing_from_1km_pct": v3_radius["max_swing_from_1km_pct"],
            "per_radius_summary": {
                k: {"treated_mean": r["treated_mean_residual"]}
                for k, r in v3_radius["per_radius"].items()
            },
        }),
    }

    # V4-1: construction-anchor formal test
    v4_construction = (json.loads(V4_FORMAL_CONSTRUCTION.read_text())
                       if V4_FORMAL_CONSTRUCTION.exists() else None)
    if v4_construction:
        verdict["v4_formal_test_construction"] = {
            "events_analysed": v4_construction["events_analysed"],
            "events_passing": v4_construction["events_passing"],
            "n_events_required": v4_construction["test_specification"]["n_events_required"],
            "median_step_pct": v4_construction["median_step_pct_across_events"],
            "overall_pass": v4_construction["overall_pass"],
            "anchor": "construction_visible",
            "per_event_step_pct": [
                {"id": e["id"], "step_pct": e.get("median_step_magnitude_pct"),
                 "n_significant": e.get("n_treated_outcodes_individually_significant", 0)}
                for e in v4_construction["per_event"]
            ],
        }

    # V4-5: policy test (the tradeable finding)
    v4_policy = (json.loads(V4_POLICY_TEST.read_text())
                 if V4_POLICY_TEST.exists() else None)
    if v4_policy:
        verdict["v4_policy_test"] = {
            "policies_analysed": v4_policy["policies_analysed"],
            "policies_significant": v4_policy["policies_significant_p_lt_005"],
            "significant_policies": [
                {"id": r["id"], "name": r["name"],
                 "effective_date": r["effective_date"],
                 "step_pct": r.get("step_magnitude_treated_minus_control_pct")
                            or r.get("step_magnitude_high_minus_low_pct"),
                 "p_value": r["permutation_p_value"]}
                for r in v4_policy["per_policy"]
                if r["permutation_p_value"] < 0.05
            ],
        }

    # V4-18/19/20: post-merge honest-signal findings (compact)
    post_merge = {}
    if V4_STATION_PREMIUM.exists():
        sp = json.loads(V4_STATION_PREMIUM.read_text())
        post_merge["station_premium_regime"] = {
            "pre_covid_slope_pct_per_yr": (sp.get("regression_pre_covid_2005_2019") or {}).get("slope"),
            "post_covid_slope_pct_per_yr": (sp.get("regression_post_covid_2020_2026") or {}).get("slope"),
            "peak_year": (sp.get("premium_summary") or {}).get("peak_year"),
            "peak_premium_pct": (sp.get("premium_summary") or {}).get("peak_premium_pct"),
            "latest_premium_pct": (sp.get("premium_summary") or {}).get("latest_premium_pct"),
        }
    if V4_YOUNG_SHARE_JSON.exists():
        ys = json.loads(V4_YOUNG_SHARE_JSON.read_text())
        sale_corr = (ys.get("correlations") or {}).get("young_share_vs_sale_growth") or {}
        post_merge["young_share_vs_sale_growth"] = {
            "spearman_rho": sale_corr.get("spearman_rho"),
            "p_value": sale_corr.get("p_value"),
            "n": sale_corr.get("n"),
        }
    if V4_YOUNG_STATION.exists():
        ys2 = json.loads(V4_YOUNG_STATION.read_text())
        pre_perm = ys2.get("pre_covid_q4_minus_q1_permutation") or {}
        post_perm = ys2.get("post_covid_q4_minus_q1_permutation") or {}
        post_merge["q4_minus_q1_gap"] = {
            "pre_covid_pct": pre_perm.get("observed_pct"),
            "pre_covid_p": pre_perm.get("p_value"),
            "post_covid_pct": post_perm.get("observed_pct"),
            "post_covid_p": post_perm.get("p_value"),
        }
    if post_merge:
        verdict["post_merge_findings"] = post_merge

    # V4-24: regime-aware investment shortlist v3 (compact)
    if V4_SHORTLIST_V3.exists():
        sl3 = json.loads(V4_SHORTLIST_V3.read_text())
        v2_enriched = sl3.get("v2_shortlist_with_regime_context", [])
        n_red = sum(1 for r in v2_enriched if r.get("regime_flag") == "RED")
        n_amber = sum(1 for r in v2_enriched if r.get("regime_flag") == "AMBER")
        n_green = sum(1 for r in v2_enriched if r.get("regime_flag") == "GREEN")
        verdict["v4_shortlist_v3"] = {
            "n_total": len(v2_enriched),
            "n_green": n_green,
            "n_amber": n_amber,
            "n_red": n_red,
            "top5_by_v3_score": [
                {"outcode": r["outcode"],
                 "v3_score": round(r.get("v3_regime_adjusted_score", 0), 1),
                 "v2_score": round(float(r.get("refined_leverage_score", 0)), 1),
                 "regime_flag": r.get("regime_flag"),
                 "quadrant": r.get("quadrant")}
                for r in v2_enriched[:5]
            ],
            "regime_aligned_bull_list_top5": [
                {"outcode": p["outcode"],
                 "post_covid_growth_pct": round(p.get("post_covid_real_growth_pct", 0), 1),
                 "young_share_pct": round(p["young_share"] * 100, 1)}
                for p in sl3.get("regime_aligned_bull_list_top15", [])[:5]
            ],
        }

    # ----- CPI (V3-0 T4) — full monthly series, aggregated to YEAR for the UI ----
    print(f"  loading {CPI_CSV.name} (aggregating to year) ...")
    cpi_yearly = {}
    with CPI_CSV.open() as f:
        for row in csv.DictReader(f):
            y = int(row["year_month"][:4])
            v = float(row["cpi_index_2015"])
            cpi_yearly.setdefault(y, []).append(v)
    cpi_payload = {}
    for y, vs in cpi_yearly.items():
        cpi_payload[str(y)] = round(sum(vs) / len(vs), 2)
    # YoY growth per year
    cpi_yoy = {}
    years_sorted = sorted(int(y) for y in cpi_payload)
    for i, y in enumerate(years_sorted):
        if i == 0:
            cpi_yoy[str(y)] = None
        else:
            prev = cpi_payload[str(years_sorted[i - 1])]
            cur = cpi_payload[str(y)]
            cpi_yoy[str(y)] = round((cur / prev - 1) * 100, 2)
    print(f"    CPI: {len(cpi_payload)} years")

    # ----- outcode polygons (V3-0 T3) ---------------------------------------------
    print(f"  loading {OUTCODE_POLYGONS.name} ...")
    polygons_doc = json.loads(OUTCODE_POLYGONS.read_text())
    # Pre-keyed by outcode for fast JS lookup. Coordinates are already rounded.
    polygons_by_outcode = {}
    for feat in polygons_doc["features"]:
        oc = feat["properties"]["outcode"]
        polygons_by_outcode[oc] = feat["geometry"]
    print(f"    {len(polygons_by_outcode)} outcode polygons")

    # ----- V3-2 dashboard (eyeball panels per event) ------------------------------
    v3_dashboard = (json.loads(V3_DASHBOARD.read_text())
                    if V3_DASHBOARD.exists() else None)
    if v3_dashboard is not None:
        print(f"  v3_dashboard: {v3_dashboard['n_panels']} panels")

    # ----- V4 per-outcode enrichments (investor share, accessibility, Ofsted) ----
    import csv as _csv
    v4_investor = {}  # {outcode: {year: share}}
    if V4_INVESTOR_SHARE_CSV.exists():
        with V4_INVESTOR_SHARE_CSV.open() as f:
            for r in _csv.DictReader(f):
                v4_investor.setdefault(r["outcode"], {})[r["year"]] = float(r["investor_share_pct"])
        print(f"  v4 investor_share: {len(v4_investor)} outcodes")

    v4_accessibility = {}  # {outcode: score}
    if V4_JOBS_ACCESSIBILITY_CSV.exists():
        with V4_JOBS_ACCESSIBILITY_CSV.open() as f:
            for r in _csv.DictReader(f):
                v4_accessibility[r["outcode"]] = {
                    "score": float(r["accessibility_score"]),
                    "rank": int(r["rank_in_m25"]),
                    "best_destination": r["best_destination"],
                    "best_destination_minutes": float(r["best_destination_minutes"]),
                }
        print(f"  v4 jobs_accessibility: {len(v4_accessibility)} outcodes")

    v4_ofsted = {}  # {outcode: mean_quality + counts}
    if V4_OFSTED_CSV.exists():
        with V4_OFSTED_CSV.open() as f:
            for r in _csv.DictReader(f):
                v4_ofsted[r["outcode"]] = {
                    "mean_quality_score": float(r["mean_quality_score"]),
                    "n_schools": int(r["n_schools_total"]),
                    "pct_outstanding": float(r["pct_outstanding"]),
                    "pct_good_plus": float(r["pct_good_plus"]),
                }
        print(f"  v4 ofsted: {len(v4_ofsted)} outcodes")

    # Merge V4 enrichments into per-outcode payload
    for oc, rec in outcodes_payload.items():
        if oc in v4_investor:
            # Last 3 years' mean as a stable signal
            yrs = sorted(v4_investor[oc].keys())[-3:]
            if yrs:
                rec["investor_share_recent"] = round(
                    sum(v4_investor[oc][y] for y in yrs) / len(yrs), 1)
        if oc in v4_accessibility:
            rec["jobs_accessibility"] = v4_accessibility[oc]
        if oc in v4_ofsted:
            rec["ofsted"] = v4_ofsted[oc]

    # ----- assemble payload -----
    payload = {
        "schema_version": 3,  # V4-12.1c: V4 residual baseline + V2 legacy alongside
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "meta": {
            "title": "London infrastructure-driven mispricing (V4)",
            "subtitle": "V4 canonical baseline (V2 legacy available via toggle)",
            "h3_resolution": 8,
            "baseline_model": ("V5" if RESIDUAL_SURFACE.name.startswith("v5")
                               else "V4" if RESIDUAL_SURFACE.name.startswith("v4")
                               else "V2"),
            "verdict": verdict,
        },
        "residual_hexes": residual_hexes,
        "residual_hexes_v2_legacy": residual_hexes_v2_legacy,
        "outcodes": outcodes_payload,
        "outcode_polygons": polygons_by_outcode,   # V3-0 T3
        "cpi": {                                   # V3-0 T4
            "index_2015": cpi_payload,
            "yoy_growth_pct": cpi_yoy,
        },
        "events": events_payload,
        "repeat_sales": {
            "by_outcode": repeat_sales_by_outcode,
            "m25_timeseries": m25_timeseries,
            "min_year": REPEAT_SALES_MIN_YEAR,
        },
        "journey_times_peak": journey_times_by_outcode,
        "v3_formal_test_per_event": (
            None if v3_formal is None else [
                {
                    "id": e["id"],
                    "median_step_pct": e.get("median_step_magnitude_pct"),
                    "n_outcodes_significant": e.get("n_treated_outcodes_individually_significant", 0),
                    "n_outcodes_total": e.get("n_treated_outcodes_pt_pass", 0),
                    "event_passes": e.get("event_passes", False),
                }
                for e in v3_formal["per_event"]
            ]
        ),
        "v3_dashboard": v3_dashboard,
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, separators=(",", ":")) + "\n")
    size_kb = OUT.stat().st_size / 1024
    print(f"\nWrote {OUT.relative_to(ROOT)} — {size_kb:.0f} KB "
          f"(budget: ~5,000 KB)  ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
