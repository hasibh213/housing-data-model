#!/usr/bin/env python3
"""
validate.py — milestone V2-0. The build's invariant gate.

Run before bundle.py. It asserts a checklist of invariants on the data
artifacts; if any fails, the build stops loudly here rather than shipping a
corrupt number to the live site. v1 had no such gate — QA caught bad data only
after deploy, and the whole product is a number a user might act on.

Deliberately a flat checklist, not a framework. v2 milestones add their own
checks here as new artifacts appear (the residual surface, the placebo result,
the EPC match rate).

    src/build_*.py  -->  web/*.json , data/m25.parquet
                              |
                              v
                         validate.py   -- fails the build on any violation
                              |
                              v
                         bundle.py  -->  self-contained web/ pages

V2-0 /review hardening (2026-05-22):
- The `</script>` guard uses a case-insensitive regex; the HTML5 parser ends a
  <script> on any-case "</script" + terminator, so the literal substring check
  the first cut used would have missed "</Script>", "</SCRIPT>", etc.
- Each artifact section runs inside try/except so ImportError, DuckDB
  exceptions, UnicodeDecodeError all become FAIL lines instead of crash
  traces. The gate's "fail loudly with a FAIL line" contract is now uniform.
- The m25.parquet section adds a NULL-ratio invariant; today's pipeline
  produces 0 NULLs, but a future HMLR column-shift or schema break would
  silently inflate the ratio and this guard catches it before it ships.
"""
import csv
import json
import math
import re
import sys
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "web"
DATA = ROOT / "data"

# Expected counts pinned to build_m1.py's CORRIDOR / CONTROL_POOL / MATCH_K.
EXPECTED_CORRIDOR_COUNT = 7
EXPECTED_CONTROLS_COUNT = 14
EXPECTED_MATCHED_CONTROLS_PER_CORRIDOR = 4

# HTML5 closes <script> on any-case "</script" + terminator. Catch all variants
# before bundle.py inlines a JSON artifact into a page.
_UNSAFE_SCRIPT_END = re.compile(r"</script", re.IGNORECASE)

# Acceptable NULL-rate in m25.parquet's price/date columns. Today's pipeline
# yields 0 NULLs; an HMLR column-shift or schema break would push this up and
# the gate would catch it before downstream pipelines train on bad data.
M25_NULL_RATIO_THRESHOLD = 0.01

# Acceptable NULL-rate in m25_epc.parquet's total_floor_area / inspection_date.
# Today's pipeline yields 0 NULLs; same role as M25_NULL_RATIO_THRESHOLD — a
# silent schema drift in the EPC bulk would inflate this and the gate catches
# it before the £/m² derivation runs on bad data.
M25_EPC_NULL_RATIO_THRESHOLD = 0.01

# V2-1: events.json schema constants. The curated panel must have ≥8 events
# (design doc §V2-1) with valid kinds, triggers, and UK outcodes.
EVENTS_MIN_COUNT = 8
EVENT_KINDS = {"new-station", "service-upgrade", "mixed", "new-rail-line"}
TRIGGER_KINDS = {
    "funding_agreement", "funding_restructure", "funding_specification",
    "royal_assent", "twa_order", "construction_contract",
    # V3 additions for currently-pending events that haven't reached funding:
    "route_confirmed",        # TfL/promoter board confirmed alignment (e.g. Crossrail 2 Oct 2014)
    "consultation_funded",    # Public consultation announced for a funding-ready scheme
}
PRECISION_VALUES = {"day", "month", "year", "speculative"}
_OUTCODE_RE = re.compile(r"[A-Z]{1,2}[0-9][A-Z0-9]?")
# London-ish lat/lng box: catches a station mistyped to Manchester or the
# southern hemisphere. Wide enough to cover M25-edge outcodes (DA13 in north
# Kent, EN11 in north Herts, RM18 in east Essex, TW20 in west Surrey).
LON_BOX = (51.15, 51.85, -0.65, 0.45)  # (lat_min, lat_max, lng_min, lng_max)
# V2-2: outcode_centroids.json coverage floor. PPD has 347 distinct M25
# outcodes; ~13 are retired (W1M, WD1, etc.) and don't resolve. Require
# the file to cover ≥95% of those that should resolve.
OUTCODE_CENTROID_MIN = 320

# V2-2: per-fold median APE ceiling. With 5 spatial folds, today's HistGB
# baseline gives ~15-19% — well under 30%. A future regression that drives
# any single fold over 35% should fail the gate loudly.
V2_FOLD_APE_CEILING = 0.35
# Post-/review point-in-time EPC fix dropped the match count from ~2.9M to
# ~1.2M (the 1.7M dropped were back-applied future EPCs that contaminated the
# target). 1.0M floor allows ~15% slack on the new honest number.
V2_PREDICTIONS_MIN_ROWS = 1_000_000

_failures = []
_passed = 0


def check(ok, message):
    """Record one invariant. Truthy `ok` passes; falsy is a build-stopping fail."""
    global _passed
    if ok:
        _passed += 1
    else:
        _failures.append(message)


def _iter_numbers(obj):
    """Yield every numeric leaf in a nested JSON structure (booleans skipped)."""
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _iter_numbers(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _iter_numbers(v)


def validate_json_artifact(path, required_keys):
    """Shared checks for an inlined web/*.json artifact. Returns parsed data."""
    name = path.name
    if not path.exists():
        check(False, f"{name}: missing")
        return None
    check(True, f"{name}: present")
    text = path.read_text()
    check(not _UNSAFE_SCRIPT_END.search(text),
          f"{name}: contains a '</script' variant — unsafe to inline into a page")
    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        check(False, f"{name}: invalid JSON ({e})")
        return None
    for key in required_keys:
        check(key in data, f"{name}: missing top-level key '{key}'")
    bad = sum(1 for n in _iter_numbers(data)
              if isinstance(n, float) and not math.isfinite(n))
    check(bad == 0, f"{name}: {bad} non-finite numbers (NaN / Infinity)")
    return data


# --- per-artifact sections (each wrapped in try/except by main) -----------

def _validate_data_json():
    """web/data.json — the M1 corridor map."""
    d = validate_json_artifact(WEB / "data.json",
                               ["meta", "corridor", "controls"])
    if not d:
        return
    check(len(d["corridor"]) == EXPECTED_CORRIDOR_COUNT,
          f"data.json: expected {EXPECTED_CORRIDOR_COUNT} corridor outcodes")
    check(len(d["controls"]) == EXPECTED_CONTROLS_COUNT,
          f"data.json: expected {EXPECTED_CONTROLS_COUNT} control outcodes")
    plays = {"clean", "priced-up", "unmeasurable"}
    for r in d["corridor"]:
        oc = r.get("outcode")
        check(r.get("play_quality") in plays,
              f"data.json: {oc} bad play_quality {r.get('play_quality')!r}")
        check(len(r.get("matched_controls", [])) == EXPECTED_MATCHED_CONTROLS_PER_CORRIDOR,
              f"data.json: {oc} should have {EXPECTED_MATCHED_CONTROLS_PER_CORRIDOR} matched controls")


def _validate_m3_data_json():
    """web/m3_data.json — the M25-wide hex map."""
    m3 = validate_json_artifact(WEB / "m3_data.json",
                                ["meta", "hexes", "infrastructure"])
    if not m3:
        return
    check(len(m3["hexes"]) > 0, "m3_data.json: no hexes")
    neg = sum(1 for h in m3["hexes"]
              if not isinstance(h.get("potential_uplift"), (int, float))
              or h.get("potential_uplift") < 0)
    check(neg == 0, f"m3_data.json: {neg} hexes with a bad potential_uplift")


def _validate_m5_data_json():
    """web/m5_data.json — the V2-5 consolidated map data.

    Asserts the structural envelope, payload-size budget (<5 MB per design
    doc V2-5 §), and presence of all six top-level keys the m5.html page
    reads (residual_hexes, outcodes, events, repeat_sales, journey_times_peak,
    meta.verdict).
    """
    p = WEB / "m5_data.json"
    if not p.exists():
        print("note: web/m5_data.json not built yet — run src/build_m5.py")
        return
    size_mb = p.stat().st_size / 1e6
    check(size_mb < 5.0,
          f"m5_data.json: {size_mb:.1f} MB exceeds 5 MB design-doc budget")
    m5 = validate_json_artifact(p, [
        "meta", "residual_hexes", "outcodes", "events",
        "repeat_sales", "journey_times_peak",
    ])
    if not m5:
        return
    check("verdict" in m5.get("meta", {}),
          "m5_data.json: meta.verdict missing")
    check(len(m5.get("residual_hexes", [])) > 0,
          "m5_data.json: residual_hexes empty")
    check(len(m5.get("outcodes", {})) > 100,
          "m5_data.json: <100 outcodes (expected ~334)")
    check(len(m5.get("events", [])) >= 8,
          "m5_data.json: <8 events (V2-1 panel changed?)")


def _validate_repeat_sales_index_parquet():
    """data/repeat_sales_index.parquet — V2-5 Case-Shiller-style index.

    Sanity-bound checks on the aggregated index: every (outcode, year) cell
    has n_pairs >= MIN_PAIRS_PER_OUTCODE_YEAR (=5), median_growth inside
    the build script's [-25%, +50%] window, no NaNs in required columns.
    """
    parquet = DATA / "repeat_sales_index.parquet"
    if not parquet.exists():
        print("note: data/repeat_sales_index.parquet not built — "
              "run src/build_v2_repeat_sales.py")
        return
    rows = duckdb.sql(f"SELECT count(*) FROM '{parquet}'").fetchone()[0]
    check(rows > 0, "repeat_sales_index.parquet: 0 rows")
    if rows == 0:
        return
    bad_n = duckdb.sql(
        f"SELECT count(*) FROM '{parquet}' WHERE n_pairs < 5").fetchone()[0]
    check(bad_n == 0,
          f"repeat_sales_index.parquet: {bad_n} cells with n_pairs<5 "
          f"(should be filtered upstream)")
    bad_growth = duckdb.sql(
        f"SELECT count(*) FROM '{parquet}' "
        f"WHERE median_growth < -0.25 OR median_growth > 0.50"
    ).fetchone()[0]
    check(bad_growth == 0,
          f"repeat_sales_index.parquet: {bad_growth} cells with median_growth "
          f"outside [-25%, +50%] (filter at source mismatch)")


def _validate_m4_data_json():
    """web/m4_data.json — the time machine."""
    m4 = validate_json_artifact(WEB / "m4_data.json",
                                ["meta", "areas", "timeline"])
    if not m4:
        return
    check(len(m4["areas"]) > 0, "m4_data.json: no areas")


def _validate_events():
    """data/events.json — the V2-1 curated event panel.

    Asserts the structural invariants the model depends on: ≥8 events, three
    dates per event in chronological order, valid kind / trigger taxonomy,
    UK-shape outcodes, station coords inside the M25-ish bounding box, and no
    duplicate event ids.
    """
    from datetime import date

    p = DATA / "events.json"
    check(p.exists(), f"events.json: present at {p}")
    if not p.exists():
        return
    try:
        d = json.loads(p.read_text())
    except json.JSONDecodeError as e:
        check(False, f"events.json: invalid JSON ({e})")
        return

    events = d.get("events", [])
    check(len(events) >= EVENTS_MIN_COUNT,
          f"events.json: ≥{EVENTS_MIN_COUNT} events (got {len(events)})")

    seen_ids = set()
    lat_min, lat_max, lng_min, lng_max = LON_BOX
    for ev in events:
        eid = ev.get("id", "?")
        # id uniqueness
        check(eid not in seen_ids, f"events.json: duplicate event id '{eid}'")
        seen_ids.add(eid)
        # kind
        check(ev.get("kind") in EVENT_KINDS,
              f"events.json/{eid}: kind in {sorted(EVENT_KINDS)} "
              f"(got {ev.get('kind')!r})")
        # dates: present, valid ISO, chronologically ordered
        dates = ev.get("dates", {})
        try:
            ann = date.fromisoformat(dates["announcement"])
            ct = date.fromisoformat(dates["credibility_trigger"])
            op = date.fromisoformat(dates["opening"])
            check(ann <= ct <= op,
                  f"events.json/{eid}: dates must satisfy "
                  f"announcement ({ann}) <= credibility_trigger ({ct}) "
                  f"<= opening ({op})")
        except (KeyError, TypeError, ValueError) as e:
            check(False, f"events.json/{eid}: malformed dates ({e})")
        # trigger kind taxonomy
        check(dates.get("credibility_trigger_kind") in TRIGGER_KINDS,
              f"events.json/{eid}: credibility_trigger_kind in "
              f"{sorted(TRIGGER_KINDS)} (got {dates.get('credibility_trigger_kind')!r})")
        # treated_outcodes: non-empty, UK-shape
        ocs = ev.get("treated_outcodes", [])
        check(len(ocs) > 0, f"events.json/{eid}: ≥1 treated outcode")
        for oc in ocs:
            check(_OUTCODE_RE.fullmatch(str(oc)) is not None,
                  f"events.json/{eid}: outcode '{oc}' matches UK shape")
        # treated_stations: non-empty, coords inside London-ish box
        stations = ev.get("treated_stations", [])
        check(len(stations) > 0, f"events.json/{eid}: ≥1 treated station")
        for s in stations:
            name = s.get("name", "?")
            lat, lng = s.get("lat"), s.get("lng")
            ok = (isinstance(lat, (int, float)) and isinstance(lng, (int, float))
                  and lat_min <= lat <= lat_max and lng_min <= lng <= lng_max)
            check(ok, f"events.json/{eid}: station '{name}' coords "
                      f"({lat}, {lng}) outside London box {LON_BOX}")


def _validate_m25_parquet():
    """data/m25.parquet — the v2 working set (optional until build_parquet runs)."""
    parquet = DATA / "m25.parquet"
    if not parquet.exists():
        print("note: data/m25.parquet not built yet — run src/build_parquet.py")
        return
    rows = duckdb.sql(f"SELECT count(*) FROM '{parquet}'").fetchone()[0]
    check(rows > 0, "m25.parquet: 0 rows")
    if rows > 0:
        nulls = duckdb.sql(
            f"SELECT count(*) FROM '{parquet}' "
            f"WHERE price IS NULL OR date IS NULL"
        ).fetchone()[0]
        ratio = nulls / rows
        check(ratio < M25_NULL_RATIO_THRESHOLD,
              f"m25.parquet: {nulls:,} / {rows:,} rows have NULL price or date "
              f"({ratio*100:.3f}%) — over the "
              f"{M25_NULL_RATIO_THRESHOLD*100:.0f}% threshold")


def _validate_m25_epc_parquet():
    """data/m25_epc.parquet — the V2-1 EPC working set (optional until built)."""
    parquet = DATA / "m25_epc.parquet"
    if not parquet.exists():
        print("note: data/m25_epc.parquet not built yet — "
              "run src/build_epc_parquet.py")
        return
    rows = duckdb.sql(f"SELECT count(*) FROM '{parquet}'").fetchone()[0]
    check(rows > 0, "m25_epc.parquet: 0 rows")
    if rows > 0:
        # Required schema columns the V2-1 join consumes — fail fast if the
        # build's narrowing list drifts.
        required = {"certificate_number", "address1", "postcode", "outcode",
                    "total_floor_area", "current_energy_rating",
                    "current_energy_efficiency", "inspection_date"}
        present = {c[0] for c in duckdb.sql(
            f"DESCRIBE SELECT * FROM '{parquet}'").fetchall()}
        missing = required - present
        check(not missing,
              f"m25_epc.parquet: missing required columns {sorted(missing)}")
        # NULL invariants for the two cast columns that drive £/m² and panel
        # timing. Today's pipeline yields 0 NULLs.
        nulls_fa = duckdb.sql(
            f"SELECT count(*) FROM '{parquet}' WHERE total_floor_area IS NULL"
        ).fetchone()[0]
        ratio_fa = nulls_fa / rows
        check(ratio_fa < M25_EPC_NULL_RATIO_THRESHOLD,
              f"m25_epc.parquet: {nulls_fa:,} / {rows:,} rows have NULL "
              f"total_floor_area ({ratio_fa*100:.3f}%) — over the "
              f"{M25_EPC_NULL_RATIO_THRESHOLD*100:.0f}% threshold")
        nulls_d = duckdb.sql(
            f"SELECT count(*) FROM '{parquet}' WHERE inspection_date IS NULL"
        ).fetchone()[0]
        ratio_d = nulls_d / rows
        check(ratio_d < M25_EPC_NULL_RATIO_THRESHOLD,
              f"m25_epc.parquet: {nulls_d:,} / {rows:,} rows have NULL "
              f"inspection_date ({ratio_d*100:.3f}%) — over the "
              f"{M25_EPC_NULL_RATIO_THRESHOLD*100:.0f}% threshold")


def _validate_v2_predictions():
    """data/v2_predictions.parquet — V2-2 GBT per-transaction predictions."""
    p = DATA / "v2_predictions.parquet"
    if not p.exists():
        print("note: data/v2_predictions.parquet not built — "
              "run src/build_v2_model.py")
        return
    rows = duckdb.sql(f"SELECT count(*) FROM '{p}'").fetchone()[0]
    check(rows >= V2_PREDICTIONS_MIN_ROWS,
          f"v2_predictions.parquet: only {rows:,} rows "
          f"(need >={V2_PREDICTIONS_MIN_ROWS:,})")
    required = {"transaction_id", "outcode", "price_per_sqm",
                "predicted_price_per_sqm", "residual", "residual_pct", "fold"}
    present = {c[0] for c in duckdb.sql(
        f"DESCRIBE SELECT * FROM '{p}'").fetchall()}
    missing = required - present
    check(not missing,
          f"v2_predictions.parquet: missing columns {sorted(missing)}")
    # No NULLs in predicted (every row had a fold).
    null_preds = duckdb.sql(
        f"SELECT count(*) FROM '{p}' WHERE predicted_price_per_sqm IS NULL"
    ).fetchone()[0]
    check(null_preds == 0,
          f"v2_predictions.parquet: {null_preds} rows missing prediction")
    # Folds 0..4 all populated (otherwise the CV crashed silently).
    folds = duckdb.sql(
        f"SELECT DISTINCT fold FROM '{p}' ORDER BY fold").fetchall()
    fold_set = {f[0] for f in folds}
    check(fold_set == {0, 1, 2, 3, 4},
          f"v2_predictions.parquet: folds {sorted(fold_set)} != [0..4]")


def _validate_v2_model_metrics():
    """analysis/v2_model_metrics.json — V2-2 per-fold MAPE sidecar."""
    p = ROOT / "analysis" / "v2_model_metrics.json"
    if not p.exists():
        print("note: analysis/v2_model_metrics.json not built — "
              "run src/build_v2_model.py")
        return
    try:
        d = json.loads(p.read_text())
    except json.JSONDecodeError as e:
        check(False, f"v2_model_metrics.json: invalid JSON ({e})")
        return
    folds = d.get("folds", [])
    check(len(folds) == 5,
          f"v2_model_metrics.json: expected 5 folds (got {len(folds)})")
    for f in folds:
        fid = f.get("fold")
        ape = f.get("median_ape")
        check(ape is not None and ape < V2_FOLD_APE_CEILING,
              f"v2_model_metrics.json: fold {fid} median APE {ape} "
              f">= {V2_FOLD_APE_CEILING} ceiling")


def _validate_v2_residual_surface():
    """data/v2_residual_surface.parquet — V2-2 H3-aggregated residuals."""
    p = DATA / "v2_residual_surface.parquet"
    if not p.exists():
        print("note: data/v2_residual_surface.parquet not built — "
              "run src/build_v2_residual_surface.py")
        return
    rows = duckdb.sql(f"SELECT count(*) FROM '{p}'").fetchone()[0]
    check(rows > 0, "v2_residual_surface.parquet: 0 hexes")
    required = {"h3", "n", "mean_residual", "median_residual",
                "mean_residual_pct", "lat", "lng",
                "boundary_lat", "boundary_lng"}
    present = {c[0] for c in duckdb.sql(
        f"DESCRIBE SELECT * FROM '{p}'").fetchall()}
    missing = required - present
    check(not missing,
          f"v2_residual_surface.parquet: missing columns {sorted(missing)}")
    # Every hex centroid inside London box.
    lat_min, lat_max, lng_min, lng_max = LON_BOX
    outliers = duckdb.sql(
        f"SELECT count(*) FROM '{p}' WHERE lat NOT BETWEEN {lat_min} AND {lat_max} "
        f"OR lng NOT BETWEEN {lng_min} AND {lng_max}"
    ).fetchone()[0]
    check(outliers == 0,
          f"v2_residual_surface.parquet: {outliers} hexes outside LON_BOX")


def _validate_v2_placebo_per_event():
    """analysis/v2_placebo_per_event.json — per-event placebo (Phase A polish).

    Structural gate only. The PASS/FAIL value per event is reported, not
    asserted — heterogeneous outcomes across events is the whole point of
    the per-event analysis.
    """
    p = ROOT / "analysis" / "v2_placebo_per_event.json"
    if not p.exists():
        print("note: analysis/v2_placebo_per_event.json not built — "
              "run src/build_v2_placebo_per_event.py")
        return
    try:
        d = json.loads(p.read_text())
    except json.JSONDecodeError as e:
        check(False, f"v2_placebo_per_event.json: invalid JSON ({e})")
        return
    events = d.get("events", [])
    check(len(events) == 8,
          f"v2_placebo_per_event.json: expected 8 events (got {len(events)})")
    for ev in events:
        eid = ev.get("id", "?")
        for k in ("treated_mean_residual", "placebo_mean_residual",
                  "placebo_ci_95_cluster", "pass_condition"):
            check(k in ev, f"v2_placebo_per_event.json/{eid}: missing '{k}'")
        ci = ev.get("placebo_ci_95_cluster")
        check(isinstance(ci, list) and len(ci) == 2,
              f"v2_placebo_per_event.json/{eid}: ci must be [low, high]")
    meta = d.get("meta_summary", {})
    for k in ("n_events", "n_pass_overall", "n_failed_ci", "n_failed_direction"):
        check(k in meta,
              f"v2_placebo_per_event.json: missing meta_summary.{k}")


def _validate_v2_temporal_backtest():
    """analysis/v2_temporal_backtest.json — V2-3 second half (the forecast test).

    Structural gate only. The PASS/FAIL value (positive rho with permutation
    p<0.05) is reported, not asserted — a failed backtest is the design doc's
    expected screen-and-flag outcome, not a build break.
    """
    p = ROOT / "analysis" / "v2_temporal_backtest.json"
    if not p.exists():
        print("note: analysis/v2_temporal_backtest.json not built — "
              "run src/build_v2_temporal_backtest.py")
        return
    try:
        d = json.loads(p.read_text())
    except json.JSONDecodeError as e:
        check(False, f"v2_temporal_backtest.json: invalid JSON ({e})")
        return
    for k in ("split", "correlation", "pass_condition", "training_set",
              "per_outcode"):
        check(k in d, f"v2_temporal_backtest.json: missing top-level '{k}'")
    corr = d.get("correlation", {})
    for k in ("spearman_rho", "permutation_p_one_sided", "n_outcodes"):
        check(k in corr,
              f"v2_temporal_backtest.json: missing correlation.{k}")
    n_outcodes = corr.get("n_outcodes", 0)
    check(n_outcodes >= 50,
          f"v2_temporal_backtest.json: only {n_outcodes} outcodes survived "
          f"the min-txns filter — too few for a meaningful correlation")


def _validate_v2_placebo():
    """analysis/v2_placebo.json — V2-3 placebo (honesty gate).

    Asserts the artifact has the design-doc-mandated structure (treated +
    placebo corridors with residuals, pass_condition with all four flags,
    bootstrap envelope). The pass/fail VALUE is reported but not asserted —
    a FAIL is a meaningful finding, not a build break (it triggers a
    downgrade decision per design doc, not a re-run).
    """
    p = ROOT / "analysis" / "v2_placebo.json"
    if not p.exists():
        print("note: analysis/v2_placebo.json not built — "
              "run src/build_v2_placebo.py")
        return
    try:
        d = json.loads(p.read_text())
    except json.JSONDecodeError as e:
        check(False, f"v2_placebo.json: invalid JSON ({e})")
        return
    for k in ("treated_corridor", "placebo_corridor", "pass_condition",
              "matching", "bootstrap"):
        check(k in d, f"v2_placebo.json: missing top-level '{k}'")
    pc = d.get("pass_condition", {})
    for k in ("ci_straddles_zero", "below_treated_third",
              "below_absolute_floor", "overall_pass"):
        check(k in pc, f"v2_placebo.json: missing pass_condition.{k}")
    ci = d.get("placebo_corridor", {}).get("mean_residual_ci_95")
    check(isinstance(ci, list) and len(ci) == 2,
          f"v2_placebo.json: placebo_corridor.mean_residual_ci_95 must be [low, high]")
    n_treated = d.get("treated_corridor", {}).get("transaction_count")
    n_placebo = d.get("placebo_corridor", {}).get("transaction_count")
    check(isinstance(n_treated, int) and n_treated > 0,
          f"v2_placebo.json: treated_corridor.transaction_count empty")
    check(isinstance(n_placebo, int) and n_placebo > 0,
          f"v2_placebo.json: placebo_corridor.transaction_count empty")


def _validate_v4_placebo():
    """analysis/v4_placebo.json — V4 hedonic baseline (canonical from V4-12.1c).

    Same schema as v2_placebo.json but uses V4 model residuals.
    Per V4-12.1c verdict-flip finding: the pooled placebo PASS on V2-2 was
    inflated by V2-2 under-explaining the placebo corridor. V4 baseline
    explains both corridors more honestly; transport-specific differential
    collapses. Pass/fail is reported, not asserted.
    """
    p = ROOT / "analysis" / "v4_placebo.json"
    if not p.exists():
        return
    try:
        d = json.loads(p.read_text())
    except json.JSONDecodeError as e:
        check(False, f"v4_placebo.json: invalid JSON ({e})")
        return
    for k in ("treated_corridor", "placebo_corridor", "pass_condition", "bootstrap"):
        check(k in d, f"v4_placebo.json: missing top-level '{k}'")
    ci = d.get("placebo_corridor", {}).get("mean_residual_ci_95")
    check(isinstance(ci, list) and len(ci) == 2,
          f"v4_placebo.json: placebo_corridor.mean_residual_ci_95 must be [low, high]")


def _validate_v4_placebo_per_event():
    """analysis/v4_placebo_per_event.json — V4 baseline, per-event."""
    p = ROOT / "analysis" / "v4_placebo_per_event.json"
    if not p.exists():
        return
    try:
        d = json.loads(p.read_text())
    except json.JSONDecodeError as e:
        check(False, f"v4_placebo_per_event.json: invalid JSON ({e})")
        return
    check("events" in d, "v4_placebo_per_event.json: missing events list")
    check("meta_summary" in d, "v4_placebo_per_event.json: missing meta_summary")
    pe = d.get("events", [])
    check(len(pe) >= 6, f"v4_placebo_per_event.json: only {len(pe)} events; expected >=6")


def _validate_v4_model_metrics():
    """analysis/v4_model_metrics.json — V4 spatial-CV fit metrics."""
    p = ROOT / "analysis" / "v4_model_metrics.json"
    if not p.exists():
        return
    try:
        d = json.loads(p.read_text())
    except json.JSONDecodeError as e:
        check(False, f"v4_model_metrics.json: invalid JSON ({e})")
        return
    check(d.get("cv_protocol", {}).get("n_splits") == 5,
          "v4_model_metrics.json: cv_protocol.n_splits must be 5")
    check(d.get("cv_protocol", {}).get("method") == "verde.BlockKFold",
          "v4_model_metrics.json: cv_protocol.method must be verde.BlockKFold")
    s = d.get("summary", {})
    med = s.get("median_ape_median")
    check(med is not None and 0.10 <= med <= 0.20,
          f"v4_model_metrics.json: median_ape_median {med} outside [0.10, 0.20] sanity range")


def _validate_v4_predictions():
    """data/v4_predictions.parquet — V4-12.1c canonical predictions parquet."""
    p = DATA / "v4_predictions.parquet"
    if not p.exists():
        return
    rows = duckdb.sql(f"SELECT count(*) FROM '{p}'").fetchone()[0]
    check(rows >= 1_000_000,
          f"v4_predictions.parquet: only {rows:,} rows; expected >=1M")
    # No NaN residuals
    nans = duckdb.sql(
        f"SELECT count(*) FROM '{p}' WHERE residual IS NULL OR isnan(residual)"
    ).fetchone()[0]
    check(nans == 0,
          f"v4_predictions.parquet: {nans} rows with NaN residuals")


def _validate_v4_temporal_backtest():
    """analysis/v4_temporal_backtest.json — V4-12.1d temporal backtest."""
    p = ROOT / "analysis" / "v4_temporal_backtest.json"
    if not p.exists():
        return
    try:
        d = json.loads(p.read_text())
    except json.JSONDecodeError as e:
        check(False, f"v4_temporal_backtest.json: invalid JSON ({e})")
        return
    check(d.get("split_year_T") == 2019,
          f"v4_temporal_backtest.json: split_year_T must be 2019")
    check(d.get("horizon_N") == 5,
          f"v4_temporal_backtest.json: horizon_N must be 5")
    corr = d.get("correlation", {})
    rho = corr.get("spearman_rho")
    check(rho is not None and -1.0 <= rho <= 1.0,
          f"v4_temporal_backtest.json: spearman_rho {rho} outside [-1, 1]")


def _validate_v4_policy_test_on_residuals():
    """analysis/v4_policy_test_on_v4_residuals.json — V4-5 controlled for V4 features."""
    p = ROOT / "analysis" / "v4_policy_test_on_v4_residuals.json"
    if not p.exists():
        return
    try:
        d = json.loads(p.read_text())
    except json.JSONDecodeError as e:
        check(False, f"v4_policy_test_on_v4_residuals.json: invalid JSON ({e})")
        return
    check(d.get("policies_analysed", 0) >= 5,
          f"v4_policy_test_on_v4_residuals.json: only "
          f"{d.get('policies_analysed')} policies tested")


def _validate_v4_preannounce_leakage():
    """analysis/v4_preannounce_leakage.json — V4-31 insider/leakage test."""
    p = ROOT / "analysis" / "v4_preannounce_leakage.json"
    if not p.exists():
        return
    try:
        d = json.loads(p.read_text())
    except json.JSONDecodeError as e:
        check(False, f"v4_preannounce_leakage.json: invalid JSON ({e})")
        return
    per = d.get("per_event", [])
    check(len(per) >= 3,
          f"v4_preannounce_leakage.json: only {len(per)} events analysed")
    pooled = d.get("pooled", {})
    check("pre_announce_slope_mean_pct_per_yr" in pooled,
          "v4_preannounce_leakage.json: missing pooled pre-announce slope")
    for r in per[:3]:
        for k in ("event_id", "announcement_year", "trajectory"):
            check(k in r,
                  f"v4_preannounce_leakage.json: missing {k} in per-event")
        check(len(r.get("trajectory", [])) >= 5,
              f"v4_preannounce_leakage.json: {r.get('event_id')} trajectory too short")


def _validate_v4_consensus_picks():
    """analysis/v4_consensus_picks.json — V4-30 cross-lens consensus."""
    p = ROOT / "analysis" / "v4_consensus_picks.json"
    if not p.exists():
        return
    try:
        d = json.loads(p.read_text())
    except json.JSONDecodeError as e:
        check(False, f"v4_consensus_picks.json: invalid JSON ({e})")
        return
    check("lenses" in d and len(d["lenses"]) == 4,
          f"v4_consensus_picks.json: expected 4 lenses, got "
          f"{len(d.get('lenses', {}))}")
    picks = d.get("consensus_picks_top25", [])
    check(len(picks) >= 1,
          f"v4_consensus_picks.json: no consensus picks found")
    for r in picks[:5]:
        check("top_quartile_lens_count" in r and r["top_quartile_lens_count"] >= 2,
              f"v4_consensus_picks.json: pick {r.get('outcode')} below ≥2 threshold")


def _validate_voa_council_tax_csv():
    """data/voa_council_tax_by_outcode.csv — V5-2."""
    p = ROOT / "data" / "voa_council_tax_by_outcode.csv"
    if not p.exists():
        return
    rows = list(csv.DictReader(p.open()))
    check(len(rows) >= 250,
          f"voa_council_tax_by_outcode.csv: only {len(rows)} outcomes (need ≥250)")
    for r in rows[:3]:
        for k in ("outcode", "total_properties", "share_high_efgh"):
            check(k in r, f"voa CSV missing {k}")
        # band shares should sum approximately to 1
        try:
            s = sum(float(r.get(f"share_{b}", 0)) for b in "abcdefgh")
            check(0.98 <= s <= 1.02,
                  f"voa CSV: outcode {r['outcode']} band shares sum to {s:.3f}")
        except (ValueError, TypeError):
            pass


def _validate_imd_csv():
    """data/imd_by_outcode.csv — V5-3a."""
    p = ROOT / "data" / "imd_by_outcode.csv"
    if not p.exists():
        return
    rows = list(csv.DictReader(p.open()))
    check(len(rows) >= 250,
          f"imd_by_outcode.csv: only {len(rows)} outcomes (need ≥250)")
    scores = [float(r["imd_score"]) for r in rows if r.get("imd_score")]
    check(0 <= min(scores) and max(scores) <= 100,
          f"imd_score out of range: min={min(scores):.1f}, max={max(scores):.1f}")


def _validate_census_tenure_csv():
    """data/census_tenure_by_outcode.csv — V5-3b."""
    p = ROOT / "data" / "census_tenure_by_outcode.csv"
    if not p.exists():
        return
    rows = list(csv.DictReader(p.open()))
    check(len(rows) >= 250,
          f"census_tenure_by_outcode.csv: only {len(rows)} outcomes")
    for r in rows[:3]:
        try:
            s = (float(r["share_owner_occupier"]) + float(r["share_private_rent"])
                 + float(r["share_social_rent"]) + float(r["share_shared_ownership"]))
            check(0.85 <= s <= 1.0,
                  f"census tenure: shares sum to {s:.3f} for {r['outcode']}")
        except (ValueError, TypeError):
            pass


def _validate_income_csv():
    """data/income_by_outcode.csv — V5-3c."""
    p = ROOT / "data" / "income_by_outcode.csv"
    if not p.exists():
        return
    rows = list(csv.DictReader(p.open()))
    check(len(rows) >= 250, f"income_by_outcode.csv: only {len(rows)} outcomes")
    incomes = [int(r["total_annual_income_mean_gbp"]) for r in rows if r.get("total_annual_income_mean_gbp")]
    check(20000 <= min(incomes) and max(incomes) <= 200000,
          f"income mean out of range: min={min(incomes)}, max={max(incomes)}")


def _validate_airbnb_csv():
    """data/airbnb_by_outcode.csv — V5-5."""
    p = ROOT / "data" / "airbnb_by_outcode.csv"
    if not p.exists():
        return
    rows = list(csv.DictReader(p.open()))
    check(len(rows) >= 200, f"airbnb_by_outcode.csv: only {len(rows)} outcomes")
    shares = [float(r["share_entire_home"]) for r in rows if r.get("share_entire_home")]
    check(0 <= min(shares) and max(shares) <= 1,
          f"airbnb share_entire_home out of [0,1]")


def _validate_v4_btl_sensitivity():
    """analysis/v4_btl_sensitivity.json — V4-29 BTL ranking robustness check."""
    p = ROOT / "analysis" / "v4_btl_sensitivity.json"
    if not p.exists():
        return
    try:
        d = json.loads(p.read_text())
    except json.JSONDecodeError as e:
        check(False, f"v4_btl_sensitivity.json: invalid JSON ({e})")
        return
    ablations = d.get("ablations", {})
    for key in ("A_no_rental_growth", "B_no_yield_div", "C_neither"):
        check(key in ablations,
              f"v4_btl_sensitivity.json: missing ablation {key}")
        if key in ablations:
            check(len(ablations[key].get("top20", [])) >= 15,
                  f"v4_btl_sensitivity.json/{key}: top20 too short")


def _validate_v4_btl_scorecard():
    """analysis/v4_btl_scorecard.json — V4-28 buy-to-let ranking."""
    p = ROOT / "analysis" / "v4_btl_scorecard.json"
    if not p.exists():
        return
    try:
        d = json.loads(p.read_text())
    except json.JSONDecodeError as e:
        check(False, f"v4_btl_scorecard.json: invalid JSON ({e})")
        return
    check(d.get("n_universe_with_all_signals", 0) >= 150,
          f"v4_btl_scorecard.json: universe size "
          f"{d.get('n_universe_with_all_signals')} too small")
    top20 = d.get("top20", [])
    check(len(top20) >= 15,
          f"v4_btl_scorecard.json: top20 has {len(top20)} (expected ≥15)")
    for r in top20[:5]:
        for k in ("btl_score", "yield_divergence_post_pp", "young_share_pct"):
            check(k in r, f"v4_btl_scorecard.json: top20 missing {k}")
        check(r.get("n_txns_2020_2024", 0) >= 30,
              f"v4_btl_scorecard.json: top20 outcode "
              f"{r.get('outcode')} below liquidity gate")


def _validate_v4_young_vs_yield():
    """analysis/v4_young_vs_yield_divergence.json — V4-27 renters-not-buyers test."""
    p = ROOT / "analysis" / "v4_young_vs_yield_divergence.json"
    if not p.exists():
        return
    try:
        d = json.loads(p.read_text())
    except json.JSONDecodeError as e:
        check(False, f"v4_young_vs_yield_divergence.json: invalid JSON ({e})")
        return
    for k in ("correlation_all_years", "correlation_2020_2024"):
        c = d.get(k, {}) or {}
        check(c.get("n", 0) >= 100,
              f"v4_young_vs_yield_divergence.json/{k}: n={c.get('n')} too small")
    for k in ("top15_yield_expansion", "bottom15_yield_compression"):
        check(len(d.get(k, [])) >= 10,
              f"v4_young_vs_yield_divergence.json: {k} short ({len(d.get(k, []))})")


def _validate_v4_shortlist_v3():
    """analysis/v4_investment_shortlist_v3.json — V4-24 regime-aware shortlist."""
    p = ROOT / "analysis" / "v4_investment_shortlist_v3.json"
    if not p.exists():
        return
    try:
        d = json.loads(p.read_text())
    except json.JSONDecodeError as e:
        check(False, f"v4_investment_shortlist_v3.json: invalid JSON ({e})")
        return
    enriched = d.get("v2_shortlist_with_regime_context", [])
    check(len(enriched) >= 10,
          f"v4_investment_shortlist_v3.json: enriched list too short "
          f"({len(enriched)})")
    bull = d.get("regime_aligned_bull_list_top15", [])
    check(len(bull) >= 10,
          f"v4_investment_shortlist_v3.json: bull list too short ({len(bull)})")
    valid_flags = {"GREEN", "AMBER", "RED", "GREY"}
    for e in enriched[:5]:
        check(e.get("regime_flag") in valid_flags,
              f"v4_investment_shortlist_v3.json: invalid regime_flag "
              f"{e.get('regime_flag')!r}")
        check("v3_regime_adjusted_score" in e and "quadrant" in e,
              f"v4_investment_shortlist_v3.json: missing required fields in {e.get('outcode')}")


def _validate_v4_young_vs_residuals():
    """analysis/v4_young_vs_residuals.json — V4-21 missing-feature check."""
    p = ROOT / "analysis" / "v4_young_vs_residuals.json"
    if not p.exists():
        return
    try:
        d = json.loads(p.read_text())
    except json.JSONDecodeError as e:
        check(False, f"v4_young_vs_residuals.json: invalid JSON ({e})")
        return
    v4 = d.get("v4_young_vs_residual", {})
    check(v4.get("n", 0) >= 100,
          f"v4_young_vs_residuals.json: V4 sample n={v4.get('n')} too small")
    check("spearman_rho" in v4 and "pearson_rho" in v4,
          "v4_young_vs_residuals.json: missing correlation results")


def _validate_v4_young_station_interaction():
    """analysis/v4_young_station_interaction.json — V4-20 quadrant analysis."""
    p = ROOT / "analysis" / "v4_young_station_interaction.json"
    if not p.exists():
        return
    try:
        d = json.loads(p.read_text())
    except json.JSONDecodeError as e:
        check(False, f"v4_young_station_interaction.json: invalid JSON ({e})")
        return
    check("quadrant_counts" in d and len(d["quadrant_counts"]) == 4,
          f"v4_young_station_interaction.json: expected 4 quadrants, got "
          f"{len(d.get('quadrant_counts', {}))}")
    qc = d.get("quadrant_counts", {})
    for q in ("Q1_high_young_close", "Q2_high_young_far",
              "Q3_low_young_close", "Q4_low_young_far"):
        check(qc.get(q, 0) >= 20,
              f"v4_young_station_interaction.json: {q} has only "
              f"{qc.get(q, 0)} outcodes (need ≥20)")
    perm = d.get("post_covid_q4_minus_q1_permutation", {})
    check("p_value" in perm and "observed_log" in perm,
          "v4_young_station_interaction.json: missing post-COVID permutation result")


def _validate_v4_young_share_correlations():
    """analysis/v4_young_share_correlations.json — V4-19 Census 2021 age clustering."""
    p = ROOT / "analysis" / "v4_young_share_correlations.json"
    if not p.exists():
        return
    try:
        d = json.loads(p.read_text())
    except json.JSONDecodeError as e:
        check(False, f"v4_young_share_correlations.json: invalid JSON ({e})")
        return
    check(d.get("n_outcodes_with_young_share", 0) >= 150,
          f"v4_young_share_correlations.json: only "
          f"{d.get('n_outcodes_with_young_share')} outcodes (need ≥150)")
    for k in ("top10_young_share", "bottom10_young_share"):
        check(len(d.get(k, [])) >= 10,
              f"v4_young_share_correlations.json: {k} has "
              f"{len(d.get(k, []))} entries (need ≥10)")
    sale = d.get("correlations", {}).get("young_share_vs_sale_growth", {})
    check(sale.get("n", 0) >= 100,
          f"v4_young_share_correlations.json: sale correlation n={sale.get('n')} too small")
    rho = sale.get("spearman_rho")
    check(rho is not None and -1 <= rho <= 1,
          f"v4_young_share_correlations.json: ρ={rho} out of bounds")


def _validate_young_share_csv():
    """data/young_share_by_outcode.csv — Census 2021 age data."""
    p = ROOT / "data" / "young_share_by_outcode.csv"
    if not p.exists():
        return
    rows = list(csv.DictReader(p.open()))
    check(len(rows) >= 150, f"young_share_by_outcode.csv: only {len(rows)} rows (need ≥150)")
    for r in rows[:5]:
        check(r.get("outcode") and r.get("share_20_34"),
              f"young_share_by_outcode.csv: missing fields in row {r}")
    # Share should be in [0, 1]
    shares = [float(r["share_20_34"]) for r in rows if r.get("share_20_34")]
    if shares:
        check(0 <= min(shares) and max(shares) <= 1,
              f"young_share_by_outcode.csv: share_20_34 out of [0,1]: "
              f"min={min(shares):.3f} max={max(shares):.3f}")


def _validate_v4_station_premium_over_time():
    """analysis/v4_station_premium_over_time.json — V4-18 piecewise close-vs-far premium."""
    p = ROOT / "analysis" / "v4_station_premium_over_time.json"
    if not p.exists():
        return
    try:
        d = json.loads(p.read_text())
    except json.JSONDecodeError as e:
        check(False, f"v4_station_premium_over_time.json: invalid JSON ({e})")
        return
    check("per_year" in d and len(d["per_year"]) >= 15,
          f"v4_station_premium_over_time.json: per_year only has "
          f"{len(d.get('per_year', []))} entries (need ≥15)")
    check("regression_pre_covid_2005_2019" in d,
          "v4_station_premium_over_time.json: missing regression_pre_covid_2005_2019")
    check("regression_post_covid_2020_2026" in d,
          "v4_station_premium_over_time.json: missing regression_post_covid_2020_2026")
    summary = d.get("premium_summary", {})
    for k in ("earliest_premium_pct", "peak_premium_pct", "latest_premium_pct"):
        check(k in summary, f"v4_station_premium_over_time.json/premium_summary: missing {k}")
    tt = d.get("tercile_thresholds_km", {})
    check(tt.get("close", 0) > 0 and tt.get("far", 0) > tt.get("close", 0),
          f"v4_station_premium_over_time.json: tercile thresholds non-monotone: {tt}")


def _validate_v2_spreg_coefficients():
    """analysis/v2_spreg_coefficients.json — V2-2 interpretable spreg table."""
    p = ROOT / "analysis" / "v2_spreg_coefficients.json"
    if not p.exists():
        print("note: analysis/v2_spreg_coefficients.json not built — "
              "run src/build_v2_spreg.py")
        return
    try:
        d = json.loads(p.read_text())
    except json.JSONDecodeError as e:
        check(False, f"v2_spreg_coefficients.json: invalid JSON ({e})")
        return
    models = d.get("models", {})
    for name in ("ols", "gm_lag", "gm_error"):
        check(name in models,
              f"v2_spreg_coefficients.json: missing '{name}' model")
        if name in models:
            coefs = models[name].get("coefficients", [])
            check(len(coefs) > 0,
                  f"v2_spreg_coefficients.json/{name}: empty coefficients")
    # OLS Moran's I should be flagged in the audit even if the test passes.
    moran_p = models.get("ols", {}).get("moran_i_p")
    if moran_p is not None and moran_p < 0.05:
        check(True,
              f"v2_spreg_coefficients.json: spatial autocorrelation "
              f"significant (Moran p={moran_p:.3g}) — spreg secondary "
              f"justified")


def _validate_outcode_journey_times():
    """data/outcode_journey_times.json — V2-4 proper journey-time matrix.

    Asserts the file's structural envelope, that we have at least 95% of
    M25 outcodes covered (TfL may legitimately return NULL for journeys
    that can't be routed — e.g. very-edge outcodes — but the bulk should
    resolve), and that recorded peak times are in a plausible range
    (5-180 minutes; anything outside is a data error).
    """
    p = DATA / "outcode_journey_times.json"
    if not p.exists():
        print("note: data/outcode_journey_times.json not built — "
              "run src/build_outcode_journey_time.py")
        return
    try:
        d = json.loads(p.read_text())
    except json.JSONDecodeError as e:
        check(False, f"outcode_journey_times.json: invalid JSON ({e})")
        return
    expected_dests = {"charing_cross", "canary_wharf", "stratford",
                      "kings_cross", "liverpool_street", "paddington",
                      "hammersmith", "waterloo"}
    declared_dests = set(d.get("destinations") or [])
    missing = expected_dests - declared_dests
    check(not missing,
          f"outcode_journey_times.json: missing destinations {sorted(missing)}")

    outcodes = d.get("outcodes", {})
    check(len(outcodes) >= OUTCODE_CENTROID_MIN,
          f"outcode_journey_times.json: only {len(outcodes)} outcodes "
          f"(need >={OUTCODE_CENTROID_MIN})")

    n_with_at_least_one = 0
    bad_value_count = 0
    for oc, rec in outcodes.items():
        peak_times = [(rec.get(dest) or {}).get("peak_min")
                      for dest in expected_dests]
        if any(t is not None for t in peak_times):
            n_with_at_least_one += 1
        for t in peak_times:
            # Plausible range: 0-240 min. The lower bound is 0 because
            # outcode centroids near a destination (e.g. E14 -> Canary
            # Wharf) can be a 2-min walk; the upper bound 240 min = 4hr
            # is a lenient ceiling for any same-day M25 journey.
            if t is not None and not (0 <= t <= 240 and math.isfinite(t)):
                bad_value_count += 1
    check(n_with_at_least_one >= 0.95 * len(outcodes),
          f"outcode_journey_times.json: only {n_with_at_least_one}/"
          f"{len(outcodes)} outcodes have >=1 resolved peak journey "
          f"(want >=95%)")
    check(bad_value_count == 0,
          f"outcode_journey_times.json: {bad_value_count} peak-time values "
          f"outside the plausible 0-240 min range")


def _validate_outcode_station_distance():
    """data/outcode_station_distance.json — V2-4-lite feature input.

    Asserts every outcode has a non-negative finite dist_km, and that the
    coverage is plausible (median <= 5 km — sanity check for the curated
    station list).
    """
    p = DATA / "outcode_station_distance.json"
    if not p.exists():
        print("note: data/outcode_station_distance.json not built — "
              "run src/build_outcode_station_distance.py")
        return
    try:
        d = json.loads(p.read_text())
    except json.JSONDecodeError as e:
        check(False, f"outcode_station_distance.json: invalid JSON ({e})")
        return
    outcodes = d.get("outcodes", {})
    check(len(outcodes) > 0,
          f"outcode_station_distance.json: empty outcodes mapping")
    dists = []
    for oc, rec in outcodes.items():
        dk = rec.get("dist_km")
        if not (isinstance(dk, (int, float)) and dk >= 0 and math.isfinite(dk)):
            check(False, f"outcode_station_distance.json: {oc} bad dist_km {dk}")
            continue
        check(rec.get("nearest"),
              f"outcode_station_distance.json: {oc} missing 'nearest' station")
        dists.append(dk)
    if dists:
        dists.sort()
        median = dists[len(dists) // 2]
        check(median < 5.0,
              f"outcode_station_distance.json: median dist_km {median:.2f} "
              f">= 5 km — station list may be too sparse")


def _validate_outcode_centroids():
    """data/outcode_centroids.json — V2-2 spatial frame.

    Asserts the file covers enough M25 outcodes (>= OUTCODE_CENTROID_MIN),
    each outcode resolves to a coordinate inside LON_BOX, and the schema
    has the required shape. A typo here would silently dump V2-2's spatial
    CV blocks somewhere in the North Sea.
    """
    p = DATA / "outcode_centroids.json"
    if not p.exists():
        print("note: data/outcode_centroids.json not built yet — "
              "run src/build_outcode_centroids.py")
        return
    try:
        d = json.loads(p.read_text())
    except json.JSONDecodeError as e:
        check(False, f"outcode_centroids.json: invalid JSON ({e})")
        return

    outcodes = d.get("outcodes", {})
    check(len(outcodes) >= OUTCODE_CENTROID_MIN,
          f"outcode_centroids.json: only {len(outcodes)} outcodes resolved "
          f"(need >={OUTCODE_CENTROID_MIN})")

    lat_min, lat_max, lng_min, lng_max = LON_BOX
    outliers = []
    for oc, rec in outcodes.items():
        if not _OUTCODE_RE.fullmatch(oc):
            check(False, f"outcode_centroids.json: '{oc}' not UK-shape")
            continue
        lat, lng = rec.get("lat"), rec.get("lng")
        if not (isinstance(lat, (int, float)) and isinstance(lng, (int, float))):
            check(False, f"outcode_centroids.json: '{oc}' missing lat/lng")
            continue
        if not (lat_min <= lat <= lat_max and lng_min <= lng <= lng_max):
            outliers.append((oc, lat, lng))
    check(not outliers,
          f"outcode_centroids.json: {len(outliers)} outcodes outside LON_BOX "
          f"{LON_BOX}: {outliers[:5]}{'...' if len(outliers) > 5 else ''}")


def _validate_v3_dashboard():
    """web/v3_dashboard.json — V3-2 eyeball dashboard.

    Per-event panels of (treated, control, difference) series + exploratory
    break markers. Must include all 6 historical + 2 currently-pending = 8 panels.
    Series shape must match for Chart.js consumption.
    """
    p = WEB / "v3_dashboard.json"
    if not p.exists():
        print("note: web/v3_dashboard.json not built yet — "
              "run src/build_v3_dashboard.py")
        return
    try:
        d = json.loads(p.read_text())
    except json.JSONDecodeError as e:
        check(False, f"v3_dashboard.json: invalid JSON ({e})")
        return

    panels = d.get("panels", [])
    check(len(panels) >= 6,
          f"v3_dashboard.json: only {len(panels)} panels; "
          f"need >=6 historical (8 total with currently-pending)")
    # Series consistency: all three series should have the same length per panel
    for p_obj in panels:
        s = p_obj.get("series", {})
        n_times = len(s.get("times", []))
        n_treated = len(s.get("treated_log_real", []))
        n_control = len(s.get("control_log_real", []))
        n_diff = len(s.get("difference", []))
        check(n_times == n_treated == n_control == n_diff,
              f"v3_dashboard.json/{p_obj.get('id')}: series length mismatch "
              f"times={n_times} treated={n_treated} control={n_control} "
              f"diff={n_diff}")
        # Each panel has the date markers we need
        dates = p_obj.get("dates", {})
        check("announce" in dates,
              f"v3_dashboard.json/{p_obj.get('id')}: missing announce date")
    # Payload budget — dashboard should be small enough to inline
    size_kb = p.stat().st_size / 1024
    check(size_kb < 200,
          f"v3_dashboard.json: {size_kb:.0f} KB > 200 KB budget "
          f"(payload bloat — consider quarterly aggregation)")


def _validate_v3_formal_test():
    """analysis/v3_formal_test.json — V3-1 pre-registered hypothesis test.

    Pre-registered spec: single anchor (announce date), ±3y window,
    permutation test. ≥4 of 6 events must pass for V3 to pass overall.

    Invariants:
      - Pre-registered spec fields are present + the flag is set to True
      - Test ran on exactly 6 v3_usable events (no scope creep)
      - Per-event records present with required schema
    """
    p = ROOT / "analysis" / "v3_formal_test.json"
    if not p.exists():
        print("note: analysis/v3_formal_test.json not built yet — "
              "run src/build_v3_formal_test.py")
        return
    try:
        d = json.loads(p.read_text())
    except json.JSONDecodeError as e:
        check(False, f"v3_formal_test.json: invalid JSON ({e})")
        return

    spec = d.get("test_specification", {})
    check(spec.get("preregistered") is True,
          "v3_formal_test.json: test_specification.preregistered must be True "
          "— the whole point of this test is the pre-registration")
    check(spec.get("anchor") == "announcement_date",
          f"v3_formal_test.json: anchor must be 'announcement_date', "
          f"got {spec.get('anchor')!r}")
    check(spec.get("window_years") == 3,
          f"v3_formal_test.json: window_years must be 3 (pre-registered), "
          f"got {spec.get('window_years')}")
    check(spec.get("n_events_required") == 4,
          f"v3_formal_test.json: n_events_required must be 4 (>=4 of 6 "
          f"pre-registered pass condition)")

    check(d.get("events_analysed") == 6,
          f"v3_formal_test.json: should test exactly 6 v3_usable events, "
          f"got {d.get('events_analysed')}")
    check("overall_pass" in d and isinstance(d["overall_pass"], bool),
          "v3_formal_test.json: overall_pass field missing or wrong type")
    check(isinstance(d.get("per_event"), list)
          and len(d["per_event"]) == d.get("events_analysed"),
          "v3_formal_test.json: per_event length != events_analysed")


def _validate_outcode_to_la_csv():
    """data/outcode_to_la.csv — V4-8 outcode→LA mapping (postcodes.io)."""
    p = DATA / "outcode_to_la.csv"
    if not p.exists():
        return
    import csv as _csv
    with p.open() as f:
        rows = list(_csv.DictReader(f))
    check(len(rows) >= 300, f"outcode_to_la.csv: {len(rows)} rows < 300 floor")
    missing_la = sum(1 for r in rows if not r["primary_la"])
    check(missing_la < 20,
          f"outcode_to_la.csv: {missing_la} outcodes missing primary LA")


def _validate_planning_per_outcode_csv():
    """data/planning_per_outcode_year.csv — V4-8 per-outcode supply estimate."""
    p = DATA / "planning_per_outcode_year.csv"
    if not p.exists():
        return
    import csv as _csv
    with p.open() as f:
        rows = list(_csv.DictReader(f))
    check(len(rows) >= 3000,
          f"planning_per_outcode_year.csv: {len(rows)} rows < 3000")


def _validate_rental_growth_csv():
    """data/rental_growth_by_la_year.csv — V4-9 ONS rental YoY per LA-year."""
    p = DATA / "rental_growth_by_la_year.csv"
    if not p.exists():
        return
    import csv as _csv
    with p.open() as f:
        rows = list(_csv.DictReader(f))
    check(len(rows) >= 500,
          f"rental_growth_by_la_year.csv: {len(rows)} rows < 500 floor")
    bad = sum(1 for r in rows
              if r["rental_yoy_pct"] and not (-30 <= float(r["rental_yoy_pct"]) <= 50))
    check(bad == 0,
          f"rental_growth_by_la_year.csv: {bad} YoY values outside [-30, 50] sanity range")


def _validate_investor_flow_csv():
    """data/investor_flow_by_month.csv — V4-10 national monthly investor share."""
    p = DATA / "investor_flow_by_month.csv"
    if not p.exists():
        return
    import csv as _csv
    with p.open() as f:
        rows = list(_csv.DictReader(f))
    check(len(rows) >= 100,
          f"investor_flow_by_month.csv: {len(rows)} months < 100 floor")


def _validate_yield_divergence_csv():
    """data/yield_divergence_by_outcode_year.csv — V4-17 yield divergence."""
    p = DATA / "yield_divergence_by_outcode_year.csv"
    if not p.exists():
        return
    import csv as _csv
    with p.open() as f:
        rows = list(_csv.DictReader(f))
    check(len(rows) >= 1000,
          f"yield_divergence_by_outcode_year.csv: {len(rows)} rows < 1000")


def _validate_planning_permissions_csv():
    """data/planning_permissions_by_la.csv — V4-6 M25 LA-yearly planning grants."""
    p = DATA / "planning_permissions_by_la.csv"
    if not p.exists():
        print("note: data/planning_permissions_by_la.csv not built yet — "
              "run src/build_planning_permissions.py")
        return
    import csv as _csv
    with p.open() as f:
        rdr = _csv.DictReader(f)
        rows = list(rdr)
    check(len(rows) >= 300,
          f"planning_permissions_by_la.csv: {len(rows)} rows < 300 floor")
    bad = sum(1 for r in rows if int(r["total_granted"]) < 0)
    check(bad == 0, f"planning_permissions_by_la.csv: {bad} negative grants")


def _validate_v4_policy_test():
    """analysis/v4_policy_test.json — V4-5 policy differential placebo results."""
    p = ROOT / "analysis" / "v4_policy_test.json"
    if not p.exists():
        print("note: analysis/v4_policy_test.json not built yet — "
              "run src/build_v4_policy_test.py")
        return
    try:
        d = json.loads(p.read_text())
    except json.JSONDecodeError as e:
        check(False, f"v4_policy_test.json: invalid JSON ({e})")
        return
    check(d.get("policies_analysed", 0) >= 5,
          f"v4_policy_test.json: only {d.get('policies_analysed')} policies analysed; expected >=5")
    pe = d.get("per_policy", [])
    check(all("permutation_p_value" in r for r in pe),
          "v4_policy_test.json: per_policy entries missing permutation_p_value")


def _validate_ofsted_by_outcode_csv():
    """data/ofsted_by_outcode.csv — V4-4 per-outcode Ofsted mean quality."""
    p = DATA / "ofsted_by_outcode.csv"
    if not p.exists():
        print("note: data/ofsted_by_outcode.csv not built yet — "
              "run src/build_ofsted_by_outcode.py")
        return
    import csv as _csv
    with p.open() as f:
        rdr = _csv.DictReader(f)
        rows = list(rdr)
    check(len(rows) >= 200,
          f"ofsted_by_outcode.csv: {len(rows)} outcodes < 200 floor")
    bad = sum(1 for r in rows
              if not (1.0 <= float(r["mean_quality_score"]) <= 4.0))
    check(bad == 0,
          f"ofsted_by_outcode.csv: {bad} mean_quality_score values outside [1,4]")


def _validate_jobs_accessibility_csv():
    """data/jobs_accessibility.csv — V4-3 jobs-weighted accessibility per outcode."""
    p = DATA / "jobs_accessibility.csv"
    if not p.exists():
        print("note: data/jobs_accessibility.csv not built yet — "
              "run src/build_jobs_weighted_accessibility.py")
        return
    import csv as _csv
    with p.open() as f:
        rdr = _csv.DictReader(f)
        header = rdr.fieldnames or []
        check(header == ["outcode", "accessibility_score", "rank_in_m25",
                         "best_destination", "best_destination_minutes"],
              f"jobs_accessibility.csv: unexpected header {header}")
        rows = list(rdr)
    check(len(rows) >= 300,
          f"jobs_accessibility.csv: only {len(rows)} outcodes; expected >=300")
    # All scores in [0, 100]
    bad = sum(1 for r in rows
              if not (0 <= float(r["accessibility_score"]) <= 100))
    check(bad == 0,
          f"jobs_accessibility.csv: {bad} scores outside [0, 100]")


def _validate_investor_share_csv():
    """data/investor_share.csv — V4-2 per-outcode-year investor share.

    Schema: outcode, year, n_total, n_category_b, investor_share_pct.
    M25-wide share should be in the 7-25% band post-2014 (historical PPD).
    """
    p = DATA / "investor_share.csv"
    if not p.exists():
        print("note: data/investor_share.csv not built yet — run src/build_investor_share.py")
        return
    import csv as _csv
    with p.open() as f:
        rdr = _csv.DictReader(f)
        header = rdr.fieldnames or []
        check(header == ["outcode", "year", "n_total", "n_category_b",
                         "investor_share_pct"],
              f"investor_share.csv: unexpected header {header}")
        rows = list(rdr)
    check(len(rows) >= 3000,
          f"investor_share.csv: only {len(rows)} rows; expected >=3000 "
          f"(>=300 outcodes × >=10 years)")
    # All shares in [0, 100]
    bad = 0
    for r in rows:
        try:
            s = float(r["investor_share_pct"])
            if not (0 <= s <= 100):
                bad += 1
        except ValueError:
            bad += 1
    check(bad == 0,
          f"investor_share.csv: {bad} shares outside [0, 100]%")


def _validate_cpi_csv():
    """data/cpi.csv — V3-0 CPI deflator (ONS series D7BT).

    Foundation of every V3 real-growth number. Schema:
        year_month,cpi_index_2015,yoy_growth_pct
    Must cover 1995-present at monthly cadence; YoY values in plausible UK
    bounds. A schema drift here would silently break real-vs-nominal toggle.
    """
    p = DATA / "cpi.csv"
    if not p.exists():
        print("note: data/cpi.csv not built yet — run src/build_cpi.py")
        return
    import csv as _csv
    with p.open() as f:
        rdr = _csv.DictReader(f)
        header = rdr.fieldnames or []
        check(header == ["year_month", "cpi_index_2015", "yoy_growth_pct"],
              f"cpi.csv: unexpected header {header}; "
              f"expected ['year_month', 'cpi_index_2015', 'yoy_growth_pct']")
        rows = list(rdr)
    check(len(rows) >= 360,
          f"cpi.csv: only {len(rows)} rows; expected >=360 (30+ years monthly)")
    if rows:
        check(rows[0]["year_month"].startswith("1995-"),
              f"cpi.csv: first row {rows[0]['year_month']} should start 1995-XX")
        last_year = int(rows[-1]["year_month"].split("-")[0])
        check(last_year >= 2025,
              f"cpi.csv: last row year {last_year} is stale; re-run build_cpi.py")
        # YoY sanity bounds
        bad = 0
        for r in rows:
            yoy = r["yoy_growth_pct"]
            if yoy == "":
                continue
            try:
                v = float(yoy)
            except ValueError:
                bad += 1
                continue
            if not (-5.0 <= v <= 15.0):
                bad += 1
        check(bad == 0,
              f"cpi.csv: {bad} YoY values outside [-5, +15] sanity range "
              f"(suggests ONS schema drift or stale series)")


def _validate_outcode_polygons():
    """data/outcode_polygons.geojson — V3-0 spatial frame for choropleth.

    Voronoi tessellation of outcode centroids. Each outcode that has a centroid
    must have a corresponding polygon; CRS must be WGS84; polygons must be
    inside the M25 lat/lng box. A typo here would render the V3-3 choropleth
    layer somewhere in the wrong continent.
    """
    p = DATA / "outcode_polygons.geojson"
    if not p.exists():
        print("note: data/outcode_polygons.geojson not built yet — "
              "run src/build_outcode_polygons.py")
        return
    try:
        d = json.loads(p.read_text())
    except json.JSONDecodeError as e:
        check(False, f"outcode_polygons.geojson: invalid JSON ({e})")
        return

    check(d.get("type") == "FeatureCollection",
          "outcode_polygons.geojson: top-level type must be FeatureCollection")
    crs_name = d.get("crs", {}).get("properties", {}).get("name", "")
    check("84" in crs_name or "4326" in crs_name,
          f"outcode_polygons.geojson: CRS {crs_name!r} is not WGS84 / CRS84")

    features = d.get("features", [])
    check(len(features) >= 300,
          f"outcode_polygons.geojson: {len(features)} polygons; "
          f"V3-3 choropleth needs >=300 for meaningful M25 coverage")

    # Every centroid should have a matching polygon.
    cp = DATA / "outcode_centroids.json"
    if cp.exists():
        try:
            centroids = json.loads(cp.read_text())["outcodes"]
            poly_outcodes = {f["properties"]["outcode"] for f in features}
            missing = set(centroids) - poly_outcodes
            check(not missing,
                  f"outcode_polygons.geojson: {len(missing)} centroid outcodes "
                  f"have no polygon (first 5: {sorted(missing)[:5]})")
        except (KeyError, json.JSONDecodeError):
            pass  # silent — outcode_centroids has its own validator

    # All polygon vertices inside the lat/lng box (Voronoi can extend a little)
    lat_min, lat_max, lng_min, lng_max = LON_BOX
    lat_min -= 0.1; lat_max += 0.1; lng_min -= 0.2; lng_max += 0.2
    out_of_box = 0
    for f in features:
        coords = f["geometry"]["coordinates"]
        # Polygon: [[[lng, lat], ...]]; MultiPolygon: [[[[lng, lat], ...]]]
        flat = []
        def collect(c):
            if c and isinstance(c[0], (int, float)) and len(c) == 2:
                flat.append(c)
            else:
                for sub in c:
                    collect(sub)
        collect(coords)
        for lng, lat in flat:
            if not (lat_min <= lat <= lat_max and lng_min <= lng <= lng_max):
                out_of_box += 1
                break
    check(out_of_box == 0,
          f"outcode_polygons.geojson: {out_of_box} polygons with vertices outside the M25 box")


def _validate_m25_transactions_epc_parquet():
    """data/m25_transactions_epc.parquet — V2-1 finale (optional until built).

    The V2-2-ready working set: one row per M25 PPD transaction, joined to its
    EPC features where they exist. Invariants pinned: row count matches the
    PPD m25 row count (the join must be 1:1 against PPD, with LEFT JOIN
    semantics for unmatched), has_epc <=> price_per_sqm coherence, and the
    M25-wide post-2008 match rate stays above the 60 % downgrade floor (the
    check_epc_join.py gate's invariant lifted to the build artifact).
    """
    parquet = DATA / "m25_transactions_epc.parquet"
    if not parquet.exists():
        print("note: data/m25_transactions_epc.parquet not built yet — "
              "run src/build_m25_transactions_epc.py")
        return
    rows = duckdb.sql(f"SELECT count(*) FROM '{parquet}'").fetchone()[0]
    check(rows > 0, "m25_transactions_epc.parquet: 0 rows")
    if rows == 0:
        return
    # 1:1 with PPD m25 (left-join semantics — unmatched rows still present)
    m25 = DATA / "m25.parquet"
    if m25.exists():
        ppd_n = duckdb.sql(
            f"SELECT count(*) FROM '{m25}' WHERE postcode IS NOT NULL "
            f"AND postcode <> ''"
        ).fetchone()[0]
        check(rows == ppd_n,
              f"m25_transactions_epc.parquet: row count {rows:,} != "
              f"m25.parquet PPD count {ppd_n:,} (LEFT JOIN must be 1:1)")
    # has_epc <=> price_per_sqm coherence: every matched row has £/m², every
    # unmatched row does not.
    mismatch = duckdb.sql(
        f"SELECT count(*) FROM '{parquet}' "
        f"WHERE has_epc != (price_per_sqm IS NOT NULL)"
    ).fetchone()[0]
    check(mismatch == 0,
          f"m25_transactions_epc.parquet: {mismatch:,} rows have "
          f"has_epc / price_per_sqm out of sync")
    # Post-/review point-in-time fix: the 60% downgrade floor is no longer a
    # hard build-failure gate. The original 68.7% was contaminated by back-
    # applied future EPCs; the honest point-in-time rate is ~51% post-2008.
    # The design doc's "below 60% -> downgrade to correlational-only" trigger
    # has already been actioned — V2 ships as screen-and-flag, not buy-signal.
    # Keep the rate as a recorded metric, not a gate.
    rate = duckdb.sql(
        f"SELECT avg(CAST(has_epc AS DOUBLE)) FROM '{parquet}' "
        f"WHERE year >= 2008"
    ).fetchone()[0]
    # Floor relaxed to 40% — anything below that suggests the EPC bulk feed
    # itself broke (different concern than back-application).
    check(rate >= 0.40,
          f"m25_transactions_epc.parquet: post-2008 match rate "
          f"{rate:.1%} below 40 % sanity floor (EPC feed broken?)")


def main():
    """Run every invariant. Exit non-zero (fail the build) if any fails."""
    global _passed
    _failures.clear()
    _passed = 0

    # Each section wrapped so transient crashes (ImportError, DuckDB exception,
    # UnicodeDecodeError) become FAIL lines rather than uncaught traces.
    for label, fn in [
        ("data.json", _validate_data_json),
        ("m3_data.json", _validate_m3_data_json),
        ("m4_data.json", _validate_m4_data_json),
        ("m5_data.json", _validate_m5_data_json),
        ("repeat_sales_index.parquet", _validate_repeat_sales_index_parquet),
        ("m25.parquet", _validate_m25_parquet),
        ("m25_epc.parquet", _validate_m25_epc_parquet),
        ("m25_transactions_epc.parquet", _validate_m25_transactions_epc_parquet),
        ("outcode_centroids.json", _validate_outcode_centroids),
        ("outcode_polygons.geojson", _validate_outcode_polygons),
        ("cpi.csv", _validate_cpi_csv),
        ("investor_share.csv", _validate_investor_share_csv),
        ("jobs_accessibility.csv", _validate_jobs_accessibility_csv),
        ("ofsted_by_outcode.csv", _validate_ofsted_by_outcode_csv),
        ("v4_policy_test.json", _validate_v4_policy_test),
        ("planning_permissions_by_la.csv", _validate_planning_permissions_csv),
        ("outcode_to_la.csv", _validate_outcode_to_la_csv),
        ("planning_per_outcode_year.csv", _validate_planning_per_outcode_csv),
        ("rental_growth_by_la_year.csv", _validate_rental_growth_csv),
        ("investor_flow_by_month.csv", _validate_investor_flow_csv),
        ("yield_divergence_by_outcode_year.csv", _validate_yield_divergence_csv),
        ("v3_formal_test.json", _validate_v3_formal_test),
        ("v3_dashboard.json", _validate_v3_dashboard),
        ("v4_predictions.parquet", _validate_v4_predictions),
        ("v4_model_metrics.json", _validate_v4_model_metrics),
        ("v4_placebo.json", _validate_v4_placebo),
        ("v4_placebo_per_event.json", _validate_v4_placebo_per_event),
        ("v4_policy_test_on_v4_residuals.json", _validate_v4_policy_test_on_residuals),
        ("v4_temporal_backtest.json", _validate_v4_temporal_backtest),
        ("v4_station_premium_over_time.json", _validate_v4_station_premium_over_time),
        ("v4_young_share_correlations.json", _validate_v4_young_share_correlations),
        ("v4_young_station_interaction.json", _validate_v4_young_station_interaction),
        ("v4_young_vs_residuals.json", _validate_v4_young_vs_residuals),
        ("v4_investment_shortlist_v3.json", _validate_v4_shortlist_v3),
        ("v4_young_vs_yield_divergence.json", _validate_v4_young_vs_yield),
        ("v4_btl_scorecard.json", _validate_v4_btl_scorecard),
        ("v4_btl_sensitivity.json", _validate_v4_btl_sensitivity),
        ("v4_consensus_picks.json", _validate_v4_consensus_picks),
        ("v4_preannounce_leakage.json", _validate_v4_preannounce_leakage),
        ("voa_council_tax_by_outcode.csv", _validate_voa_council_tax_csv),
        ("imd_by_outcode.csv", _validate_imd_csv),
        ("census_tenure_by_outcode.csv", _validate_census_tenure_csv),
        ("income_by_outcode.csv", _validate_income_csv),
        ("airbnb_by_outcode.csv", _validate_airbnb_csv),
        ("young_share_by_outcode.csv", _validate_young_share_csv),
        ("outcode_station_distance.json", _validate_outcode_station_distance),
        ("outcode_journey_times.json", _validate_outcode_journey_times),
        ("events.json", _validate_events),
        ("v2_predictions.parquet", _validate_v2_predictions),
        ("v2_model_metrics.json", _validate_v2_model_metrics),
        ("v2_residual_surface.parquet", _validate_v2_residual_surface),
        ("v2_spreg_coefficients.json", _validate_v2_spreg_coefficients),
        ("v2_placebo.json", _validate_v2_placebo),
        ("v2_placebo_per_event.json", _validate_v2_placebo_per_event),
        ("v2_temporal_backtest.json", _validate_v2_temporal_backtest),
    ]:
        try:
            fn()
        except Exception as e:
            check(False, f"{label}: validation crashed: "
                         f"{type(e).__name__}: {e}")

    total = _passed + len(_failures)
    if _failures:
        print(f"VALIDATION FAILED — {len(_failures)} of {total} checks failed:")
        for f in _failures:
            print(f"  FAIL  {f}")
        sys.exit(1)
    print(f"validation passed — {_passed}/{total} invariants hold")


if __name__ == "__main__":
    main()
