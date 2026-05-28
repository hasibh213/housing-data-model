#!/usr/bin/env python3
"""
build_v3_formal_test.py — V3-1 (the single pre-registered hypothesis test).

THE FORMAL V3 TEST. Pre-registered, no fishing.

Hypothesis (locked at V3 plan-eng-review 2026-05-28, NOT to be revised
post-hoc):

    For each of 6 v3_usable historical events, the announcement date
    predicts a statistically significant step in the
    (treated − matched-control) log-real price difference series within
    ±3 years.

    Pass condition: ≥4 of 6 events show p < 0.05 in a permutation
    test of the step magnitude, AND the median step magnitude across
    events is positive (treated > control after announce).

Why pre-registered:
- Outside-voice T2 (V3 plan review): an AIC race across 4 candidate
  shock dates (announce/trigger/opening/empirical-break) is garden-of-
  forking-paths. Per-event false-positive rate inflates ~4×; the "≥4 of
  6 pass at SOME date" criterion would fire under the null.
- The honest test fixes ONE anchor (announcement date) and one window
  (±3y) BEFORE any fitting. The result is what it is.

Implementation:
  1. Load events via v3.EventPanel; iterate v3_usable() events only.
  2. For each event, derive treated outcodes via v3.treated_weight_for
     (distance-decay weights, D12 fix). Sparsity cutoff at SPARSITY_CUTOFF.
  3. For each treated outcode:
     a. Compute monthly log-real price series via v3.deflate_to_real.
     b. Select matched control via v3.matched_control_for (single nearest
        neighbour by pre-period level + slope; same TfL TTWA preferred).
     c. Run v3.parallel_trends_test on the pre-period. If FAILS, flag
        and EXCLUDE from this event's aggregate.
     d. Run v3.did_step_test at the announce date, ±3y window, 1000
        permutations.
  4. Per-event aggregate: median step magnitude across treated outcodes,
     fraction with individual p<0.05.
  5. Cross-event aggregate: count events with median step > 0 AND a
     plurality (>50%) of treated outcodes individually significant.
  6. Compare to pre-registered pass condition.

Output: analysis/v3_formal_test.json — single pass/fail + per-event
detail + per-outcode detail.

Runtime: ~5-15 min on a M1 MacBook. Dominated by the per-outcode price-
series aggregation from m25_transactions_epc.parquet via DuckDB.
"""
import json
import sys
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v3

ROOT = Path(__file__).resolve().parent.parent
TXNS_EPC = ROOT / "data" / "m25_transactions_epc.parquet"
M25_PARQUET = ROOT / "data" / "m25.parquet"
CENTROIDS = ROOT / "data" / "outcode_centroids.json"
EVENTS = ROOT / "data" / "events.json"
CPI_CSV = ROOT / "data" / "cpi.csv"
# V3-1 output (announce anchor) — unchanged file path
OUT = ROOT / "analysis" / "v3_formal_test.json"
# V4-1 output (construction_visible anchor) — new file
OUT_V4 = ROOT / "analysis" / "v4_formal_test_construction.json"

# Anchor type — passed via CLI flag --anchor {announce,construction_visible}
# Defaults to "announce" for backwards compatibility with V3-1 result file.
import argparse

# Pre-registered parameters (lock these BEFORE running)
WINDOW_YEARS = 3        # ±3y around the chosen anchor date
N_PERMUTATIONS = 1000   # for the DiD step permutation test
N_EVENTS_REQUIRED = 4   # of 6 v3_usable events must pass for V3 to pass
INDIVIDUAL_SIGNIFICANCE_THRESHOLD = 0.05  # per-outcode p value

# Build monthly log-real price series per outcode. Use ALL PPD txns
# (post-1995, not just EPC-matched) so we have density in the pre-period
# for events with 2003-2010 announcements. EPC-matched is required for
# V2-2 model fit (price-per-sqm) but not for raw price-level trends.
MIN_TXNS_PER_MONTH = 1


def build_monthly_log_real_series(parquet_path: Path, cpi: dict,
                                   start_year: int = 1995):
    """
    For every outcode, return list[(year, month, log_real_price)] sorted.

    Aggregation: monthly MEDIAN of log(price) per outcode, then deflated
    by CPI to a 2020 base. Median is robust to the outlier-heavy upper tail
    of London property prices (a Mayfair sale can be ~10x median).
    """
    print(f"Building monthly log-real series from {parquet_path.name} ...")
    df = duckdb.sql(f"""
        SELECT outcode, year, month(date) AS month,
               median(ln(CAST(price AS DOUBLE))) AS log_median_price
        FROM '{parquet_path}'
        WHERE year >= {start_year}
          AND price IS NOT NULL AND price > 0
          AND outcode IS NOT NULL
        GROUP BY outcode, year, month(date)
        HAVING count(*) >= {MIN_TXNS_PER_MONTH}
        ORDER BY outcode, year, month
    """).df()
    print(f"  {len(df):,} (outcode, year, month) cells")

    series_by_oc = {}
    # Compute CPI ratio per (year, month) to deflate to 2020-July base
    base_cpi = cpi.get((2020, 7))
    if base_cpi is None:
        raise RuntimeError("CPI missing 2020-07 base; rebuild data/cpi.csv")

    for oc, grp in df.groupby("outcode"):
        rows = []
        for _, r in grp.iterrows():
            y, m = int(r["year"]), int(r["month"])
            cpi_now = cpi.get((y, m))
            if cpi_now is None or cpi_now == 0:
                continue
            log_real = r["log_median_price"] + np.log(base_cpi / cpi_now)
            rows.append((y, m, float(log_real)))
        if rows:
            series_by_oc[oc] = rows
    print(f"  {len(series_by_oc)} outcodes with at least one cell")
    return series_by_oc


def analyse_treated_outcode(treated_oc, weight, ev, series_by_oc,
                             pre_stats, used_controls, anchor_date):
    """
    Per-outcode analysis. Returns a dict with the per-outcode result, or
    None if matching/testing failed for this outcode.

    anchor_date: the date to test for a step — either ev.announce_date
    (V3-1) or ev.construction_visible_date (V4-1).
    """
    if treated_oc not in series_by_oc:
        return None
    treated_series = series_by_oc[treated_oc]
    if len(treated_series) < 24:
        return None

    control = v3.matched_control_for(
        treated_oc, ev, centroids={}, pre_series=pre_stats,
        exclude_outcodes=used_controls)
    if control is None:
        return None
    control_series = series_by_oc.get(control)
    if control_series is None or len(control_series) < 24:
        return None

    # Parallel-trends pre-period ends at the chosen anchor (announce vs
    # construction_visible). Pre-period parallel-trends is the DiD
    # identifying assumption — must hold up to the anchor date, not just
    # the announce date.
    pt = v3.parallel_trends_test(
        treated_series, control_series,
        pre_end_date=anchor_date)

    did = v3.did_step_test(
        treated_series, control_series,
        anchor_date=anchor_date,
        window_years=WINDOW_YEARS,
        n_permutations=N_PERMUTATIONS)

    return {
        "treated_outcode": treated_oc,
        "weight": float(weight),
        "matched_control": control,
        "parallel_trends": {
            "passes": pt["passes"],
            "p_value": pt["p_value"],
            "slope_diff": pt["slope_diff"],
        },
        "did_step": {
            "step_magnitude": did["step_magnitude"],
            "step_magnitude_pct": did["step_magnitude_pct"],
            "p_value": did["p_value"],
            "passes": did["passes"],
            "n_obs_pre": did["n_obs_pre"],
            "n_obs_post": did["n_obs_post"],
        },
        # Effective contribution: only individually-significant outcodes that
        # also pass parallel trends contribute to the per-event aggregate.
        "contributes": bool(pt["passes"] and did["passes"]),
    }


def analyse_event(ev, series_by_oc, pre_stats, centroids, anchor_type):
    """Per-event analysis: iterate treated outcodes, aggregate.

    anchor_type: "announce" or "construction_visible".
    """
    anchor_date = (ev.announce_date if anchor_type == "announce"
                   else ev.construction_visible_date)
    if anchor_date is None:
        print(f"\n=== {ev.id}: SKIPPED ({anchor_type} date is None) ===")
        return {
            "id": ev.id, "name": ev.name, "kind": ev.kind,
            "skipped": True, "skip_reason": f"no {anchor_type} date",
            "event_passes": False,
        }
    print(f"\n=== {ev.id} ({anchor_type} {anchor_date}) ===")
    weighted_oc = v3.treated_outcomes_for(ev, centroids)
    print(f"  treated outcodes (weight >= {v3.SPARSITY_CUTOFF}): "
          f"{len(weighted_oc)}")

    per_outcode = []
    used_controls = set()
    for treated_oc, w in sorted(weighted_oc.items(), key=lambda x: -x[1]):
        r = analyse_treated_outcode(
            treated_oc, w, ev, series_by_oc, pre_stats, used_controls,
            anchor_date)
        if r is None:
            continue
        per_outcode.append(r)
        used_controls.add(r["matched_control"])

    # Per-event aggregate (weighted by distance-decay weight)
    pt_passed = [r for r in per_outcode if r["parallel_trends"]["passes"]]
    contributors = [r for r in per_outcode if r["contributes"]]
    if pt_passed:
        steps = np.array([r["did_step"]["step_magnitude"] for r in pt_passed])
        weights = np.array([r["weight"] for r in pt_passed])
        # Weighted median (interpolated, robust)
        order = np.argsort(steps)
        cumw = np.cumsum(weights[order])
        median_idx = np.searchsorted(cumw, cumw[-1] / 2)
        median_step = float(steps[order][min(median_idx, len(steps)-1)])
        median_step_pct = float((np.exp(median_step) - 1) * 100)
    else:
        median_step = float("nan")
        median_step_pct = float("nan")

    n_total = len(per_outcode)
    n_pt_pass = len(pt_passed)
    n_contribute = len(contributors)
    plurality = n_contribute / max(n_pt_pass, 1)

    # Per-event pass: median step positive AND >50% of pt-passing outcodes
    # individually significant.
    event_passes = (
        n_pt_pass >= 3                  # need ≥3 outcodes with valid PT
        and median_step > 0
        and plurality > 0.5
    )

    return {
        "id": ev.id,
        "name": ev.name,
        "kind": ev.kind,
        "anchor_date": anchor_date,
        "anchor_type": anchor_type,
        "announce_date": ev.announce_date,
        "credibility_trigger_date": ev.credibility_trigger_date,
        "construction_visible_date": ev.construction_visible_date,
        "opening_date": ev.opening_date,
        "tfl_ttwa": ev.tfl_ttwa,
        "n_treated_outcodes_total": n_total,
        "n_treated_outcodes_pt_pass": n_pt_pass,
        "n_treated_outcodes_individually_significant": n_contribute,
        "median_step_magnitude_log": median_step,
        "median_step_magnitude_pct": median_step_pct,
        "plurality_significant": float(plurality),
        "event_passes": bool(event_passes),
        "per_outcode": per_outcode,
    }


def main():
    t0 = time.time()
    duckdb.sql("PRAGMA disable_progress_bar")

    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--anchor", choices=["announce", "construction_visible"],
        default="announce",
        help="Anchor date for the DiD step test. 'announce' is V3-1 default; "
             "'construction_visible' is the V4-1 hypothesis (per V1 Abbey Wood "
             "+ V3-2 dashboard findings).",
    )
    args = ap.parse_args()
    anchor_type = args.anchor
    out_path = OUT if anchor_type == "announce" else OUT_V4
    print(f"=== V3 formal test (anchor: {anchor_type}) → {out_path.name} ===\n")

    print("Loading CPI ...")
    cpi = v3.load_cpi(CPI_CSV)
    print(f"  {len(cpi)} months of CPI data")

    centroids = json.loads(CENTROIDS.read_text())["outcodes"]
    print(f"  {len(centroids)} outcode centroids")

    series_by_oc = build_monthly_log_real_series(
        M25_PARQUET, cpi, start_year=1995)

    # Pre-period stats for matched-control selection. Use the WHOLE pre-2010
    # period as the matching pre-period — wide enough to be stable across
    # events but constrained to the sample-split's break-detection era.
    print("Computing pre-period stats per outcode ...")
    pre_stats = v3.compute_pre_series_stats(series_by_oc, pre_end_date="2010-01-01")
    print(f"  {len(pre_stats)} outcodes with valid pre-period stats")

    # Load event panel and filter to v3_usable
    panel = v3.EventPanel.load(EVENTS)
    usable = panel.v3_usable()
    print(f"\nAnalysing {len(usable)} v3_usable events (pre-registered test, "
          f"anchor={anchor_type})")
    print(f"  pass condition: >= {N_EVENTS_REQUIRED} of {len(usable)} events "
          f"pass individually")

    event_results = []
    for ev in usable:
        try:
            event_results.append(
                analyse_event(ev, series_by_oc, pre_stats, centroids,
                              anchor_type))
        except Exception as e:
            print(f"  ERROR analysing {ev.id}: {type(e).__name__}: {e}")
            event_results.append({
                "id": ev.id, "error": f"{type(e).__name__}: {e}",
                "event_passes": False,
            })

    # ----- meta result -----
    n_events_pass = sum(1 for r in event_results if r.get("event_passes"))
    median_step_across_events = float(np.nanmedian(
        [r.get("median_step_magnitude_pct", float("nan"))
         for r in event_results]))

    overall_pass = (n_events_pass >= N_EVENTS_REQUIRED
                    and median_step_across_events > 0)

    print("\n" + "=" * 80)
    print(f"{'event':<35} {'n_oc':>5} {'n_sig':>6} {'med_step_%':>12}  pass?")
    print("-" * 80)
    for r in event_results:
        if r.get("error"):
            print(f"{r['id']:<35} ERROR: {r['error']}")
            continue
        pass_str = "PASS" if r["event_passes"] else "FAIL"
        ms = r.get("median_step_magnitude_pct")
        ms_str = f"{ms:+.2f}%" if ms is not None and not np.isnan(ms) else "n/a"
        print(f"{r['id']:<35} {r['n_treated_outcodes_pt_pass']:>5} "
              f"{r['n_treated_outcodes_individually_significant']:>6} "
              f"{ms_str:>12}  {pass_str}")
    print("=" * 80)
    print(f"\nMeta result:")
    print(f"  events passing:                        {n_events_pass} / "
          f"{len(event_results)} (need >= {N_EVENTS_REQUIRED})")
    print(f"  median step across events:             "
          f"{median_step_across_events:+.2f}%")
    print(f"  OVERALL: {'PASS' if overall_pass else 'FAIL'}")
    if overall_pass:
        print("  -> V3 finds evidence that announcement dates predict price steps.")
        print("     The tool can phrase its output as 'screen-and-flag, with")
        print("     evidence of an arbitrage window of N years average'.")
    else:
        print("  -> V3 does NOT find statistically significant arbitrage at")
        print("     announcement-date timing. Tool stays at screen-and-flag.")

    summary = {
        "schema_version": 1,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "test_specification": {
            "anchor": ("announcement_date" if anchor_type == "announce"
                       else "construction_visible_date"),
            "anchor_type": anchor_type,
            "window_years": WINDOW_YEARS,
            "n_permutations": N_PERMUTATIONS,
            "n_events_required": N_EVENTS_REQUIRED,
            "individual_significance_threshold": INDIVIDUAL_SIGNIFICANCE_THRESHOLD,
            "preregistered": True,
            "notes": (
                "Single pre-registered hypothesis per anchor. "
                "anchor=announce: V3-1 test (does the parliamentary announce "
                "predict a step?). anchor=construction_visible: V4-1 test "
                "(does the date construction became visible predict a step? — "
                "per V1 Abbey Wood + V3-2 dashboard finding that the actual "
                "step is at construction visibility, not announcement)."
            ),
        },
        "events_analysed": len(event_results),
        "events_passing": n_events_pass,
        "median_step_pct_across_events": median_step_across_events,
        "overall_pass": bool(overall_pass),
        "per_event": event_results,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2, default=float) + "\n")
    print(f"\nWrote {out_path.relative_to(ROOT)}  ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
