# housing-data-model

An infrastructure-driven mispricing detector for London housing inside the M25.

The thesis: transport improvements raise nearby house prices on a predictable lag,
and some areas are not yet priced in because the improvement is a long-term play.
The worked example is Crossrail 2's planned southwest branch to Epsom and Ewell.

This is not another house-price visualizer. The wedge is forward: measure how
many years before a transport project opens the price premium actually appears
in transaction data, then apply that lag to announced future projects to find
areas the market has not caught up with.

## Headline verdict (V3)

**Screen-and-flag tool, not buy-signal.** Three honesty gates:

| Gate | Result | What it means |
|---|---|---|
| V2-3 pooled placebo | PASS (with bandwidth-fragile caveat) | Treated areas sit +£721/m² above hedonic baseline; matched-control corridor +£248/m². The 1km radius choice is bandwidth-fragile (±62% swing across 0.5–2km). |
| V2-3 temporal backtest | FAIL | Spearman rho = −0.224 between current residual decile and future appreciation — residuals are mean-reverting, NOT predictive of future returns. |
| V3 pre-registered formal test | FAIL (0 of 6 events pass) | Tested whether announcement dates predict a step in (treated − matched-control) within ±3y. They don't — consistent with the V1 Abbey Wood finding that the actual price step comes at construction-visibility (~6-7y after announce), not at the parliamentary date. |

The honest read: there IS some price-around-infrastructure effect, but it
arrives at construction-visibility, not at announcement, and there is no
forecastable residual you can trade on today.

Full design and milestone plan:
- V2: `~/.gstack/projects/housing-data-model/hasib-main-design-20260521-045158.md`
- V3: `~/.gstack/projects/housing-data-model/hasib-main-v3-design-20260528-100000.md`

## Status

V1–V3 built.

### V1 — sketch (shipped 2026-05-21)
- **Assignment** (Abbey Wood lag eyeball test): transport premium is real, appeared
  as a step in 2014 — about 8 years before the 2022 Elizabeth Line opening and
  6 years AFTER the 2008 Crossrail Act. **Keyed to construction-visibility, NOT
  to the parliamentary announcement date.**
- **M1** Epsom corridor: matched-control DiD. `src/build_m1.py`, `web/index.html`.
- **M2** Lag model: lag is 4-8y pre-opening but clean experiments are scarce.
  `src/build_m2.py`.
- **M3** M25-wide forward map: `src/build_m3.py`, `web/m3.html`.
- **M4** Time machine: `src/build_m4.py`, `web/m4.html`.

### V2 — investment-grade screening tool (shipped 2026-05-27)
- **V2-0** Foundation: `src/ppd.py` shared module, M25 parquet, validate.py.
- **V2-1** EPC join + 8-event panel. Point-in-time EPC selection (no future-EPC
  contamination).
- **V2-2** GBT valuation model with spatial CV blocks (verde BlockKFold in
  British National Grid).
- **V2-3** Honesty gate: pooled placebo passes (with caveat — see V3-0 below),
  per-event 3/8 pass, temporal backtest fails. Verdict: screen-and-flag.
- **V2-4** TfL Journey Planner journey-time matrix.
- **V2-5** Consolidated map + Case-Shiller repeat-sales index.

### V3 — honest test of the arbitrage hypothesis (shipped 2026-05-28)
- **V3-0** Foundation:
  - T1 — **1km radius sensitivity check**: V2-3 result is BANDWIDTH-FRAGILE.
    Treated mean residual swings from +£429 to +£858/m² across 0.5-2.0 km
    radius choices (±62.5% swing). The hard 1km cutoff has been replaced
    in V3 with a continuous Gaussian distance-decay weight (σ=1km).
  - T2 — events.json schema: v3_usable flag (6 events post-PPD-start),
    currently_pending flag (Crossrail 2 + Bakerloo southern extension added),
    tfl_ttwa zone per event.
  - T3 — `data/outcode_polygons.geojson` via Voronoi tessellation of outcode
    centroids. 334 polygons, 87KB, 100% coverage.
  - T4 — `data/cpi.csv` from ONS series D7BT (CPI all-items). Foundation of
    every V3 real-growth number.
  - T5 — `src/v3.py` shared module: EventPanel, distance-decay weighting,
    matched-control selection (single nearest-neighbour, NOT full synthetic
    control — outside-voice T3 caught that as overfitting at n=6),
    parallel-trends test, DiD step test, Bai-Perron break detection
    (exploratory only), decay-on-delay fit.
  - T6 — Refactored `build_v2_placebo_per_event.py` to import EventPanel
    from src/v3.py (DRY). V2-3 numbers unchanged.
- **V3-1** Pre-registered formal test:
  - Single hypothesis (pre-registered, NOT fishy AIC race across candidate
    dates): "Does the announcement date predict a step in (treated −
    matched-control) within ±3y?"
  - Pass condition: ≥4 of 6 events show p<0.05 AND median step > 0.
  - **RESULT: 0 of 6 events pass. Median step +1.06%. FAIL.**
  - Honest answer to "is there an announcement-date arbitrage window": no.
- **V3-2** Eyeball dashboard:
  - Per-event panels for 6 historical + 2 currently-pending events
    (Crossrail 2, Bakerloo extension).
  - Each panel: treated mean / matched-control mean / difference series,
    with exploratory Bai-Perron break markers + decay-on-delay diagnostic.
  - Headline finding: breaks cluster around CONSTRUCTION VISIBILITY dates,
    not parliamentary announcement dates. Both Elizabeth Line panels break
    at 2012-Q1/Q2 — exactly when Crossrail station-box excavation became
    visible. The formal test (anchored on announcement) correctly fails;
    the dashboard shows where the steps actually are.
- **V3-3** UX overhaul:
  - Satellite basemap toggle (Esri World Imagery, no API key).
  - Outcode polygon choropleth (replaces V2 point markers).
  - Plain-English narrative templates per layer.
  - Real-vs-nominal growth toggle (CPI deflation via display layer).
  - Verdict panel restructure: 3 parallel gates with pass/fail badges,
    plain-English headlines, expandable numbers. No gate stacking
    (V2-3 and V3 test different questions).
  - Per-event Chart.js mini-chart in the V3 dashboard panel.
- **V3-4** Re-validation:
  - Abbey Wood known-answer test (`analysis/v3_abbey_wood_validation.py`):
    Bai-Perron found break at 2012-02 (2 years before V1's 2014 eyeball
    call, both in the construction-visibility window); decay rate positive;
    formal announce-anchor test correctly fails. V3 methodology
    qualitatively consistent with V1 Abbey Wood learning.
  - validate.py: 705 invariants (V2 numbers pinned + V3 invariants).
  - pytest: 185 passed.

Next: deploy the maps to a public URL — see [DEPLOY.md](DEPLOY.md).

## Data setup

The dataset is HM Land Registry Price Paid Data, free under the Open Government
Licence v3.0. It is not committed (5+ GB). To fetch it:

```sh
mkdir -p data
curl -L --fail -o data/pp-complete.csv \
  https://price-paid-data.publicdata.landregistry.gov.uk/pp-complete.csv
```

The file is a headerless CSV, ~31M rows back to 1995. Column order:
transaction id, price, date, postcode, property type, old/new, duration,
PAON, SAON, street, locality, town, district, county, PPD category, record status.

## Project layout

```
data/            HM Land Registry Price Paid Data (gitignored)
assignment/      The Abbey Wood lag eyeball test
analysis/        Milestone 2 lag-model output (chart + json)
src/             Data pipelines — build_m1 / build_m2 / build_m3
web/             Interactive maps — index.html (corridor), m3.html (M25-wide)
```

## Environment

```sh
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Running the pipelines

```sh
# V1 pipelines
venv/bin/python src/build_m1.py      # Epsom corridor
venv/bin/python src/build_m2.py      # lag model (also writes analysis/)
venv/bin/python src/build_m3.py      # M25-wide map
venv/bin/python src/build_m4.py      # time machine

# V2 pipelines (run in order)
venv/bin/python src/build_parquet.py                      # M25 parquet
venv/bin/python src/build_epc_parquet.py                  # EPC parquet
venv/bin/python src/build_m25_transactions_epc.py         # join
venv/bin/python src/build_outcode_centroids.py            # outcode centroids
venv/bin/python src/build_outcode_station_distance.py     # haversine
venv/bin/python src/build_outcode_journey_time.py         # TfL Journey Planner
venv/bin/python src/build_v2_model.py                     # GBT valuation
venv/bin/python src/build_v2_residual_surface.py          # residual hexes
venv/bin/python src/build_v2_spreg.py                     # spreg secondary
venv/bin/python src/build_v2_placebo.py                   # pooled placebo
venv/bin/python src/build_v2_placebo_per_event.py         # per-event placebo
venv/bin/python src/build_v2_temporal_backtest.py         # temporal backtest
venv/bin/python src/build_v2_repeat_sales.py              # repeat-sales index

# V3 pipelines (run after V2)
venv/bin/python src/build_outcode_polygons.py             # Voronoi polygons
venv/bin/python src/build_cpi.py                          # ONS CPI fetch
venv/bin/python analysis/v3_radius_sensitivity.py         # V3-0 T1 critical check
venv/bin/python src/build_v3_formal_test.py               # V3-1 pre-registered test
venv/bin/python src/build_v3_dashboard.py                 # V3-2 dashboard
venv/bin/python analysis/v3_abbey_wood_validation.py      # V3-4 reality check

# Final bundle (inlines all data into the web/ pages)
venv/bin/python src/build_m5.py                           # assemble V3 payload
venv/bin/python src/validate.py                           # 705-invariant gate
venv/bin/python src/bundle.py                             # inline into HTML
```

The `web/` pages are self-contained — open `web/index.html`, `web/m3.html`,
`web/m4.html`, or `web/m5.html` (the V3 consolidated map) straight from disk,
no server needed. The maps need WebGL; without it each page degrades to a
clean data table.

## Honesty about what the tool does and does NOT do

It DOES:
- Show areas where median £/m² is statistically over or under a hedonic-baseline
  prediction (V2-2 residual surface).
- Show real (CPI-deflated) annualised growth per outcode.
- Show journey-time minutes to Charing Cross peak-hour.
- Show per-event price trajectory (treated vs matched control) for 8 events
  including 2 currently-pending.
- Honestly report the V2-3 + V3 honesty-gate results, including the
  bandwidth-fragility caveat on the V2-3 pooled placebo result.

It does NOT:
- Predict future prices.
- Recommend buying or selling.
- Claim the announcement-date arbitrage hypothesis is true. V3-1 explicitly
  tested it and found 0 of 6 events pass the pre-registered criterion.
- Account for transaction costs, stamp duty, financing, rental yield, or
  any other component of total return on a property investment.

The tool is a screening aid for an investor who plans to combine its outputs
with their own qualitative judgement. It is NOT regulated financial advice.
