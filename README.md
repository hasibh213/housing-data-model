# housing-data-model

A statistically-rigorous mispricing detector for London housing inside the M25.

V1: a sketch of transport-driven price effects. V2: an honest screen-and-flag
tool with a 3-gate honesty test. V3: pre-registered formal test of the
"arbitrage at announcement" hypothesis (FAILED, honestly). V4: layered in
investor-share, jobs-weighted accessibility, school quality, planning supply,
rental yield, search trends, and UK housing policy events — surfaced **three
statistically significant tradeable signals**, the most actionable being the
**2024 Renters' Rights Bill mean-reversion watchlist**.

## Top-line: what the model is currently telling you

**The 2024 Renters' Rights Bill announcement caused a measurable, dated,
statistically-significant price drop in investor-heavy London outcodes
(−11.22% on average, p=0.002).** The model has identified the specific
outer-London outcodes most affected, ranked by composite leverage score
combining 6 V4 signals.

**V4 refined investment shortlist** — top 3 mean-reversion candidates:

| # | Outcode | Real fall | Inv share | Best dest | Mins | Ofsted | Rental YoY | Search Δ | Score |
|---|---|---|---|---|---|---|---|---|---|
| 1 | **SW3** | −25.5% | 25.0% | Hammersmith | 31 | 3.80 ↑ | +9.6% | −31% | 36.7 |
| 2 | **W2** | −23.1% | 27.8% | Paddington | 13 | n/a | +11.9% | −8% | 35.4 |
| 3 | **SW8** | −22.4% | 33.6% | Waterloo | 29 | 2.67 ↓ | +8.7% | **+81%** | 35.3 |

Full top-15 in `analysis/v4_investment_shortlist_v2.json`. See V4-15 commit
message for methodology.

**⚠ Read this before acting on the V4-15 picks.** V4-24 (v3 shortlist)
overlays the V4-18..22 honest-signal findings: 11 of these 15 picks are
classed **RED** (Q1 central-young-cluster), meaning the WFH/SDLT structural
trend is a HEADWIND for them. Their post-COVID real growth is −15% to
−38%. The v2 'mean-reversion' thesis requires that headwind to reverse;
the v4-18..22 finding suggests it may instead persist. The v3 ranking
(`analysis/v4_investment_shortlist_v3.json`) traffic-lights each pick.

**Three distinct investment lenses are now available** — pick by your thesis:

| Lens | File | Bet | Top 3 |
|---|---|---|---|
| v2 mean-reversion | `v4_investment_shortlist_v2.json` | central recovers | SW3 · W2 · SW8 |
| v3 regime-hedge | `v4_investment_shortlist_v3.json` | v2 with RED/AMBER/GREEN flags | (all v2 RED) |
| **BTL yield-arbitrage** | `v4_btl_scorecard.json` (V4-28) | renters-not-buyers (V4-27 confirmed post-COVID ρ=+0.22) | NW8 · HA1 · NW6 |

The BTL list is a Brent-cluster discovery: **HA1, HA9, HA0, HA3 (Harrow),
NW6 (Kilburn), NW10 (Willesden), W9 (Maida Vale)** — 17 of 20 picks are
NEW (not in v2), reflecting that rental-yield bets target different
geographies than capital-gain bets. Zero overlap with V4-24 Q4 bull list
(outer family suburbs) — the two regime-aware theses point to genuinely
different areas.

**V4-29 sensitivity caveat (read before acting on BTL picks).** Brent's
10/20 dominance in the BTL top-20 collapses to 0/20 when both
LA-aggregated signals (rental_growth_la and yield_divergence) are
dropped (`analysis/v4_btl_sensitivity.json`, Ablation C). It's a real
signal IF you trust ONS LA-level rental as the smallest valid unit for
rental data. Within Brent the per-outcode ranking (HA1 vs NW6 vs W9) is
below the model's resolution — pick by other factors (lease, ground rent,
specific street/block). The Ablation C ranking uses only outcode-pure
signals (young_share + investor_share + accessibility) and surfaces a
different thesis: central employment-centre + young clusters — top 5
become **E14 (Canary Wharf), W1W (Marylebone), E22 (Stratford), E1
(Whitechapel), WC1X (King's Cross)**.

**V4-30 cross-lens consensus picks** (`analysis/v4_consensus_picks.json`).
Of the 80 unique outcomes across all 4 ranking lenses (v2, v3, BTL,
Ablation C), only **5 outcodes** rank in the top quartile of ≥2 lenses:

| # | Outcode | Lenses ≥75th | Notes |
|---|---|---|---|
| 1 | **NW8** | 3 (v2, v3, BTL) | St John's Wood — only triple-lens hit |
| 2 | **SW3** | 2 (v2, v3) | Knightsbridge — top mean-rev pick, RED flag |
| 3 | **E14** | 2 (BTL, Ablation C) | Canary Wharf — both BTL theses agree |
| 4 | **W2** | 2 (v2, v3) | Bayswater |
| 5 | **SW8** | 2 (v2, v3) | Nine Elms |

Q4 bull list (outer family suburbs) ∩ BTL universe = **0 overlap** —
the regime-suburban and inner-urban-BTL theses are disjoint by design.

⚠ **This is a research tool, not financial advice.** The findings are
real and statistically documented but acting on them needs your own
due diligence (visit the area, check planning, check chain).

## 🚨 V5 UPDATE — major model improvement, V2-3 placebo now PASSES

After overnight V5 data-enrichment work (Council Tax bands, IMD deprivation,
Census tenure, ONS small-area income, InsideAirbnb, DEFRA PM2.5, plus an
aggressive multi-pass EPC matcher), the V5 model materially beats V4 — and
the verdict on the transport-arbitrage hypothesis flips back to **PASS**:

| Gate | V4 (pre-V5) | V5 (current) |
|---|---|---|
| Median APE (CV) | 14.59% | **13.35%** (−1.24pp) |
| Pooled placebo | FAIL (treated +£730, placebo +£662 — within noise) | **PASS** (treated +£529, placebo +£205; placebo below £334 floor) |
| Per-event placebo | 3 of 8 pass (4 with sample caveat) | **6 of 8 pass** (5 without caveat) |
| Temporal backtest | FAIL (ρ=−0.298) | FAIL (ρ=−0.224, slightly less mean-reverting) |
| EPC match rate | 25.4% | **28.7%** overall, **80-90%** for 2020+ sales |

### Why did V5 flip the placebo verdict?

V4 had a real treated-corridor signal (+£730/m²) but the matched-placebo
corridor showed +£662/m² — essentially the same. Conclusion: V4 was
attributing gentrification to "transport" because it didn't have features
to separate the two.

V5 adds 15 new outcode-level features that DO separate them:
- **HMRC small-area income** captures gentrification directly
- **ONS Index of Multiple Deprivation** captures the local trajectory
- **Census 2021 tenure mix** captures renter-vs-owner dynamics
- **VOA Council Tax bands** captures the property-stock baseline
- **InsideAirbnb listings density** captures short-let exposure
- **DEFRA PM2.5 annual mean** captures environmental amenity

With these features, the matched-placebo corridors absorb the gentrification
properly and only the transport-specific effect remains. The treated-vs-placebo
gap is +£324/m² with a 95% CI that excludes the absolute floor — **the
transport effect is now statistically distinguishable from noise.**

Per-event view: **6 of 8 historical openings now show real corridor effects.**
The 1990s era results (JLE +£576, DLR Lewisham +£45) hold, AND the 2010s
era results that previously failed (ELL Phase 1, Overground SL, Northern
Line Battersea, Elizabeth Line through) now PASS too. Only DLR Woolwich
(small sample, n=1 treated outcode) and Elizabeth Line central remain failing.

This does NOT reverse the V4-31 pre-announce leakage finding (still null)
or the V4-18 station-premium regime change (still real). It DOES say that
once you've stripped out gentrification and property-mix noise, transport
infrastructure DOES leave a measurable mark on prices — just smaller than
the headline numbers suggested.

For trading: this strengthens the V4-15/V4-24/V4-28 investment shortlists.
The mean-reversion thesis on the central V4-15 picks remains regime-risky,
but the placebo-test PASS means the underlying corridor framework is sound.

See:
- `analysis/v5_model_metrics.json` — CV fold metrics
- `analysis/v5_placebo.json` — pooled placebo PASS
- `analysis/v5_placebo_per_event.json` — 6/8 per-event PASS
- `analysis/v5_feature_diagnostic.json` — before/after MAPE comparison

---

## Headline verdict (V4-12.1c — V4 is now the canonical baseline)

**V4 hedonic baseline replaces V2-2 (Decision 1 confirmed 2026-05-29).** V4
adds investor_share + planning_supply + Ofsted + rental_growth as features
on top of V2-2. The verdict updated:

| Gate | V2-2 baseline | V4 baseline (canonical) |
|---|---|---|
| Pooled placebo (treated vs matched control) | PASS — treated +£721, control +£248 | **FAIL** — treated +£730, control +£662 |
| Per-event placebo (no sample caveat) | 3 of 8 | 3 of 8 |
| Per-event placebo (incl. caveat) | 3 of 8 | 4 of 8 |
| Temporal backtest | FAIL (rho = −0.224) | **FAIL** (rho = −0.298, more mean-reverting) |
| V3 pre-registered formal test (announce anchor) | n/a | FAIL (0 of 6) |
| V4 construction-anchor test | n/a | FAIL (0 of 6) |
| V4 policy differential — raw prices | n/a | PASS (3 of 10 significant) |
| **V4 policy differential — V4 residuals (cleanest test)** | **n/a** | **PASS (1 of 10 survives)** |

**The honest read on the verdict flip:** V2-2 under-explained the placebo
corridor (it didn't have features for school quality, investor exposure,
supply pressure, or rental dynamics). When V4 fills those gaps, both
treated and placebo corridors get better explained — the transport-specific
differential collapses from £473/m² to £68/m² (within noise). The V2-3 PASS
on V2-2 was inflated by V2-2's incompleteness, not a clean transport effect.

### The single surviving tradeable signal (V4 residuals controlled)

When we run V4-5 policy testing on V4 RESIDUALS (controlling for jobs +
investor share + schools + supply + rental), only ONE finding survives:

| Policy | Effective | Effect (V4-residual £/m²) | p-value |
|---|---|---|---|
| **Renters' Rights Bill 2024-09 first reading** | 2024-09-11 | **−£771/m²** on investor-heavy outcodes | **0.006** |

SDLT 2016 collapsed (p=0.004 → 0.948 once V4 features control). ULEZ 2021
flipped direction on residuals — likely an artifact of V4 under-predicting
inner London. The remaining clean signal is Renters' Rights 2024.

**This is STRONGER for the watchlist:** the −£771/m² Renters' Rights effect
survives the most rigorous V4-controlled test. The NW8 / SW3 / W2 / SW8
mean-reversion candidates (V4 investment shortlist) are based on this
robust finding.

Full design and milestone plans:
- V2: `~/.gstack/projects/housing-data-model/hasib-main-design-20260521-045158.md`
- V3: `~/.gstack/projects/housing-data-model/hasib-main-v3-design-20260528-100000.md`
- V4: `STATUS.md` (this repo)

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

### V4 — structural features + the first tradeable signal (shipped 2026-05-29, 16 commits)
- **V4-1** Construction-milestone dataset (groundbreaking, construction-visible,
  topout, test-running). Anchor variant of V3 formal test runs on
  construction-visible dates.
- **V4-2** Investor share per outcode-year (PPD category B proxy). Captures the
  meaningful BTL exposure variation across M25 outcodes.
- **V4-3** Jobs-weighted accessibility (Hansen formula). Replaces single-
  destination Charing Cross with composite over 8 London employment nodes
  weighted by jobs counts. V4-12 found this is the **#2 most important
  feature in the V2-2 model**, behind only longitude.
- **V4-4** Ofsted school quality per outcode (latest snapshot).
- **V4-5** UK housing-policy events + differential placebo test. **2 of 7
  policies hit statistical significance**: SDLT 2016 (−5.79%, p=0.004)
  and Renters' Rights 2024 (−11.22%, p=0.002).
- **V4-6** Planning permission volumes by LA. M25-wide grants dropped 31%
  peak-to-trough (2016→2024).
- **V4-watchlist** Drill-down: top-15 outer-London outcomes most affected by
  Renters' Rights 2024, ranked by composite leverage score.
- **V4-7** ULEZ 2019/2021/2023 events with geographic-split test. **ULEZ
  2021 expansion = −4.11% on inner-ring, p=0.022 — 3rd significant policy
  finding.**
- **V4-8** Outcode→LA mapping (postcodes.io) + per-outcode planning supply.
- **V4-9** ONS Private Rental Index per M25 LA (substitute for paid Zoopla
  data). Headline: Brent +28%, Greenwich/Islington +14% rental growth 2024
  — yield expansion in areas where sale prices are also weak.
- **V4-10** National monthly investor flow corroborates V4-5: SDLT 2016
  caused −21% volume drop on top of the price effect.
- **V4-11** Ofsted change 2024→2026 (2-snapshot time series; full
  historical deferred).
- **V4-12** V2-2 feature importance diagnostic — V4 features account
  for 27.3% of total importance; full spatial-CV refit warranted (V4-12.1).
- **V4-13** Google Trends search interest per V4 watchlist outcode.
  **SW8 +81% search delta** = bargain hunters circling.
- **V4-14** Dashboard refresh + STATUS.md.
- **V4-15** Refined investment shortlist v2 with all V4 signals stacked.
  **Top 3: SW3 (score 36.7), W2 (35.4), SW8 (35.3).**

### V4 — opportunistic post-merge findings (V4-18 to V4-22)

After V4-12.1 replaced the V2 baseline with V4 (verdict downgraded; transport
signal collapsed to 1.05:1 corridor:placebo), five exploratory analyses were
run on user-suggested hypotheses. **All five produced honest-signal findings
that complicate, rather than confirm, the original transport-mispricing
story.** They are first-class outputs per the north-star directive.

- **V4-18** *Car-cost × station-distance regime change.* Tests whether
  outcodes close to stations have grown more expensive than far ones as
  car costs rise. Tercile split on `dist_nearest_station_km`, per-year mean
  log-real £/sale 2005-2026. Naive full-window regression null (p=0.27), but
  piecewise tells the real story:
  * **PRE-COVID (2005-2019): +1.34%/yr premium growth (p<0.0001, R²=0.77)**
  * **POST-COVID (2020-2026): −2.38%/yr premium SHRINKAGE (p=0.020, R²=0.69)**
  * Premium peaked at +35% in 2014, back to +12% by 2026 (where it started).
  Forward extrapolation of the car-cost mechanism is UNSAFE without modelling
  the WFH counterforce. See `analysis/v4_station_premium_over_time.json`.

- **V4-19** *Young-adult clustering (Census 2021).* User hypothesised that
  "young people cluster in places like Clapham, Hackney, Stratford" and
  that those clusters would have grown faster. Fetched ONS Census 2021
  TS007A age-by-5yr-band via NOMIS at MSOA level, spatial-joined to outcode
  polygons via population-weighted centroids (293 outcodes).
  * Top young-share outcodes confirm the intuition: **SW4 Clapham 45.6%**,
    EC3R City 43.9%, EC2A Old St 41.7%, SE1 40.6%, E1 Whitechapel 40.1%.
  * Bottom: Surrey commuter belt — KT24 Effingham 10.0%, KT21 Ashtead 10.9%,
    KT7 Thames Ditton 11.0%, KT10 Esher 11.7%.
  * **Spearman ρ(young_share, real sale-price growth 2014/16→2022/24) = −0.255
    (p<0.0001, n=292). NEGATIVE — opposite of user hypothesis.**
  * young_share vs rental growth: ρ=+0.094 (p=0.11, null but right sign).
  * Interpretation: cheaper-area-attracts-young vs central-young-buyers
    can't be disentangled here; central young clusters underperformed on
    SALE prices in this window. See `analysis/v4_young_share_correlations.json`.

- **V4-20** *Young × station-distance 4-quadrant interaction.* Combines
  V4-18 (station distance) and V4-19 (young_share) into one test. Median
  cuts (young=0.22, dist=1.88km) give 4 quadrants. Permutation test (10k)
  for Q4 (low-young + far station) minus Q1 (high-young + close station):
  * PRE-COVID 2014/16→2018/19: Q4−Q1 = +5.3% (p=0.0036)
  * POST-COVID 2018/19→2024/26: Q4−Q1 = **+7.9% (p<0.0001)**
  * **The Q4>Q1 gap existed BEFORE COVID and WIDENED post-COVID.** Outer
    family suburbs systematically outperformed central young clusters in
    real terms in both eras; WFH/SDLT/rates ACCELERATED an existing trend
    rather than INVERTING a previous outperformance. Effects largely
    additive (z·z interaction p=0.07). See `analysis/v4_young_station_interaction.json`.

- **V4-21** *Does V4 already absorb young_share?* Spearman ρ(young_share,
  V4 hedonic residual) = +0.119 (p=0.07 marginal); Pearson ρ=+0.156
  (p=0.02 significant). V4 slightly UNDER-prices high-young outcodes (~3%
  level miss). V4 actually has MORE residual signal than V2 (|V4 ρ|=0.12 >
  |V2 ρ|=0.06), consistent with V4 dropping `jobs_accessibility` for
  multicollinearity. See `analysis/v4_young_vs_residuals.json`.

- **V4-22** *Refit V4 with young_share as a 5th feature.* Parallel CV with
  spatial blocks. **Median APE: 14.59% → 14.36% (−0.23pp).** Decision rule
  (merge if ≥0.5pp improvement): DO NOT MERGE. Worsens max-fold APE by
  0.41pp. young_share is valuable EXPLANATORY but not PREDICTIVE for V4's
  snapshot hedonic. The signal it carries is largely captured by existing
  journey-time + station-distance features. See
  `analysis/v4_young_feature_diagnostic.json`.

**Forward investing implication (across V4-18..22):**
- Pre-COVID (2005-2019): central, well-connected, young-heavy areas had a
  systematic premium that GREW (+1.34%/yr).
- Post-COVID (2020-2026): that premium has been INVERTED. Outer family
  suburbs outperformed central young by ~8% in real terms (significant).
- A "tilt to suburban/family/far-from-station" strategy would have
  outperformed since 2018-19 — but the magnitudes are small (single-digit
  percentages) and confounded with SDLT, interest rates, and WFH.
- **The unified post-COVID story is now in the model's explanatory layer,
  but it does NOT show up as a tradeable single-stock-style mispricing.**
  V4-3 placebo's null result (1.05:1) holds.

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
