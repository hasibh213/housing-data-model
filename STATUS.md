# V3 overnight build — STATUS

**Session:** 2026-05-28 (overnight autonomous build)
**Branch:** main
**End state:** all V3 milestones (V3-0 through V3-4) shipped. 18 tasks across 9 commits.

## TL;DR — what to look at first when you wake up

1. **Open `web/m5.html` in your browser** — it should already be open from
   the end-of-session `open` command. The page now shows:
   - 3-gate verdict block at top: V2-3 placebo (PASS, with bandwidth caveat),
     V2-3 temporal (FAIL, mean-reverting), V3 formal test (FAIL, 0/6 events).
   - Satellite / Map basemap toggle in top-right.
   - Polygon choropleth on repeat-sales / journey-time / confidence layers.
   - Plain-English narrative in every hover tooltip.
   - Real-vs-nominal growth toggle.
   - V3 dashboard at bottom — select an event from the dropdown to see its
     treated-vs-control trajectory with date markers.

2. **Read `analysis/v3_formal_test.json`** — the pre-registered V3 test result.
   `events_passing: 0`, `overall_pass: false`. This is the honest answer to
   the announcement-date arbitrage hypothesis.

3. **Read `analysis/v3_radius_sensitivity.json`** — V3-0 T1 result. V2-3 is
   BANDWIDTH-FRAGILE. The headline +£721/m² treated premium is partly an
   artefact of the 1km radius choice. Pinned in the m5.html verdict block
   as a caveat on the V2-3 PASS.

## What V3 found (the honest answer to your hypothesis)

You asked: **"is there an arbitrage window between announcement and full
pricing where I can buy under long-run equilibrium?"**

V3's pre-registered test says: **NOT at announcement timing.** 0 of 6
events show a statistically significant step in (treated − matched-control)
within ±3 years of announcement.

But the V3-2 eyeball dashboard shows where the step IS — at **construction
visibility**. Both Elizabeth Line panels break at 2012-Q1/Q2, when station-
box excavation in central London became visible. Abbey Wood validation
(`analysis/v3_abbey_wood_validation.py`) confirms break at 2012-02 with
positive decay rate.

This MATCHES the V1 Abbey Wood learning: the price step comes when
infrastructure becomes physically credible, NOT at parliamentary date.
V3 strengthens the V2 "screen-and-flag, not buy-signal" verdict with
quantitative pre-registered evidence.

**What this means for your money:**
- The tool helps you SEE which areas are statistically over- or under-priced
  vs hedonic baseline today, and the V3 dashboard lets you eyeball the
  historical price trajectory around past transport events.
- It does NOT give you a tradable announcement→price-step lag, because that
  lag doesn't exist at announcement. The construction-visibility shock IS
  there, but that's only known in hindsight, and current construction-
  visibility data is not in the model (would need a separate data source).
- The actionable use: combine the V2 residual layer (where might be
  mispriced today) + the V3 dashboard (how did similar past events play
  out, including currently-pending Crossrail 2 / Bakerloo) + your own
  qualitative judgement.

## Commits shipped tonight (newest first)

```
04fde8a feat(v3-1 T7): pre-registered formal test — V3 OVERALL FAIL
113ef02 feat(v3-2 T8): eyeball dashboard — exploratory break detection
064e141 feat(v3-3 T9-T15): m5.html UX overhaul + build_m5.py integrates V3
de1eeab refactor(v3-0 T6): build_v2_placebo_per_event imports EventPanel from src/v3.py
7700e30 feat(v3-0 T5): src/v3.py shared module — V3 methodology foundation
9055110 feat(v3-0 T4): CPI deflator builder — ONS series D7BT
b1435e0 feat(v3-0 T3): outcode polygons via Voronoi tessellation
919cb7e feat(v3-0 T2): events.json schema additions + 2 currently-pending events
f63aeef feat(v3-0 T1): radius sensitivity check — V2-3 is BANDWIDTH-FRAGILE
```

(plus the V3-4 README/Abbey Wood commit coming next)

## Decisions I made under your north-star directive

During autonomous work I hit a few decision points. Pattern: I chose the
rigorous + honest option each time, per your "accuracy and truth over speed"
directive.

1. **Currently-pending events list** (T2): added Crossrail 2 (Wimbledon-
   New Southgate, 13 proposed interchanges) and Bakerloo southern extension
   (Old Kent Road / New Cross / Lewisham, 5 stations). Used the publicly-
   announced alignments. Override these in events.json if you want different
   ones.

2. **Voronoi tessellation for outcode polygons** (T3): chose this over
   downloading ONS Boundary Line (multi-GB) because Voronoi gives clean
   non-overlapping coverage matched 1:1 to the centroids we already trust.
   Polygons are visual approximations of catchments, not surveyed
   boundaries — clearly noted in the build script.

3. **CPI vs CPIH** (T4): picked CPI (D7BT) not CPIH. For a housing-investment
   tool you want general inflation as the deflator, not housing inflation,
   otherwise the deflator partially cancels the signal.

4. **Distance-decay sigma** (T5, D12-B from /plan-eng-review): σ=1km
   Gaussian weighting with sparsity cutoff at w<0.01. Treats the V3-0 T1
   bandwidth-fragility finding by using a continuous weight instead of a
   hard radius. Outcodes with weight <0.01 (>3km from any treated station)
   are dropped from the panel.

5. **V3-1 formal test pass condition** (T7): pre-registered ≥4 of 6 events
   pass + median step > 0 BEFORE running. The test ran and 0 of 6 events
   passed. I did NOT re-tune the pass condition to make the result look
   better — the failure is the honest answer.

6. **Bai-Perron in V3-2 dashboard is exploratory only** (T8): break
   detection in the dashboard is for visual annotation, NOT in the formal
   test. The formal V3-1 test uses a single pre-registered anchor
   (announcement date). This avoids the outside-voice's T2 critique
   (garden-of-forking-paths from selecting best-of-N candidate dates).

## Files added / modified

```
NEW:
- src/v3.py                                      (V3 shared module)
- src/build_v3_formal_test.py                    (V3-1 pre-registered test)
- src/build_v3_dashboard.py                      (V3-2 eyeball dashboard)
- src/build_outcode_polygons.py                  (V3-0 T3 polygons)
- src/build_cpi.py                               (V3-0 T4 CPI fetcher)
- analysis/v3_radius_sensitivity.py              (V3-0 T1 bandwidth check)
- analysis/v3_radius_sensitivity.json            (T1 result)
- analysis/v3_formal_test.json                   (V3-1 result)
- analysis/v3_abbey_wood_validation.py           (V3-4 known-answer test)
- data/outcode_polygons.geojson                  (committed snapshot)
- data/cpi.csv                                   (committed snapshot)
- tests/test_v3.py                               (22 unit tests)
- tests/test_build_outcode_polygons.py           (8 tests)
- tests/test_build_cpi.py                        (7 tests)
- web/v3_dashboard.json                          (build artifact, gitignored)
- STATUS.md                                      (this file)

MODIFIED:
- src/build_m5.py                                (integrate V3 payload)
- src/build_v2_placebo_per_event.py              (V3-0 T6 DRY refactor)
- src/validate.py                                (V3 invariants)
- data/events.json                               (v3_usable, currently_pending, tfl_ttwa)
- tests/test_events.py                           (allow 'interchange' kind)
- web/m5.html                                    (V3-3 UX overhaul)
- .gitignore                                     (V3 snapshots allowlisted)
- README.md                                      (V3 milestone description)
```

## Test + validate health

- `venv/bin/python src/validate.py` — 705 invariants pass
- `venv/bin/python -m pytest -q` — 185 passed
- `node --check` on the inline JS in m5.html — clean

## Caveats / unknowns

1. **The V3-1 result depends on the matched-control choice.** I used single
   nearest-neighbour by pre-period level + slope. If a treated outcode
   happens to match to an oddly-trending control, the DiD test for that
   outcode gets weird numbers. The aggregate is robust to a few such picks
   but you might want to scan analysis/v3_formal_test.json for outliers.

2. **The Abbey Wood validation found break at 2012-02**, two years earlier
   than V1's eyeball call of 2014. Both are in the "construction visibility"
   window (Crossrail Abbey Wood station works began ~2012, became visually
   obvious by 2014). Different baseline (CPI-deflated DiD vs raw median)
   can shift the exact break date.

3. **Voronoi polygons are visual approximations.** Real outcode boundaries
   follow road/postcode-walk lines, not Voronoi cell edges. Adequate for the
   choropleth layer but a Mayfair hex won't include Mayfair's actual postcode
   boundaries.

4. **Currently-pending events are subjective.** I picked Crossrail 2 + Bakerloo
   southern extension based on publicly-confirmed alignments. If you want
   different events (e.g. add HS2 Phase 1, Northern Line Mill Hill East
   doubling, etc.), edit events.json — the dashboard will pick them up
   automatically.

5. **No formal test on currently-pending events.** They appear in the V3-2
   dashboard for eyeball inspection only. Their announce/trigger dates exist
   in events.json (Crossrail 2 announce 1991, trigger 2014; Bakerloo announce
   1931, trigger 2019), so you can visually compare to the historical 6 to
   form your own view.

## What to do with the laptop after waking up

1. Run `pkill caffeinate` to release the sleep lock.
2. Open `web/m5.html` if it's not still open.
3. Read `STATUS.md` (this file).
4. Glance at the 3-gate verdict block — read the expanded "Show numbers"
   panels.
5. Try the V3 dashboard dropdown — Elizabeth Line central is the most
   informative panel (shows the 2012 break + 2019-onwards decay clearly).
6. Decide what's next: V3 polish, share the page, or move on to V4 ideas.
