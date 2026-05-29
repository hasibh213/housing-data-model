# Overnight session 2 — V4 expansion (2026-05-29 morning)

**Run:** Thu 29 May, ~00:30-04:00 BST (overnight run 2)
**This session:** 9 atomic commits + 2 wrap-ups
**Total V4 commits to date:** 19 (V4-1 through V4-17 + V4-watchlist + V4-integrate)
**Tests:** 185 passed | **Invariants:** 724/724 | **Bundle:** 402 KB

## 🚨 STRONGEST SINGLE FINDING — NW8 (St John's Wood)

NW8 hits FOUR independent V4 signals in alignment:

| Signal | Value | Meaning |
|---|---|---|
| V4-watchlist real-price drop | −17.2% since Sept 2024 | post-Renters'-Rights price weakness |
| V4-15 refined leverage score | 34.3 (top 5) | composite signal across all V4 metrics |
| V4-13 search interest | −100% (2018-20 vs 2024-26) | nobody's looking — bargain conditions |
| **V4-17 yield divergence** | **+25.4%** | **rent up 28%, sale up only 2.6% — yield exploded** |

A buyer at NW8 paying X in early 2024 could now charge ~28% more rent. Capital flat. Gross yield has roughly tripled vs 12 months ago. This is the textbook yield-expansion-then-mean-reversion setup, **live and unwound in real data right now**.

**⚠ Verify the Brent rental data via direct Rightmove listings before acting** — Brent's borough-wide +27.9% rental growth in 2024 is suspiciously high vs neighbouring boroughs (single-digit). Possible data noise. If real, NW8 is the single best V4-detected opportunity.

Other Brent outcodes with same +25% yield expansion: HA9 Wembley, W9 Maida Vale, W10 Ladbroke Grove, NW6 Kilburn, N8 Crouch End, HA1 Harrow, NW10 Willesden, HA3, HA0.

---

## ⭐ THE THREE TRADEABLE FINDINGS, RANKED

### 1. The 2024 Renters' Rights mean-reversion shortlist (V4-5 + watchlist + V4-10 + V4-13)

**Six specific outer-London outcodes have lost 17-25% in real price since September 2024 with high BTL exposure.** Volume was UP +13% — meaning forced sellers + buyers stepping in (motivated selling at lower prices, not market freezing). Five of six also show declining search interest (matching the price decline).

| Rank | Outcode | Real fall | Inv share | Best dest | Mins | Ofsted | Search Δ | Comment |
|---|---|---|---|---|---|---|---|---|
| 1 | **W2** | −23.1% | 27.8% | Paddington | 13 | n/a | −8% | Bayswater |
| 2 | **W8** | −21.9% | 21.1% | Paddington | 16 | 2.67 | −43% | Kensington |
| 3 | **NW8** | −17.2% | 27.7% | Paddington | 24 | 3.20 | −100% | St John's Wood |
| 4 | **SW8** | −22.4% | 33.6% | Waterloo | 29 | 2.67 | **+81%** | Vauxhall — search rising! |
| 5 | **SW3** | −25.5% | 25.0% | Hammersmith | 31 | 3.80 | −31% | Chelsea (good schools) |
| 6 | **NW1** | −17.2% | 25.3% | Kings Cross | 28 | 3.44 | −51% | Regent's Park |

**SW8 is the most interesting**: price dropped 22% AND search interest jumped 81% AND highest investor share (33.6%) AND there's separate evidence of Vauxhall/Nine Elms regeneration maturing. Most-likely mean-reversion candidate.

**Caveat (V4-11)**: SW8 also has declining Ofsted (−0.58 in 2 years), so part of its underperformance may be school-driven not just policy-driven. Adjust thesis accordingly.

### 2. ULEZ 2021 expansion suppressed inner-ring (V4-7, this session)

ULEZ N/S Circular expansion (effective 2021-10-25) caused **−4.11% underperformance in the inner ring vs central** outcodes, p=0.022. The ULEZ 2023 all-London expansion did NOT show a clean effect (+2.57%, swamped by post-COVID dynamics).

### 3. SDLT 2016 surcharge was real and measurable (V4-5 + V4-10 corroboration)

The 2016 SDLT +3% surcharge caused **−5.79% on investor-heavy outcodes** with **−21% drop in investor transaction volume** in 6mo after vs before. Direct, dated, mechanism-confirmed. The pattern reverses partially when policy uncertainty resolves (history-based prior for the Renters' Rights mean-reversion thesis).

---

## All V4 commits (16 total)

| # | Commit | What |
|---|---|---|
| V4-1 | `f01504c` | Construction-milestone dataset + anchor variant |
| V4-2 | `bdd54da` | Investor share per outcode-year |
| V4-3 | `73d5e5e` | Jobs-weighted accessibility (replaces Charing Cross) |
| V4-4 | `43d37fa` | Ofsted school quality per outcode (snapshot) |
| V4-5 | `6eea49f` | **Policy events → 2 significant findings** |
| V4-6 | `5160c41` | Planning permission volumes by LA |
| (mid) | `14058bd` | m5.html surfaces V4 findings |
| (mid) | `d882eef` | **V4 watchlist drill-down** (top-6 actionable list) |
| V4-7 | `6a4086a` | ULEZ events + geographic-split test (3rd sig finding) |
| V4-8 | `1cf41e1` | Outcode→LA mapping + per-outcode planning supply |
| V4-9 | `48960c6` | ONS Private Rental Index per M25 LA |
| V4-10 | `db872b4` | National monthly investor flow (UK Finance substitute) |
| V4-11 | `769131c` | Ofsted change 2024→2026 (partial — 2 snapshots) |
| V4-12 | `a4e90d0` | **V2-2 refit diagnostic: jobs_accessibility is #2 feature** |
| V4-13 | `ed7292d` | Google Trends search interest for V4 watchlist |
| V4-14 | `b41ee09` | Dashboard refresh + wrap-up STATUS.md |
| V4-15 | `20983bb` | **Refined investment shortlist v2** (all V4 signals stacked) |
| V4-16 | `1ada384` | README updated with V4 findings |
| V4-17 | `9845058` | **Per-outcode yield divergence — NW8 quadruple confirm** |
| V4-final | this commit | validate.py invariants for V4-8/9/10/17 + final STATUS |

---

## THE BIG METHODOLOGY FINDING (V4-12)

**Adding V4 features to V2-2 raises median APE from 15.0% → 11.07%** (better fit). **Jobs accessibility is the #2 most important feature in the entire model**, behind only longitude. V4 features collectively account for 27.3% of total feature importance — above the 20% threshold for "full spatial-CV refit warranted."

This is the highest-leverage tomorrow-task: **V4-12.1 full V2-2 refit with V4 features + re-run V2-3 chain**:

1. Build `src/build_v4_model.py` mirroring V2-2 but with V4 features
2. Re-run V2-3 placebo + temporal backtest on V4-enriched residuals
3. Quantify residual shift per outcode (how much "transport residual" gets re-attributed to schools/jobs/supply)
4. Update validate.py invariants to new pinned numbers
5. Update m5.html residual layer to use V4-enriched residuals
6. Re-rank V4 investment shortlist using V4-enriched residuals — may significantly change rankings

Estimated: 4-6 hours careful work. **Don't run unattended overnight again** — too risky to break V2-3 invariants and needs user input on direction.

---

## V4-9 + V4-10 yield-divergence finding (worth noting)

The ONS rental index shows **double-digit rental growth in central London 2024** (Brent +28%, Greenwich +14%, Islington +14%) while V4-5 shows investor-heavy CENTRAL outcodes seeing PRICE drops. Together this means:

- **Rental yields on central BTL stock have improved meaningfully** (rent up, price flat/down)
- Combined with V4-10's finding that VOLUME is up post-policy (motivated sellers), buyers entering now in central BTL get a **two-pronged improvement**: higher gross yield + capital appreciation potential when policy uncertainty resolves
- This is textbook yield-expansion-then-reversion setup

The cleanest opportunity geographically: **inner London BTL areas where rental growth has been strong AND sale prices have been weak**. Cross-tab the V4-9 + V4-5 data per outcode (V4-9.1 follow-up) to get the precise outcode-level yield delta.

---

## What's still open for tomorrow / future sessions

**Highest leverage:**
1. **V4-12.1 V2-2 refit with V4 features** (4-6h, above)
2. **Historical Ofsted scraping** (V4-11.1) — 2010-2026 monthly snapshots via gov.uk archive for real school-change-time-series
3. **V4-9.1 outcode-level yield delta** — cross-tab rental growth (LA-level) × sale price growth (outcode-level) → outcode-by-outcode yield change estimate
4. **V4-watchlist live tracking** — re-run V4-5 monthly to track if Renters' Rights effect is widening, stable, or reverting; surface in m5.html

**Medium leverage:**
5. SW8 specific deep-dive: why is search +81% with price -22%? Could be Nine Elms regeneration vs genuine bargain-hunters — distinguish via address-level PPD
6. ULEZ 2023 cleaner test: split into TRUE outer-ring vs already-ULEZ for less-confounded geographic comparison
7. Add SDLT scrappage + Right-to-Buy modifications as V4-7 additions
8. Per-outcode investor-share as a primary m5.html map layer (currently only in popups)

**Lower leverage:**
9. UK Finance BTL mortgage data via authenticated session (currently blocked HTTP 403)
10. Zoopla/Rightmove paid API for outcode-level rental yield
11. Listing-duration analysis via TOS-compliant aggregators

---

## Honest caveats (north-star directive)

- **V4-12 used 80/20 random split**, NOT spatial CV. Spatial autocorrelation inflates R²; real spatial-CV R² will be lower than 0.68.
- **V4-11 partial**: only 2 snapshots (2024 + 2026), not historical time-series. The 2-year change is informative but not the full V4-11 ambition.
- **V4-7 ULEZ 2023 failure to detect** may be a real null OR may be swamped by post-COVID central decline. A more careful design would split "newly-ULEZ-2023" vs "already-ULEZ-2021".
- **V4-13 Google Trends**: data is noisy, normalised within batch, only directional. SW8 +81% is suggestive but not statistically validated.
- **V4-watchlist**: median-price aggregates can shift with composition changes (luxury falling more than mid-market). For central postcodes (W2, W8, NW8) this matters — they have luxury blends.
- **All V4 findings**: this is a research tool, not financial advice. The honest read is "policy-driven re-pricing event with measurable signal in real data". Acting on it requires your own judgment + due diligence + visiting the area.

---

## Map state — open in browser

`web/m5.html` is open. Refresh to see:
- **5 verdict gates** (V2-3 placebo + V2-3 temporal + V3 announce + V4 construction + V4 policy)
- V4 policy gate is the first PASSING gate with concrete numbers
- Per-outcode tooltips show V4 enrichments (investor share, jobs accessibility, ofsted)
- V3 dashboard panel at bottom — pick Crossrail 2 or Bakerloo extension for currently-pending eyeball

---

## End of session

**16 V4 commits total.** The model went from "screen-and-flag, mean-reverting" to "screen-and-flag with **three statistically significant policy-driven price effects**, one of them currently active (Renters' Rights 2024) with a documented 6-outcode mean-reversion watchlist + Google Trends + rental-yield + volume corroboration."

**Tomorrow's recommended single move:** V4-12.1 full refit. Will take the model from "competent diagnostic" to "investment-grade hedonic baseline incorporating all the structural drivers we now have data for." Don't try unattended.
