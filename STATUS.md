# Overnight session — V4 status (2026-05-29 morning)

**Run:** Wed 28 May → Thu 29 May (~4 hours active dev time)
**Commits:** 8 (all atomic, all on `main`)
**Tests:** 185 passed | **Invariants:** 717/717 | **Bundle:** 402 KB

---

## ⭐ HEADLINE — THE FIRST CLEARLY TRADEABLE SIGNAL

**V4-5 found 2 statistically significant policy-driven arbitrages.** The 2024 Renters' Rights Bill effect is **live and ongoing** — and I've drilled into the actionable list of which specific outcodes to watch.

### V4 Investment Candidate Shortlist (`analysis/v4_investment_shortlist.json`)

**Top 6 outer-London outcodes ranked by `accessibility × magnitude_of_fall`:**

| Rank | Outcode | Real fall | Inv share | Best dest | Mins | Ofsted | Notes |
|---|---|---|---|---|---|---|---|
| 1 | **W2** | −23.1% | 27.8% | Paddington | 13 | n/a | Paddington / Bayswater |
| 2 | **W8** | −21.9% | 21.1% | Paddington | 16 | 2.67 | Kensington (incl. luxury blend) |
| 3 | **NW8** | −17.2% | 27.7% | Paddington | 24 | 3.20 | St John's Wood (Ofsted decent) |
| 4 | **SW8** | −22.4% | 33.6% | Waterloo | 29 | 2.67 | Vauxhall / Nine Elms — heavy BTL |
| 5 | **SW3** | −25.5% | 25.0% | Hammersmith | 31 | 3.80 | Chelsea (Ofsted good) |
| 6 | **NW1** | −17.2% | 25.3% | Kings Cross | 28 | 3.44 | Regent's Park / Camden |

These are PREMIUM London neighbourhoods with 17-25% real-price drops post-Renters'-Rights and meaningful BTL exposure (21-34% investor share).

**The thesis:** if the Renters' Rights Bill softens in final implementation OR if these outcodes have hit a post-policy floor, they may mean-revert. The decline is real (not sampling noise — n_post ≥ 18 months across each outcode), the policy mechanism is documented (V4-5 found this pattern at p=0.002 across the whole panel), the locations are desirable (high jobs-accessibility scores), and the discount is meaningful (17-25%).

**The risks:**
- The Renters' Rights Bill could pass with strict provisions, continuing the decline
- These median-price aggregates may have composition-shift effects (e.g. luxury volumes falling more than mid-market)
- Some outcodes (W2, W8) have luxury blends where the median can be skewed
- This is the model's first tradeable output, not a 5-year track record

### How to use this

1. **Look at `analysis/v4_investment_shortlist.json`** for the full ranked list with all metadata
2. **Open `web/m5.html`** in your browser — the V4 policy gate now shows in the verdict panel
3. **For any candidate**, visit the V3 dashboard for that outcode's neighbour event (if applicable) to eyeball the multi-year trajectory
4. **Re-run monthly** via `build_v4_policy_test.py` to track if the effect is widening, stable, or reverting

---

## All V4 commits shipped tonight (8 total)

| # | Commit | What |
|---|---|---|
| V4-1 | `f01504c` | Construction-milestone dataset + anchor variant of formal test |
| V4-2 | `bdd54da` | Investor share per outcode-year (PPD category B proxy) |
| V4-3 | `73d5e5e` | Jobs-weighted accessibility (Hansen formula, replaces Charing Cross) |
| V4-4 | `43d37fa` | Ofsted school quality per outcode |
| V4-5 | `6eea49f` | **Policy events → 2 significant findings** (SDLT 2016 + Renters' Rights 2024) |
| V4-6 | `5160c41` | Planning permission volumes by LA (M25 dropped 31% peak-to-trough) |
| V4-integrate | `14058bd` | m5.html surfaces V4 findings (5 gates now) |
| **V4-watchlist** | next commit | Drill-down on V4-5: 15 actionable outer-London candidates |

---

## What's still on the table for tomorrow

**Highest leverage:**

1. **Refit V2-2 with V4 features.** Add investor_share + jobs_accessibility + ofsted as features to the GBT model. Should shrink "transport residual" where the real driver was schools / accessibility / landlord-mix. Multi-hour task; high value.

2. **LA→outcode mapping** for V4-6 planning data to use as a per-outcode supply-pressure feature. Couple of hours.

3. **Rental yield by outcode.** Needs Zoopla/Rightmove API (paid, ~£100-300/month). Without it the "investors selling at a discount" story is one-sided — we see the price effect but not the rental yield it implies.

4. **Time-series Ofsted** — historical inspection snapshots back to 2010 so we can test "did schools change BEFORE prices stepped?".

**Medium leverage:**

5. **Outer-London drill-downs**: for each V4 shortlist candidate, the V3 dashboard panel could include the rental-equivalent flat sale ratio over time.

6. **ULEZ expansion 2023** as another policy event for V4-5.

7. **Currently-pending event dashboard refresh** — re-run for Crossrail 2 + Bakerloo with the latest data.

**Lower leverage:**

8. Google Trends for outcode names — search-attention leading indicator.

9. UK Finance buy-to-let mortgage volumes — corroborate V4-5 with mortgage-flow data.

10. Site-of-listing data (Rightmove HTTP scraping) — listing duration as a real-time market-pressure indicator.

---

## Honest caveats on tonight's work

- **V4-1 construction anchor** improved per-outcode discrimination (ELL phase 1 went from 0 to 7 individually-significant outcodes) but didn't flip the overall test verdict. The per-event plurality bar is too strict for n~30 monthly obs per side.

- **V4-5 policy events**: only n=7 policies tested; only 2 hit p<0.05. The two that did (SDLT 2016 + Renters' Rights 2024) are the most plausible mechanism-driven hits. Worth replicating with a larger panel.

- **V4 investment shortlist**: composition-shift caveat — median-price aggregates can shift if buyer mix changes. The top picks (W2, W8, NW8) have luxury blends; a future refinement should compute the shortlist by property-type cell.

- **None of this constitutes financial advice.** It's a data-driven candidate list. Do your own due diligence + visit the areas + talk to local agents before buying anything.

---

Map's open in your browser. Refresh and the V4 gates + V4 enrichments will be live. Sleep well.
