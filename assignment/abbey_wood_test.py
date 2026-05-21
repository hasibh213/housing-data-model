#!/usr/bin/env python3
"""
Abbey Wood lag eyeball test — Milestone 1 prerequisite.

Question: did the Elizabeth Line produce a measurable, lagged house-price
premium at Abbey Wood, and if so, when did it start relative to the opening?

Method: a natural experiment. Abbey Wood (SE2), Belvedere (DA17) and Erith
(DA8) all sat on the same North Kent line and are adjacent. Abbey Wood got the
Elizabeth Line terminus in 2022; Belvedere and Erith did not. If Abbey Wood
pulls away from its neighbours, and the divergence begins before the May 2022
opening, the lag thesis has a pulse.

Read off the output:
    U = the eventual treated / control price-ratio gap (the service-upgrade premium)
    L = how many years before opening the gap started widening (the lag)

Data: HM Land Registry Price Paid Data (data/pp-complete.csv). Filtered to
category-A sales of existing (not new-build) properties, so the post-2016
Abbey Wood new-build boom does not contaminate the signal.

Caveat worth knowing: an Elizabeth Line extension to Ebbsfleet via Belvedere
and Erith has been discussed for years. If the market priced any of that in,
the controls are slightly contaminated and the measured gap is a lower bound.
"""

from pathlib import Path

import duckdb
import matplotlib

matplotlib.use("Agg")  # headless: render to file, no display needed
import matplotlib.pyplot as plt

# --- config ---------------------------------------------------------------
DATA = Path(__file__).resolve().parent.parent / "data" / "pp-complete.csv"
OUT = Path(__file__).resolve().parent / "abbey_wood_lag.png"

TREATED = "SE2"               # Abbey Wood — got the Elizabeth Line
CONTROLS = ["DA17", "DA8"]    # Belvedere, Erith — same old line, no Elizabeth Line
YEAR_MIN, YEAR_MAX = 2000, 2024

EVENTS = {
    2008: "Crossrail Act",
    2009: "Construction starts",
    2022: "Elizabeth Line opens",
}

# HM Land Registry Price Paid Data column order (the file has no header row).
PPD_NAMES = [
    "transaction_id", "price", "date", "postcode", "property_type",
    "old_new", "duration", "paon", "saon", "street", "locality",
    "town", "district", "county", "ppd_category", "record_status",
]

# --- query ----------------------------------------------------------------
outcodes = [TREATED] + CONTROLS
outcode_sql = ", ".join(f"'{o}'" for o in outcodes)
names_sql = "[" + ", ".join(f"'{n}'" for n in PPD_NAMES) + "]"

query = f"""
SELECT
    CAST(substr(date, 1, 4) AS INTEGER)   AS year,
    split_part(postcode, ' ', 1)          AS outcode,
    median(CAST(price AS BIGINT))         AS median_price,
    count(*)                              AS n
FROM read_csv('{DATA}', header = false, all_varchar = true, names = {names_sql})
WHERE split_part(postcode, ' ', 1) IN ({outcode_sql})
  AND ppd_category = 'A'           -- standard sales only, drop repossessions / bulk
  AND old_new = 'N'                -- existing properties only, strip the new-build boom
  AND CAST(substr(date, 1, 4) AS INTEGER) BETWEEN {YEAR_MIN} AND {YEAR_MAX}
GROUP BY 1, 2
ORDER BY 1, 2
"""

print(f"Scanning {DATA.name} ({DATA.stat().st_size / 1e9:.1f} GB) with DuckDB ...")
raw = duckdb.sql(query).df()

# --- shape ----------------------------------------------------------------
price = raw.pivot(index="year", columns="outcode", values="median_price")
count = raw.pivot(index="year", columns="outcode", values="n")

# Control = equal-weight mean of the two control-area medians.
price["control"] = price[CONTROLS].mean(axis=1)
price["ratio"] = price[TREATED] / price["control"]

# --- readout --------------------------------------------------------------
baseline = price.loc[YEAR_MIN:2007, "ratio"].mean()  # pre-Crossrail-Act baseline
ratio_at_open = price.loc[2022, "ratio"]
ratio_latest = price.loc[YEAR_MAX, "ratio"]

print("\n=== Abbey Wood (SE2) vs controls (DA17 Belvedere, DA8 Erith) ===")
print("Median price of EXISTING (non-new-build) category-A sales, by year.\n")
report = price[[TREATED, "DA17", "DA8", "control", "ratio"]].copy()
report.columns = ["SE2", "DA17", "DA8", "control_mean", "SE2/control"]
for c in ["SE2", "DA17", "DA8", "control_mean"]:
    report[c] = report[c].map(lambda v: f"{v:,.0f}" if v == v else "-")
report["SE2/control"] = price["ratio"].map(lambda v: f"{v:.3f}" if v == v else "-")
report["n(SE2)"] = count[TREATED].map(lambda v: f"{v:,.0f}" if v == v else "-")
print(report.to_string())

thin = count[count < 30].stack()
if not thin.empty:
    print(f"\nWARNING: {len(thin)} area-year cells have fewer than 30 sales "
          "(median may be noisy in those years).")

print("\n--- KEY READOUT ---")
print(f"Pre-Crossrail-Act baseline ratio ({YEAR_MIN}-2007): {baseline:.3f}")
print(f"Ratio at opening (2022):                            {ratio_at_open:.3f}")
print(f"Ratio latest ({YEAR_MAX}):                              {ratio_latest:.3f}")
swing = (ratio_latest / baseline - 1) * 100
print(f"=> Abbey Wood moved {swing:+.1f}% relative to its untreated neighbours.")
print("   That swing is a first read of U (the service-upgrade premium).")
print("   The year the ratio line starts climbing is a first read of L (the lag).")

# --- chart ----------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 11), sharex=True)
fig.suptitle("Abbey Wood vs untreated neighbours — Elizabeth Line lag test",
             fontsize=15, fontweight="bold")

# Panel 1: median price lines.
ax1.plot(price.index, price[TREATED] / 1000, marker="o", lw=2.4,
         color="#c1121f", label="Abbey Wood (SE2) — got Elizabeth Line")
ax1.plot(price.index, price["DA17"] / 1000, marker="s", lw=1.6,
         color="#457b9d", label="Belvedere (DA17) — control")
ax1.plot(price.index, price["DA8"] / 1000, marker="^", lw=1.6,
         color="#1d3557", label="Erith (DA8) — control")
ax1.set_ylabel("Median price, existing homes (£000s)")
ax1.legend(loc="upper left")
ax1.grid(alpha=0.3)

# Panel 2: treated / control ratio — the actual lag signal.
ax2.plot(price.index, price["ratio"], marker="o", lw=2.4, color="#c1121f")
ax2.axhline(baseline, ls=":", color="grey",
            label=f"pre-Act baseline {baseline:.3f}")
ax2.set_ylabel("Abbey Wood price / control price")
ax2.set_xlabel("Year of sale")
ax2.legend(loc="upper left")
ax2.grid(alpha=0.3)

# Event markers on both panels.
for ax in (ax1, ax2):
    for yr, label in EVENTS.items():
        ax.axvline(yr, ls="--", color="black", alpha=0.55, lw=1.1)
    ax.set_xlim(YEAR_MIN, YEAR_MAX)
ymax = (price[TREATED] / 1000).max()
for yr, label in EVENTS.items():
    ax1.text(yr + 0.15, ymax * 0.98, label, rotation=90,
             va="top", ha="left", fontsize=9, alpha=0.75)

fig.tight_layout(rect=(0, 0, 1, 0.97))
fig.savefig(OUT, dpi=150)
print(f"\nChart written to {OUT}")
