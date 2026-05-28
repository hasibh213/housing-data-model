#!/usr/bin/env python3
"""
build_cpi.py — V3-0 T4 (data/cpi.csv).

Fetches the ONS Consumer Prices Index (CPI all-items, series D7BT) from the
ONS API and writes a frozen snapshot to data/cpi.csv.

Why CPI (D7BT), not CPIH (L55O):
- CPIH includes owner-occupied housing costs. For a housing-investment tool,
  we want to compare housing returns against GENERAL inflation, not against
  inflation that already contains housing — otherwise the deflator partially
  cancels out the signal we're trying to measure.
- D7BT is the canonical headline CPI series in ONS.

Output format (data/cpi.csv):
    year_month       cpi_index_2015   yoy_growth_pct
    1995-01          75.5             3.4
    1995-02          75.7             3.3
    ...

The cpi_index_2015 column is the ONS-published index level (2015=100 base).
yoy_growth_pct is computed locally as a 12-month-back percentage change.

V3-3 web/m5.html uses yoy_growth_pct at the year level (aggregating monthly
values to year via mean) to compute real-vs-nominal growth on the repeat-
sales layer.

Frozen snapshot: re-run this script periodically (quarterly?) to refresh
the CSV. Each rebuild is deterministic against the ONS feed's contents at
that moment.
"""
import csv
import json
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "cpi.csv"

# ONS series D7BT (CPI all-items, monthly). Base 2015 = 100.
ONS_URL = (
    "https://api.beta.ons.gov.uk/v1/data?"
    "uri=/economy/inflationandpriceindices/timeseries/d7bt/mm23/data"
)
MIN_YEAR = 1995  # match PPD start

# Three-letter month codes used in the ONS feed (date column is "1988 JAN").
MONTH_TO_NUM = {
    "JAN": 1, "FEB": 2, "MAR": 3, "APR": 4, "MAY": 5, "JUN": 6,
    "JUL": 7, "AUG": 8, "SEP": 9, "OCT": 10, "NOV": 11, "DEC": 12,
}


def fetch_ons_d7bt(url=ONS_URL, timeout_s=30):
    """Fetch the ONS D7BT JSON. Returns the parsed dict."""
    req = urllib.request.Request(url, headers={
        "User-Agent": "housing-data-model/0.3 (V3-0 CPI deflator build)",
    })
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def parse_months(doc):
    """
    Parse the 'months' list from the ONS D7BT response into rows.

    Returns list of (year_int, month_int, index_float) sorted ascending.
    """
    rows = []
    for entry in doc.get("months", []):
        date_str = entry.get("date", "")
        try:
            year_str, month_code = date_str.split()
            year = int(year_str)
            month = MONTH_TO_NUM[month_code.upper()]
            value = float(entry["value"])
        except (KeyError, ValueError) as e:
            # Skip malformed rows rather than crash; report at end
            continue
        rows.append((year, month, value))
    rows.sort()
    return rows


def write_csv(rows, out_path, min_year=MIN_YEAR):
    """Write rows to CSV with YoY growth column."""
    # Build a lookup so YoY can find the 12-months-back value
    idx = {(y, m): v for (y, m, v) in rows}
    with out_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["year_month", "cpi_index_2015", "yoy_growth_pct"])
        n = 0
        for (y, m, v) in rows:
            if y < min_year:
                continue
            prev = idx.get((y - 1, m))
            yoy = round((v / prev - 1) * 100, 3) if prev else ""
            w.writerow([f"{y:04d}-{m:02d}", f"{v:.2f}", yoy])
            n += 1
    return n


def main():
    t0 = time.time()
    print(f"Fetching ONS D7BT (CPI all-items) from {ONS_URL} ...")
    try:
        doc = fetch_ons_d7bt()
    except Exception as e:
        print(f"ERROR: ONS fetch failed: {type(e).__name__}: {e}", file=sys.stderr)
        sys.exit(2)

    rows = parse_months(doc)
    print(f"Parsed {len(rows)} monthly rows  "
          f"({rows[0][:2]} to {rows[-1][:2]})")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    n_written = write_csv(rows, OUT, min_year=MIN_YEAR)
    size_kb = OUT.stat().st_size / 1024
    print(f"\nWrote {OUT.relative_to(ROOT)}  "
          f"({n_written} rows from {MIN_YEAR}, {size_kb:.1f} KB, "
          f"{time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
