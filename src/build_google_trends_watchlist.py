#!/usr/bin/env python3
"""
build_google_trends_watchlist.py — V4-13 (data/google_trends_watchlist.csv).

Fetches Google Trends interest-over-time for V4 watchlist outcodes
("[OUTCODE] property") to test if search attention is a leading indicator
of price moves.

NOT a precise instrument — Google Trends data is:
  - Normalised to 0-100 within each query batch (not directly comparable
    across batches)
  - Rate-limited by Google (TrendReq library handles backoff, slow)
  - Noisy at the per-outcode level for less-searched terms

For V4-13 overnight purposes: best-effort. Limited to top V4 watchlist
outcodes + a couple of comparison terms. Document caveats.

Output: data/google_trends_watchlist.csv
  date, outcode, interest_score (0-100 scale, normalised within fetch batch)
"""
import csv
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "google_trends_watchlist.csv"

# Top V4 watchlist outcodes (from analysis/v4_investment_shortlist.json)
WATCHLIST = ["W2", "W8", "NW8", "SW8", "SW3", "NW1",
             "TW8", "DA18", "NW4", "IG4"]

TIMEFRAME = "2018-01-01 2026-04-30"

def main():
    t0 = time.time()
    from pytrends.request import TrendReq
    pytrends = TrendReq(hl="en-GB", tz=0)

    # Batches of up to 5 keywords per build_payload (pytrends limit)
    all_rows = []
    batches = [WATCHLIST[i:i+3] for i in range(0, len(WATCHLIST), 3)]
    print(f"Fetching {len(WATCHLIST)} outcodes in {len(batches)} batches of <=3 ...")
    for i, batch in enumerate(batches, 1):
        kws = [f"{oc} property" for oc in batch]
        print(f"  Batch {i}/{len(batches)}: {kws}")
        try:
            pytrends.build_payload(kw_list=kws, timeframe=TIMEFRAME, geo="GB")
            df = pytrends.interest_over_time()
            if df.empty:
                print(f"    Got empty result, skipping")
                continue
            for _, row in df.iterrows():
                date = row.name.strftime("%Y-%m-%d")
                for kw in kws:
                    oc = kw.split()[0]
                    all_rows.append({"date": date, "outcode": oc,
                                      "interest_score": int(row[kw])})
            time.sleep(2)  # polite rate-limiting
        except Exception as e:
            print(f"    ERROR: {type(e).__name__}: {e}")
            print(f"    Skipping batch — partial data only")
            continue

    print(f"\nTotal rows: {len(all_rows)} ({len(set(r['outcode'] for r in all_rows))} outcodes)")
    if not all_rows:
        print("No data fetched — Google Trends may have rate-limited. Try again later.")
        return

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["date", "outcode", "interest_score"])
        w.writeheader()
        w.writerows(all_rows)
    size_kb = OUT.stat().st_size / 1024
    print(f"\nWrote {OUT.relative_to(ROOT)}  "
          f"({len(all_rows)} rows, {size_kb:.1f} KB, {time.time()-t0:.1f}s)")

    # Summary per outcode: 2024-2026 mean vs 2018-2020 mean
    from collections import defaultdict
    by_oc_2018 = defaultdict(list)
    by_oc_2024 = defaultdict(list)
    for r in all_rows:
        y = int(r["date"][:4])
        if 2018 <= y <= 2020:
            by_oc_2018[r["outcode"]].append(r["interest_score"])
        elif 2024 <= y <= 2026:
            by_oc_2024[r["outcode"]].append(r["interest_score"])

    print(f"\nV4 watchlist outcodes — search attention shift (2018-20 vs 2024-26):")
    for oc in WATCHLIST:
        if oc in by_oc_2018 and oc in by_oc_2024:
            m_old = sum(by_oc_2018[oc]) / len(by_oc_2018[oc])
            m_new = sum(by_oc_2024[oc]) / len(by_oc_2024[oc])
            pct = ((m_new / m_old) - 1) * 100 if m_old else 0
            print(f"  {oc:6s}  2018-20 mean: {m_old:5.1f}  2024-26: {m_new:5.1f}  Δ={pct:+5.1f}%")


if __name__ == "__main__":
    main()
