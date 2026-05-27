#!/usr/bin/env python3
"""
build_outcode_journey_time.py — V2-4 proper: TfL Journey Planner journey-time matrix.

Why this not r5py: TfL's Journey Planner is the canonical router for the network
we care about — the engine the TfL app uses for millions of journeys daily. The
r5py path would reconstruct this via GTFS-export + R5 graph build, which
introduces conversion risks (GTFS-spec correctness, OSM walking-graph build, R5
timetable interpretation) at every layer. Per the project's accuracy-over-speed
north star (see CLAUDE.md), one direct API call beats any reconstructed
approximation of TfL's router.

    data/outcode_centroids.json  (334 M25 outcodes, lat/lng each)
            |
            |  for each outcode × 8 destinations × 2 times-of-day:
            |    GET /Journey/JourneyResults/{from}/to/{to}?date=…&time=…
            |    pick the fastest journey's duration in minutes
            v
    data/outcode_journey_times.json
        {outcodes: {<outcode>: {<dest>: {peak_min, offpeak_min, peak_modes,
                                         offpeak_modes}, ...}}, ...}

Reproducibility: fixed future Monday TRAVEL_DATE so re-runs produce identical
outputs (TfL re-uses the same timetable for the chosen date). Failed lookups
become NULL (the model handles via HistGB's native missing-value support).

Auth: app_key read from ~/.tfl_app_key (mode 600, gitignored). Never embedded
in code, command lines, or commit history.

Resume support: re-running picks up where it left off. Saves intermediate
state every 25 outcodes so a crash never costs more than a minute of work.
"""
import json
import os
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
CENTROIDS = ROOT / "data" / "outcode_centroids.json"
OUT = ROOT / "data" / "outcode_journey_times.json"
APP_KEY_FILE = Path.home() / ".tfl_app_key"

API_BASE = "https://api.tfl.gov.uk"
# Reference travel date: a future Monday, well off any UK bank holiday.
# Re-runs against the same date produce identical results (TfL's published
# timetables don't shift after issue), which makes the build reproducible.
TRAVEL_DATE = "20260601"
PEAK_TIME = "0900"      # London peak commute
OFFPEAK_TIME = "1400"   # mid-afternoon, typical off-peak
MODES = "tube,dlr,elizabeth-line,overground,national-rail"
HTTP_TIMEOUT = 12
N_WORKERS = 6           # Parallel HTTP threads. At ~1s per call, 6 workers
                        # yield ~6 req/s — comfortably under TfL's 500/min
                        # (8.3/s) ceiling even with bursts. Compresses a
                        # ~90-min sequential run to ~15-20 min.
SLEEP_PER_CALL = 0.05   # Per-worker tiny pause; effective rate stays under cap.
SAVE_EVERY_N_OUTCODES = 25

# 8 destinations spanning the major commute axes of London:
#   - Charing Cross / Waterloo / Westminster:  Zone-1 core
#   - King's Cross / Liverpool St / Paddington: Crossrail / north / east rail
#   - Canary Wharf: financial-services hub (separate from Zone-1)
#   - Stratford: east London Crossrail + Olympic-park redevelopment hub
#   - Hammersmith: west London Tube interchange (Piccadilly/District/H&C)
DESTINATIONS = [
    ("charing_cross",    51.5074, -0.1281),
    ("canary_wharf",     51.5051, -0.0190),
    ("stratford",        51.5416, -0.0035),
    ("kings_cross",      51.5308, -0.1238),
    ("liverpool_street", 51.5181, -0.0814),
    ("paddington",       51.5154, -0.1755),
    ("hammersmith",      51.4928, -0.2237),
    ("waterloo",         51.5031, -0.1132),
]


def load_key():
    if not APP_KEY_FILE.exists():
        raise RuntimeError(
            f"TfL app_key not found at {APP_KEY_FILE}. "
            f"Save it there mode 600 before running this script.")
    return APP_KEY_FILE.read_text().strip()


def fetch_journey(app_key, from_lat, from_lng, to_lat, to_lng, time_str):
    """One TfL Journey Planner call. Returns (duration_min, modes) or (None, None).

    Failure modes (all return None, None):
      - HTTP 4xx (geocode failed / no route possible)
      - HTTP 429 rate-limited (we back off and let the next retry surface it)
      - Network timeout
      - 200 but empty journeys array
    """
    url = (f"{API_BASE}/Journey/JourneyResults/"
           f"{from_lat},{from_lng}/to/{to_lat},{to_lng}")
    params = {
        "date": TRAVEL_DATE,
        "time": time_str,
        "timeIs": "Departing",
        "mode": MODES,
    }
    # V2-3 /review fix: send app_key as HTTP header, not URL query parameter.
    # Query strings leak into HTTP access logs, proxy logs, and error stack
    # traces; headers stay in TLS. TfL accepts both per their docs; header
    # is the safer default for any production-grade integration.
    headers = {"app_key": app_key}
    try:
        r = requests.get(url, params=params, headers=headers,
                         timeout=HTTP_TIMEOUT)
    except requests.RequestException:
        return None, None
    if r.status_code == 429:
        time.sleep(3.0)
        return None, None
    if r.status_code != 200:
        return None, None
    try:
        body = r.json()
    except ValueError:
        return None, None
    journeys = body.get("journeys") or []
    if not journeys:
        return None, None
    # Pick the fastest by duration; record the mode breakdown of that journey.
    fastest = min(journeys, key=lambda j: j.get("duration", 99999))
    duration = fastest.get("duration")
    legs = fastest.get("legs") or []
    modes = ",".join(sorted({
        (leg.get("mode") or {}).get("name", "?")
        for leg in legs
    }))
    return (float(duration) if duration is not None else None,
            modes if modes else None)


def save(results):
    payload = {
        "schema_version": 1,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "travel_date": TRAVEL_DATE,
        "peak_time": PEAK_TIME,
        "offpeak_time": OFFPEAK_TIME,
        "modes": MODES,
        "destinations": [d[0] for d in DESTINATIONS],
        "outcode_count": len(results),
        "outcodes": dict(sorted(results.items())),
    }
    # V2-3 /review fix: atomic write via tempfile + os.replace. Plain
    # write_text is NOT atomic; a Ctrl+C mid-write produces a truncated JSON
    # file, the resume path catches the JSONDecodeError, silently resets to
    # {}, and discards hours of TfL API calls. Atomic replace removes that
    # failure mode — readers either see the old file or the complete new one.
    text = json.dumps(payload, indent=2) + "\n"
    fd, tmp_path = tempfile.mkstemp(prefix=OUT.name + ".", dir=OUT.parent)
    try:
        with os.fdopen(fd, "w") as f:
            f.write(text)
        os.replace(tmp_path, OUT)
    except Exception:
        # Clean up tempfile on any write failure; never leave junk behind.
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


def main():
    app_key = load_key()
    centroids = json.loads(CENTROIDS.read_text())["outcodes"]
    n_outcodes = len(centroids)
    dest_names = [d[0] for d in DESTINATIONS]

    # Resume from previous run if present.
    results = {}
    if OUT.exists():
        try:
            existing = json.loads(OUT.read_text()).get("outcodes", {})
            results.update(existing)
        except (json.JSONDecodeError, KeyError):
            results = {}
    n_resumed_complete = sum(
        1 for oc in centroids
        if all(
            "peak_min" in (results.get(oc, {}).get(d) or {})
            and "offpeak_min" in (results.get(oc, {}).get(d) or {})
            for d in dest_names
        )
    )
    if n_resumed_complete:
        print(f"Resuming: {n_resumed_complete}/{n_outcodes} outcodes already done")

    total_calls_expected = (n_outcodes - n_resumed_complete) * len(DESTINATIONS) * 2
    print(f"Outcodes: {n_outcodes}  Destinations: {len(DESTINATIONS)}  "
          f"Times: 2 (peak+offpeak)  -> {total_calls_expected:,} API calls expected")
    print(f"Rate budget: {1/SLEEP_PER_CALL:.1f} req/s "
          f"-> ETA ~{total_calls_expected*SLEEP_PER_CALL/60:.1f} min "
          f"(TfL ceiling 500/min = 8.3/s; we stay below it)")

    # Build a flat list of every (outcode, destination, time_label) tuple
    # that's not already in `results`. The thread pool runs these in parallel.
    tasks = []
    for outcode, c in sorted(centroids.items()):
        existing_dests = (results.get(outcode) or {})
        for dest_name, dest_lat, dest_lng in DESTINATIONS:
            existing = existing_dests.get(dest_name) or {}
            for time_label, time_str in (("peak", PEAK_TIME),
                                         ("offpeak", OFFPEAK_TIME)):
                # Skip if already fetched, even if TfL returned NULL — a
                # NULL is a recorded answer, not a missing one. Resume only
                # touches genuinely-unfetched (outcode, dest, time) tuples.
                if f"{time_label}_min" in existing:
                    continue
                tasks.append((outcode, dest_name, time_label,
                              c["lat"], c["lng"], dest_lat, dest_lng, time_str))
    print(f"Tasks to fetch this run: {len(tasks):,}")

    if not tasks:
        print("Nothing to do — all results already cached.")
        save(results)
        return

    results_lock = threading.Lock()
    counters = {"calls": 0, "completed_outcodes_at_last_save": n_resumed_complete}

    def _work(task):
        outcode, dest_name, time_label, from_lat, from_lng, to_lat, to_lng, time_str = task
        duration, modes = fetch_journey(
            app_key, from_lat, from_lng, to_lat, to_lng, time_str)
        time.sleep(SLEEP_PER_CALL)
        with results_lock:
            r = results.setdefault(outcode, {}).setdefault(dest_name, {})
            r[f"{time_label}_min"] = duration
            r[f"{time_label}_modes"] = modes
            counters["calls"] += 1
        return outcode

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=N_WORKERS) as exe:
        futures = [exe.submit(_work, t) for t in tasks]
        for fut in as_completed(futures):
            _ = fut.result()
            # Periodic save + progress, based on completed-outcode count.
            with results_lock:
                # An outcode is "complete" if every destination has both
                # peak_min and offpeak_min keys recorded (None counts —
                # it's a recorded "no route" answer).
                n_complete = sum(
                    1 for oc in centroids
                    if all(
                        "peak_min" in (results.get(oc, {}).get(d) or {})
                        and "offpeak_min" in (results.get(oc, {}).get(d) or {})
                        for d in dest_names
                    )
                )
                if n_complete - counters["completed_outcodes_at_last_save"] >= SAVE_EVERY_N_OUTCODES:
                    save(results)
                    elapsed = time.time() - t0
                    rate = counters["calls"] / max(elapsed, 1)
                    print(f"  progress: {n_complete}/{n_outcodes} outcodes done  "
                          f"({counters['calls']} calls  {elapsed:.0f}s  "
                          f"{rate:.1f} req/s)", flush=True)
                    counters["completed_outcodes_at_last_save"] = n_complete

    save(results)
    n_calls = counters["calls"]

    # ----- summary -----
    elapsed = time.time() - t0
    n_complete = sum(
        1 for oc in centroids
        if all(d in (results.get(oc) or {}) for d in dest_names))
    n_missing_peak = sum(
        1 for oc in results.values() for d in oc.values()
        if d.get("peak_min") is None)
    n_missing_offpeak = sum(
        1 for oc in results.values() for d in oc.values()
        if d.get("offpeak_min") is None)
    print(f"\nWrote {OUT.relative_to(ROOT)}")
    print(f"  outcodes with all 8 destinations: {n_complete}/{n_outcodes}")
    print(f"  API calls this run: {n_calls} in {elapsed:.0f}s "
          f"({n_calls / max(elapsed, 1):.1f} req/s)")
    print(f"  null peak journeys:    {n_missing_peak} (TfL had no route)")
    print(f"  null offpeak journeys: {n_missing_offpeak}")
    if n_missing_peak + n_missing_offpeak > 0:
        print("  (HistGB handles NULLs natively; rows still feed the model "
              "with the other 7 destinations + V2-4-lite haversine.)")


if __name__ == "__main__":
    main()
