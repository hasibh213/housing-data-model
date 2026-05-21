#!/usr/bin/env python3
"""
validate.py — milestone V2-0. The build's invariant gate.

Run before bundle.py. It asserts a checklist of invariants on the data
artifacts; if any fails, the build stops loudly here rather than shipping a
corrupt number to the live site. v1 had no such gate — QA caught bad data only
after deploy, and the whole product is a number a user might act on.

Deliberately a flat checklist, not a framework. v2 milestones add their own
checks here as new artifacts appear (the residual surface, the placebo result,
the EPC match rate).

    src/build_*.py  -->  web/*.json , data/m25.parquet
                              |
                              v
                         validate.py   -- fails the build on any violation
                              |
                              v
                         bundle.py  -->  self-contained web/ pages
"""
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "web"
DATA = ROOT / "data"

_failures = []
_passed = 0


def check(ok, message):
    """Record one invariant. Truthy `ok` passes; falsy is a build-stopping fail."""
    global _passed
    if ok:
        _passed += 1
    else:
        _failures.append(message)


def _iter_numbers(obj):
    """Yield every numeric leaf in a nested JSON structure (booleans skipped)."""
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _iter_numbers(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _iter_numbers(v)


def validate_json_artifact(path, required_keys):
    """Shared checks for an inlined web/*.json artifact. Returns parsed data."""
    name = path.name
    if not path.exists():
        check(False, f"{name}: missing")
        return None
    check(True, f"{name}: present")
    text = path.read_text()
    check("</script>" not in text,
          f"{name}: contains '</script>' — unsafe to inline into a page")
    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        check(False, f"{name}: invalid JSON ({e})")
        return None
    for key in required_keys:
        check(key in data, f"{name}: missing top-level key '{key}'")
    bad = sum(1 for n in _iter_numbers(data)
              if isinstance(n, float) and not math.isfinite(n))
    check(bad == 0, f"{name}: {bad} non-finite numbers (NaN / Infinity)")
    return data


def main():
    """Run every invariant. Exit non-zero (fail the build) if any fails."""
    global _failures, _passed
    _failures, _passed = [], 0

    # web/data.json — the M1 corridor map
    d = validate_json_artifact(WEB / "data.json",
                               ["meta", "corridor", "controls"])
    if d:
        check(len(d["corridor"]) == 7,
              "data.json: expected 7 corridor outcodes")
        check(len(d["controls"]) == 14,
              "data.json: expected 14 control outcodes")
        plays = {"clean", "priced-up", "unmeasurable"}
        for r in d["corridor"]:
            oc = r.get("outcode")
            check(r.get("play_quality") in plays,
                  f"data.json: {oc} bad play_quality {r.get('play_quality')!r}")
            check(len(r.get("matched_controls", [])) == 4,
                  f"data.json: {oc} should have 4 matched controls")

    # web/m3_data.json — the M25-wide hex map
    m3 = validate_json_artifact(WEB / "m3_data.json",
                                ["meta", "hexes", "infrastructure"])
    if m3:
        check(len(m3["hexes"]) > 0, "m3_data.json: no hexes")
        neg = sum(1 for h in m3["hexes"]
                  if not isinstance(h.get("potential_uplift"), (int, float))
                  or h.get("potential_uplift") < 0)
        check(neg == 0, f"m3_data.json: {neg} hexes with a bad potential_uplift")

    # web/m4_data.json — the time machine
    m4 = validate_json_artifact(WEB / "m4_data.json",
                                ["meta", "areas", "timeline"])
    if m4:
        check(len(m4["areas"]) > 0, "m4_data.json: no areas")

    # data/m25.parquet — the v2 working set (optional until build_parquet runs)
    parquet = DATA / "m25.parquet"
    if parquet.exists():
        import duckdb
        rows = duckdb.sql(f"SELECT count(*) FROM '{parquet}'").fetchone()[0]
        check(rows > 0, "m25.parquet: 0 rows")
    else:
        print("note: data/m25.parquet not built yet — run src/build_parquet.py")

    total = _passed + len(_failures)
    if _failures:
        print(f"VALIDATION FAILED — {len(_failures)} of {total} checks failed:")
        for f in _failures:
            print(f"  FAIL  {f}")
        sys.exit(1)
    print(f"validation passed — {_passed}/{total} invariants hold")


if __name__ == "__main__":
    main()
