"""
Tests for data/events.json — the V2-1 curated event panel.

The panel is hand-curated and small (8 events today). Tests pin the structural
invariants the V2-2 model depends on: ≥8 events, three dates per event in
chronological order, valid kind / trigger taxonomy, UK-shape outcodes, station
coords inside London, no duplicate event ids. A typo in a date or a missing
outcode field here would silently produce a wrong DiD baseline downstream.

The tests use the real data/events.json — there is no synthetic-file fixture.
The panel is the contract; the tests are the spec.
"""
import json
from datetime import date
from pathlib import Path

import pytest

import validate  # exercises _validate_events end-to-end

ROOT = Path(__file__).resolve().parent.parent
EVENTS_JSON = ROOT / "data" / "events.json"


@pytest.fixture(scope="module")
def events():
    """Parsed events.json. Skip the suite if the file is somehow gone."""
    if not EVENTS_JSON.exists():
        pytest.skip(f"{EVENTS_JSON.relative_to(ROOT)} not present")
    return json.loads(EVENTS_JSON.read_text())["events"]


@pytest.fixture(autouse=True)
def _reset_state():
    """Each test starts with empty validate.py failure / pass state."""
    validate._failures.clear()
    validate._passed = 0


# ----- structural shape ---------------------------------------------------

def test_at_least_8_events(events):
    """Design doc V2-1: ≥8 events. Today we have exactly 8."""
    assert len(events) >= 8, f"got {len(events)} events"


def test_event_ids_unique(events):
    ids = [ev["id"] for ev in events]
    assert len(ids) == len(set(ids)), f"duplicate ids: {ids}"


def test_every_event_has_required_fields(events):
    required = {"id", "name", "kind", "dates", "treated_stations",
                "treated_outcodes"}
    for ev in events:
        missing = required - set(ev.keys())
        assert not missing, f"event '{ev.get('id')}' missing fields: {missing}"


# ----- dates --------------------------------------------------------------

def test_dates_are_iso_and_chronological(events):
    """announcement <= credibility_trigger <= opening for every event."""
    for ev in events:
        d = ev["dates"]
        ann = date.fromisoformat(d["announcement"])
        ct = date.fromisoformat(d["credibility_trigger"])
        op = date.fromisoformat(d["opening"])
        assert ann <= ct <= op, (
            f"{ev['id']}: ann={ann} ct={ct} op={op} out of order")


def test_credibility_trigger_kind_is_taxonomy_valid(events):
    valid = validate.TRIGGER_KINDS
    for ev in events:
        kind = ev["dates"].get("credibility_trigger_kind")
        assert kind in valid, f"{ev['id']}: bad trigger kind {kind!r}"


def test_event_kind_is_valid(events):
    valid = validate.EVENT_KINDS
    for ev in events:
        assert ev["kind"] in valid, f"{ev['id']}: bad kind {ev['kind']!r}"


# ----- outcodes + stations ------------------------------------------------

def test_every_outcode_matches_uk_shape(events):
    for ev in events:
        assert ev["treated_outcodes"], f"{ev['id']}: empty treated_outcodes"
        for oc in ev["treated_outcodes"]:
            assert validate._OUTCODE_RE.fullmatch(oc), \
                f"{ev['id']}: outcode {oc!r} not UK-shape"


def test_station_outcodes_subset_of_treated_outcodes(events):
    """Each station's outcode must appear in the event's treated_outcodes list."""
    for ev in events:
        declared = set(ev["treated_outcodes"])
        for s in ev["treated_stations"]:
            assert s["outcode"] in declared, (
                f"{ev['id']}: station {s['name']!r} has outcode "
                f"{s['outcode']} but it's not in treated_outcodes={sorted(declared)}")


def test_station_coords_inside_london_box(events):
    lat_min, lat_max, lng_min, lng_max = validate.LON_BOX
    for ev in events:
        for s in ev["treated_stations"]:
            assert lat_min <= s["lat"] <= lat_max, \
                f"{ev['id']}/{s['name']}: lat {s['lat']} outside box"
            assert lng_min <= s["lng"] <= lng_max, \
                f"{ev['id']}/{s['name']}: lng {s['lng']} outside box"


def test_station_kind_is_new_or_upgrade(events):
    # V3 added 'interchange' for currently-pending events where an existing
    # station gains a new line/platform (e.g. Crossrail 2 at Wimbledon,
    # Tottenham Court Rd, etc.) — semantically between 'new' and 'upgrade'.
    for ev in events:
        for s in ev["treated_stations"]:
            assert s["kind"] in {"new", "upgrade", "interchange"}, (
                f"{ev['id']}/{s['name']}: station kind {s['kind']!r} not "
                f"in {{new, upgrade, interchange}}")


# ----- semantic spot-checks (regressions on specific known-good events) ---

def test_jubilee_line_extension_present_with_canary_wharf(events):
    """The JLE event must include Canary Wharf in E14 as a new station."""
    jle = next((ev for ev in events if ev["id"] == "jubilee-line-extension"),
               None)
    assert jle, "jubilee-line-extension event missing"
    canary = next((s for s in jle["treated_stations"]
                   if "Canary Wharf" in s["name"]), None)
    assert canary, "JLE should include Canary Wharf"
    assert canary["outcode"] == "E14"


def test_elizabeth_line_events_share_credibility_trigger(events):
    """E-Line central + through share the same 2007-10-04 funding trigger
    (design doc V2-1 §: they are NOT independent events)."""
    central = next(ev for ev in events if ev["id"] == "elizabeth-line-central")
    through = next(ev for ev in events if ev["id"] == "elizabeth-line-through")
    assert central["dates"]["credibility_trigger"] == \
           through["dates"]["credibility_trigger"]


# ----- end-to-end: validate._validate_events on the live file ------------

def test_validate_events_passes_on_live_panel():
    """validate._validate_events records 0 failures against the committed file."""
    validate._validate_events()
    assert validate._failures == [], validate._failures
    assert validate._passed > 0
