"""
Tests for data/outcode_centroids.json + src/build_outcode_centroids.py — the
V2-2 spatial frame.

The file is curated geographic data; tests pin the structural invariants the
V2-2 model depends on (≥320 outcodes, every coord inside LON_BOX, schema
shape) and exercise the build script's fetch logic against a mocked
postcodes.io so a network change can't silently corrupt the spatial CV.
"""
import json
from pathlib import Path
from unittest.mock import patch

import pytest

import build_outcode_centroids as build
import validate

ROOT = Path(__file__).resolve().parent.parent
CENTROIDS_JSON = ROOT / "data" / "outcode_centroids.json"


# ----- live-file invariants -----------------------------------------------

@pytest.fixture(scope="module")
def centroids():
    """Parsed outcode_centroids.json. Skip the suite if absent."""
    if not CENTROIDS_JSON.exists():
        pytest.skip(f"{CENTROIDS_JSON.relative_to(ROOT)} not built — "
                    f"run src/build_outcode_centroids.py")
    return json.loads(CENTROIDS_JSON.read_text())


def test_file_has_schema_envelope(centroids):
    assert centroids["schema_version"] == 1
    assert centroids["source"] == "postcodes.io"
    assert "outcodes" in centroids


def test_at_least_320_outcodes_resolved(centroids):
    """V2-2 spatial CV needs broad coverage; 13 retired outcodes are OK to miss."""
    assert len(centroids["outcodes"]) >= validate.OUTCODE_CENTROID_MIN, \
        f"got {len(centroids['outcodes'])} outcodes"


def test_every_outcode_inside_london_box(centroids):
    lat_min, lat_max, lng_min, lng_max = validate.LON_BOX
    for oc, rec in centroids["outcodes"].items():
        assert lat_min <= rec["lat"] <= lat_max, f"{oc} lat={rec['lat']}"
        assert lng_min <= rec["lng"] <= lng_max, f"{oc} lng={rec['lng']}"


def test_every_outcode_matches_uk_shape(centroids):
    for oc in centroids["outcodes"]:
        assert validate._OUTCODE_RE.fullmatch(oc), f"bad outcode shape: {oc!r}"


# ----- fetch_one -----------------------------------------------------------

def test_fetch_one_returns_lat_lng_on_200():
    """A 200 with a complete result is returned as lat/lng/eastings/northings."""
    mock_response = type("MockResp", (), {
        "status_code": 200,
        "json": lambda self: {"result": {
            "outcode": "SW1A",
            "latitude": 51.5,
            "longitude": -0.14,
            "eastings": 530000,
            "northings": 180000,
        }},
    })()
    with patch("build_outcode_centroids.requests.get",
               return_value=mock_response):
        rec = build.fetch_one("SW1A")
    assert rec == {"lat": 51.5, "lng": -0.14,
                   "eastings": 530000, "northings": 180000}


def test_fetch_one_returns_none_on_404():
    """A retired outcode (W1M etc.) 404s; fetch_one must not raise."""
    mock_response = type("MockResp", (), {
        "status_code": 404,
        "json": lambda self: {},
    })()
    with patch("build_outcode_centroids.requests.get",
               return_value=mock_response):
        rec = build.fetch_one("W1M")
    assert rec is None


def test_fetch_one_returns_none_on_null_coords():
    """Some outcodes 200 with null lat/lng; fetch_one filters them."""
    mock_response = type("MockResp", (), {
        "status_code": 200,
        "json": lambda self: {"result": {
            "outcode": "XXX1",
            "latitude": None,
            "longitude": None,
        }},
    })()
    with patch("build_outcode_centroids.requests.get",
               return_value=mock_response):
        rec = build.fetch_one("XXX1")
    assert rec is None


def test_fetch_one_returns_none_on_network_error():
    """Network errors are logged, not raised; fetch_one returns None."""
    import requests
    with patch("build_outcode_centroids.requests.get",
               side_effect=requests.ConnectionError("network down")):
        rec = build.fetch_one("SW1A")
    assert rec is None


# ----- _validate_outcode_centroids ---------------------------------------

@pytest.fixture(autouse=True)
def _reset_state():
    validate._failures.clear()
    validate._passed = 0


def test_validate_passes_on_live_file():
    """The committed centroids file passes the validator green."""
    validate._validate_outcode_centroids()
    assert validate._failures == [], validate._failures


def test_validate_flags_too_few_outcodes(tmp_path, monkeypatch):
    """A file with < OUTCODE_CENTROID_MIN outcodes fails the gate."""
    p = tmp_path / "outcode_centroids.json"
    p.write_text(json.dumps({
        "schema_version": 1, "source": "postcodes.io",
        "outcodes": {"SW1A": {"lat": 51.5, "lng": -0.14}},
    }))
    monkeypatch.setattr(validate, "DATA", tmp_path)
    validate._validate_outcode_centroids()
    assert any("outcodes resolved" in f for f in validate._failures), \
        validate._failures


def test_validate_flags_outlier_coord(tmp_path, monkeypatch):
    """An outcode outside LON_BOX (e.g. (52.5, -2.0) — Birmingham) fails."""
    outcodes = {f"OC{i}": {"lat": 51.5, "lng": -0.14}
                for i in range(validate.OUTCODE_CENTROID_MIN + 1)}
    # Have to use a valid UK-shape outcode for the regex; use ZZZ1 with
    # bad coords (still passes the regex since [A-Z]{1,2}[0-9][A-Z0-9]?
    # only constrains shape).
    outcodes["E1"] = {"lat": 52.5, "lng": -2.0}  # Birmingham
    # Need at least OUTCODE_CENTROID_MIN outcodes so we get past the count
    # check; use UK-shape ids.
    p = tmp_path / "outcode_centroids.json"
    p.write_text(json.dumps({
        "schema_version": 1, "source": "postcodes.io",
        "outcodes": outcodes,
    }))
    monkeypatch.setattr(validate, "DATA", tmp_path)
    # Patch _OUTCODE_RE to accept the synthetic OC{i} ids so we reach the
    # coord check rather than failing on shape first.
    with patch.object(validate, "_OUTCODE_RE",
                      __import__("re").compile(r"(?:OC[0-9]+|E1)")):
        validate._validate_outcode_centroids()
    assert any("outside LON_BOX" in f for f in validate._failures), \
        validate._failures
