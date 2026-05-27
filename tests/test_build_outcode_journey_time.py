"""
Tests for src/build_outcode_journey_time.py — TfL Journey Planner fetch logic.

fetch_journey() is a network function with 7 distinct return paths (200+valid,
200+empty, 200+nulls, 4xx, 429, ValueError on JSON, RequestException). It
runs ~5,300 times during V2-4 build; a regression in any path silently corrupts
the journey-time matrix. Tests mock requests.get to exercise each path.
"""
from unittest.mock import patch

import pytest

import build_outcode_journey_time as bojt


def _mock_resp(status, body=None):
    """Build a mock requests.Response with given status_code and JSON body."""
    return type("MockResp", (), {
        "status_code": status,
        "json": lambda self, _body=body: (_body if _body is not None else {}),
    })()


def test_fetch_journey_returns_duration_and_modes_on_200_with_journey():
    resp = _mock_resp(200, {
        "journeys": [
            {"duration": 25, "legs": [
                {"mode": {"name": "tube"}},
                {"mode": {"name": "walking"}},
            ]},
            {"duration": 38, "legs": [
                {"mode": {"name": "bus"}},
            ]},
        ]
    })
    with patch("build_outcode_journey_time.requests.get",
               return_value=resp):
        duration, modes = bojt.fetch_journey(
            "key", 51.5, -0.1, 51.6, -0.2, "0900")
    # Picks the FASTEST journey (25 min, not 38).
    assert duration == 25.0
    # Modes are sorted alphabetically.
    assert modes == "tube,walking"


def test_fetch_journey_returns_none_on_404():
    """A retired stop / unreachable location 404s. fetch_journey must not raise."""
    with patch("build_outcode_journey_time.requests.get",
               return_value=_mock_resp(404)):
        d, m = bojt.fetch_journey("key", 51.5, -0.1, 51.6, -0.2, "0900")
    assert d is None and m is None


def test_fetch_journey_returns_none_on_429_after_backoff():
    """TfL throttle: 429 -> sleep + (None, None). No exception, no retry."""
    with patch("build_outcode_journey_time.requests.get",
               return_value=_mock_resp(429)):
        with patch("build_outcode_journey_time.time.sleep") as mock_sleep:
            d, m = bojt.fetch_journey("key", 51.5, -0.1, 51.6, -0.2, "0900")
    assert d is None and m is None
    # Must have backed off (even if just briefly).
    assert mock_sleep.called


def test_fetch_journey_returns_none_on_empty_journeys_array():
    """200 OK but no journey returned (e.g. coords too close to origin)."""
    resp = _mock_resp(200, {"journeys": []})
    with patch("build_outcode_journey_time.requests.get",
               return_value=resp):
        d, m = bojt.fetch_journey("key", 51.5, -0.1, 51.6, -0.2, "0900")
    assert d is None and m is None


def test_fetch_journey_returns_none_on_json_decode_error():
    """200 but body isn't JSON (TfL maintenance page etc.)."""
    bad_resp = type("BadResp", (), {
        "status_code": 200,
        "json": lambda self: (_ for _ in ()).throw(ValueError("not json")),
    })()
    with patch("build_outcode_journey_time.requests.get",
               return_value=bad_resp):
        d, m = bojt.fetch_journey("key", 51.5, -0.1, 51.6, -0.2, "0900")
    assert d is None and m is None


def test_fetch_journey_returns_none_on_network_exception():
    """Connection refused / timeout: caught + (None, None)."""
    import requests
    with patch("build_outcode_journey_time.requests.get",
               side_effect=requests.ConnectionError("network down")):
        d, m = bojt.fetch_journey("key", 51.5, -0.1, 51.6, -0.2, "0900")
    assert d is None and m is None


def test_fetch_journey_uses_app_key_as_header_not_url_param():
    """V2-3 /review fix: key must be in headers, never in URL query string.
    Verifying via the mock's call args — assert no app_key=… in `params`,
    and assert it IS in `headers`."""
    captured = {}
    def _fake_get(url, params=None, headers=None, timeout=None):
        captured["url"] = url
        captured["params"] = params
        captured["headers"] = headers
        return _mock_resp(200, {"journeys": [{"duration": 10, "legs": []}]})
    with patch("build_outcode_journey_time.requests.get", side_effect=_fake_get):
        bojt.fetch_journey("SECRET", 51.5, -0.1, 51.6, -0.2, "0900")
    # Key not in URL or params (would leak into proxy / access logs)
    assert "SECRET" not in captured["url"]
    assert "app_key" not in (captured["params"] or {})
    # Key in headers (stays in TLS)
    assert captured["headers"].get("app_key") == "SECRET"
