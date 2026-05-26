"""
Tests for src/validate.py — the V2-0 invariant gate.

Verifies the gate's contract: it records pass / fail correctly, walks numeric
leaves without recursing into booleans, rejects '</script' variants
case-insensitively (HTML5 closes <script> on any case + tab-terminator), exits
non-zero on artifact failure, and surfaces unexpected exceptions as FAIL lines
rather than uncaught traces.
"""
import json
from pathlib import Path

import pytest

import validate


@pytest.fixture(autouse=True)
def _reset_state():
    """Each test starts with empty failure / pass state."""
    validate._failures.clear()
    # _passed is a module-level int; reassign via the module attribute since
    # `validate.check` rebinds it with `global _passed`.
    validate._passed = 0


# ----- check() bookkeeping ------------------------------------------------

def test_check_records_pass_and_fail():
    validate.check(True, "ok")
    validate.check(False, "nope")
    assert validate._passed == 1
    assert validate._failures == ["nope"]


# ----- _iter_numbers ------------------------------------------------------

def test_iter_numbers_skips_booleans():
    """isinstance(True, int) is True in Python; the walker must skip bools."""
    nums = list(validate._iter_numbers(
        {"a": True, "b": 1, "c": [2.0, False, 3]}))
    assert nums == [1, 2.0, 3]


def test_iter_numbers_handles_nested_dict_and_list():
    data = {"a": [{"b": [1, [2.0, 3]]}, 4], "c": 5}
    nums = sorted(validate._iter_numbers(data), key=float)
    assert nums == [1, 2.0, 3, 4, 5]


# ----- validate_json_artifact ---------------------------------------------

def test_validate_json_artifact_passes_clean_json(tmp_path):
    p = tmp_path / "ok.json"
    p.write_text(json.dumps({"meta": {}, "x": [1, 2.5, 3]}))
    validate.validate_json_artifact(p, ["meta", "x"])
    assert validate._failures == []
    assert validate._passed >= 3  # present, no </script, no NaN, key present


def test_validate_json_artifact_flags_missing_file(tmp_path):
    validate.validate_json_artifact(tmp_path / "nope.json", ["x"])
    assert any("missing" in f for f in validate._failures), validate._failures


def test_validate_json_artifact_flags_invalid_json(tmp_path):
    p = tmp_path / "bad.json"
    p.write_text("{not json")
    validate.validate_json_artifact(p, ["x"])
    assert any("invalid JSON" in f for f in validate._failures), validate._failures


def test_validate_json_artifact_flags_missing_key(tmp_path):
    p = tmp_path / "missing-key.json"
    p.write_text('{"a": 1}')
    validate.validate_json_artifact(p, ["a", "b"])
    assert any("missing top-level key 'b'" in f for f in validate._failures), \
        validate._failures


def test_validate_json_artifact_rejects_nan(tmp_path):
    p = tmp_path / "nan.json"
    # JSON spec disallows NaN; Python's json.loads accepts it by default.
    p.write_text('{"x": NaN}')
    validate.validate_json_artifact(p, ["x"])
    assert any("non-finite" in f for f in validate._failures), validate._failures


def test_validate_json_artifact_rejects_infinity(tmp_path):
    p = tmp_path / "inf.json"
    p.write_text('{"x": Infinity}')
    validate.validate_json_artifact(p, ["x"])
    assert any("non-finite" in f for f in validate._failures), validate._failures


def test_validate_json_artifact_rejects_lowercase_script_tag(tmp_path):
    p = tmp_path / "tag.json"
    p.write_text(json.dumps({"x": "evil </script> here"}))
    validate.validate_json_artifact(p, ["x"])
    assert any("</script" in f for f in validate._failures), validate._failures


@pytest.mark.parametrize("variant", [
    "</Script>",
    "</SCRIPT>",
    "</ScRiPt>",
    "</script\t",
    "</script ",
    "</script\n",
])
def test_validate_json_artifact_rejects_script_tag_case_insensitive(tmp_path, variant):
    """HTML5 closes <script> on any-case '</script' + terminator."""
    p = tmp_path / "tag.json"
    p.write_text(json.dumps({"x": f"hello {variant} world"}))
    validate.validate_json_artifact(p, ["x"])
    assert any("</script" in f for f in validate._failures), \
        f"variant {variant!r} not flagged: {validate._failures}"


# ----- main() end-to-end --------------------------------------------------

def test_main_exits_nonzero_on_missing_artifacts(tmp_path, monkeypatch):
    """Empty WEB / DATA dirs -> every artifact missing -> SystemExit(1)."""
    monkeypatch.setattr(validate, "WEB", tmp_path)
    monkeypatch.setattr(validate, "DATA", tmp_path)
    with pytest.raises(SystemExit) as exc:
        validate.main()
    assert exc.value.code == 1


def test_main_passes_on_current_artifacts():
    """The real V2-0 artifacts should pass validation green."""
    if not (validate.WEB / "data.json").exists():
        pytest.skip("web/data.json not built — run src/build_m1.py first")
    # main() returns normally on pass; it only sys.exit(1) on failure.
    validate.main()
    assert validate._failures == [], validate._failures


def test_main_section_crash_becomes_fail_line(tmp_path, monkeypatch):
    """If a section function raises, main() records it as a FAIL line rather
    than letting the crash escape as an unhandled stack trace."""
    def explode():
        raise RuntimeError("boom from a section")
    monkeypatch.setattr(validate, "_validate_data_json", explode)
    monkeypatch.setattr(validate, "WEB", tmp_path)
    monkeypatch.setattr(validate, "DATA", tmp_path)
    with pytest.raises(SystemExit):
        validate.main()
    assert any("validation crashed" in f and "boom from a section" in f
               for f in validate._failures), validate._failures
