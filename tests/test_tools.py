"""Plumbing tests: the tool layer. These always run."""
import json

from conftest import JASPER

from hwagent import summarize, tools
from hwagent.backends import CachedBackend, slugify


def test_assess_jasper_numbers_match_readme():
    r = tools.assess_property(JASPER)
    assert r["flood"] == {"hazard": "flood", "risk_class": "High", "grade": "C",
                          "annual_probability_pct": 10.4, "credible_range_pct": [0.0, 25.0],
                          "return_period_years": 10, "mode": "satellite-only"}
    assert r["fire"]["annual_probability_pct"] == 2.04
    assert r["fire"]["return_period_years"] == 49
    assert r["fire"]["mode"] == "archive-only"


def test_real_fixture_t0a():
    r = tools.assess_property("T0A 1N1")
    assert r["flood"]["risk_class"] == "Low"
    assert r["flood"]["return_period_years"] is None      # central rounds to 0.00%
    assert r["flood"]["credible_range_pct"] == [0.0, 6.36]


def test_address_matching_ignores_case_and_punctuation():
    assert "error" not in tools.assess_property("connaught drive jasper ab")


def test_unknown_address_returns_error_not_exception():
    r = tools.assess_property("1600 Pennsylvania Ave NW, Washington, DC")
    assert set(r) == {"error"} and "No saved report" in r["error"]


def test_empty_address():
    assert "error" in tools.assess_property("   ")


def test_evidence_and_bad_hazard():
    e = tools.get_evidence(JASPER, "fire")
    assert e["hazard"] == "fire" and any("2008" in s for s in e["explanation_chain"])
    assert "error" in tools.get_evidence(JASPER, "earthquake")


def test_history_keeps_only_event_fields():
    h = tools.get_event_history(JASPER)
    assert "Nearest historical burn" in h["fire_history"]
    assert all(not k.startswith("Annual") for k in h["fire_history"])


def test_tool_outputs_are_json_serializable():
    for out in (tools.assess_property(JASPER), tools.get_evidence(JASPER, "flood"),
                tools.get_event_history(JASPER), tools.list_available_addresses()):
        json.dumps(out)


def test_rounding_rules():
    assert summarize.pct(0.10404) == 10.4
    assert summarize.pct(2.4e-07) == 0.0
    assert summarize.return_period(0.0204) == 49
    assert summarize.return_period(0.0) is None


def test_slugify_and_cached_index(tmp_path):
    (tmp_path / "x.json").write_text(json.dumps({"address": "12 Main St, Banff, AB"}))
    (tmp_path / "broken.json").write_text("{not json")
    b = CachedBackend(tmp_path)
    assert b.known_addresses() == ["12 Main St, Banff, AB"]
    assert slugify("12 Main St., Banff AB") == slugify("12 main st banff ab")


def test_langchain_tool_schemas():
    lc = {t.name: t for t in tools.as_langchain_tools()}
    assert set(lc) == {"assess_property", "get_evidence", "get_event_history",
                       "list_available_addresses"}
    assert lc["get_evidence"].args["hazard"]["enum"] == ["flood", "fire"]
