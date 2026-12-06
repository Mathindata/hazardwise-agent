"""SPEC for check.py (Matin's part B). Each test is skipped until its functions are written.

Run only these:  pytest tests/test_check_spec.py -v
"""
import pytest
from conftest import JASPER, spec_for

from hwagent import tools
from hwagent.check import check_answer, extract_claims, matches


@pytest.fixture
def outs():
    return [tools.assess_property(JASPER)]   # flood 10.4% [0, 25] C; fire 2.04% [0.1, 5.6] C


# ------------------------------------------------------------------ extract_claims

@spec_for(extract_claims)
@pytest.mark.parametrize("text,expected", [
    ("Flood risk is 10.4% per year.", [("percent", 10.4)]),
    ("credible range 0.1%-5.6%", [("percent", 0.1), ("percent", 5.6)]),
    ("credible range 0.1–5.6%", [("percent", 0.1), ("percent", 5.6)]),
    ("between 0% and 25%", [("percent", 0.0), ("percent", 25.0)]),
    ("from 0.1 to 5.6%", [("percent", 0.1), ("percent", 5.6)]),
    ("roughly once every 49 years", [("return_period", 49.0)]),
    ("about 1 in 13,000 years", [("return_period", 13000.0)]),
    ("a 1-in-10-year flood", [("return_period", 10.0)]),
    ("The evidence grade is C.", [("grade", "C")]),
    ("Grade B evidence", [("grade", "B")]),
    ("an evidence grade of D", [("grade", "D")]),
    ("Grade: B", [("grade", "B")]),
])
def test_extract(text, expected):
    got = [(c.kind, c.value) for c in extract_claims(text)]
    assert sorted(got, key=str) == sorted(expected, key=str)


@spec_for(extract_claims)
@pytest.mark.parametrize("text", [
    "309B Macleod Trail SW, High River, AB",     # address numbers
    "The 2013 flood hit downtown.",              # a year
    "It sits 1.3 m above the channel.",          # a distance (not checked)
    "This is a great product.",                  # the word 'great' is not a grade
    "Upgrade C drive",                           # 'grade' inside another word
    "The grade is a rough guide.",               # lowercase 'a' is a word, not grade A
])
def test_extract_ignores_other_numbers(text):
    assert extract_claims(text) == []


@spec_for(extract_claims)
def test_claim_text_is_kept():
    [c] = extract_claims("Wildfire is 2.04% a year.")
    assert "2.04" in c.text


# ------------------------------------------------------------------ matches

@spec_for(matches)
@pytest.mark.parametrize("claim,tool,dec,ok", [
    (6.4, 6.36, 1, True),     # honest rounding to 1 decimal
    (6.0, 6.36, 0, True),     # honest rounding to 0 decimals
    (7.0, 6.36, 0, False),    # not a rounding, and 10% off
    (13000, 13341, 0, True),  # within 5%
    (12000, 13341, 0, False),
    (0.0, 0.0, 0, True),      # zero is fine
    (0.1, 0.0, 1, False),     # nothing to compare relatively with zero
])
def test_matches(claim, tool, dec, ok):
    assert matches(claim, tool, dec, 0.05) is ok


# ------------------------------------------------------------------ check_answer

@spec_for(check_answer, extract_claims, matches)
def test_correct_answer_passes(outs):
    a = ("Flood risk is High: 10.4% a year (credible range 0%-25%), roughly once every "
         "10 years, evidence grade C. Wildfire is 2.04% (0.1-5.6%), grade C.")
    r = check_answer(a, outs)
    assert r.ok and r.unsupported == [] and len(r.claims) >= 7


@spec_for(check_answer, extract_claims, matches)
def test_invented_number_is_caught(outs):
    r = check_answer("Flood risk is 35% a year, grade C.", outs)
    assert not r.ok
    assert any("35" in u for u in r.unsupported)
    assert "35" in r.message


@spec_for(check_answer, extract_claims, matches)
def test_wrong_grade_is_caught(outs):
    r = check_answer("The flood estimate has evidence grade A.", outs)
    assert not r.ok and len(r.unsupported) == 1


@spec_for(check_answer, extract_claims, matches)
def test_percent_cannot_borrow_a_non_percent_number(outs):
    # 38 appears in the tools as "38 yr" and 1.3 as "1.3 m", but never as a percent
    outs = outs + [tools.get_evidence(JASPER, "flood")]
    assert not check_answer("There is a 38% chance.", outs).ok
    assert not check_answer("There is a 1.3% chance.", outs).ok


@spec_for(check_answer, extract_claims, matches)
def test_no_numbers_is_ok():
    r = check_answer("I could not find a report for that address.", [{"error": "x"}])
    assert r.ok and r.claims == []


@spec_for(check_answer, extract_claims, matches)
def test_numbers_inside_tool_strings_count():
    outs = [tools.get_evidence(JASPER, "fire")]   # indices hold "2.04%" only as text
    assert check_answer("Annual burn probability is 2.04%.", outs).ok
