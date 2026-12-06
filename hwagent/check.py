"""The number check: every number in the agent's answer must come from a tool result.

LLMs sometimes "improve" a number (6.36% becomes 7%) or invent one. For a risk product
that is the worst possible failure, so the agent runs this check before any answer goes out.

What counts as a claim (anything else in the text is ignored):
  * percentages ............ "2.04%", "0.1%-5.6%", "0.1 to 5.6%", "between 0.1% and 5.6%"
  * return periods ......... "once every 49 years", "1 in 49 years", "a 1-in-49-year event"
  * evidence grades ........ "grade C", "Grade: B", "grade is C", "evidence grade of D"

A claim is supported when (rules in matches()):
  * a percent matches a tool percent after rounding the tool value to the claim's decimals,
    or is within rel_tol of it            (tool 6.36 supports "6.4%" and "6%"; not "7%")
  * a return period is within rel_tol of a tool number   (13341 supports "about 13,000 years")
  * a grade letter equals a grade some tool returned
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Literal

# ---------------------------------------------------------------- provided (plumbing)

Kind = Literal["percent", "return_period", "grade"]


@dataclass
class Claim:
    kind: Kind
    value: float | str      # float for percent / return_period, letter "A"-"D" for grade
    text: str               # the exact piece of the answer it came from, for messages


@dataclass
class CheckResult:
    ok: bool
    claims: list[str] = field(default_factory=list)       # text of every claim found
    unsupported: list[str] = field(default_factory=list)  # text of claims with no support
    message: str = ""


_NUM_IN_STR = re.compile(r"-?\d+(?:\.\d+)?")
_PCT_IN_STR = re.compile(r"(-?\d+(?:\.\d+)?)\s*%")


def collect_tool_values(tool_outputs: list[dict]) -> dict[str, set]:
    """Every value the tools returned, sorted into what a claim can be checked against.

    percents : numbers from keys ending in _pct, and numbers written with % inside strings
    numbers  : every number anywhere (including inside strings like "5, nearest 6.3 km")
    grades   : values of keys named "grade"
    """
    out = {"percents": set(), "numbers": set(), "grades": set()}

    def walk(x, key=""):
        if isinstance(x, dict):
            for k, v in x.items():
                walk(v, k)
        elif isinstance(x, list):
            for v in x:
                walk(v, key)
        elif isinstance(x, bool) or x is None:
            return
        elif isinstance(x, (int, float)):
            out["numbers"].add(float(x))
            if key.endswith("_pct"):
                out["percents"].add(float(x))
        elif isinstance(x, str):
            if key == "grade":
                out["grades"].add(x.strip().upper())
            out["numbers"].update(float(n) for n in _NUM_IN_STR.findall(x.replace(",", "")))
            out["percents"].update(float(n) for n in _PCT_IN_STR.findall(x))

    for t in tool_outputs:
        walk(t if not isinstance(t, str) else _maybe_json(t))
    return out


def _maybe_json(s: str):
    try:
        return json.loads(s)
    except (json.JSONDecodeError, TypeError):
        return s


def decimals(text_number: str) -> int:
    """Number of decimals as written: '6.4' -> 1, '6' -> 0, '13,000' -> 0."""
    return len(text_number.split(".")[1]) if "." in text_number else 0


# ---------------------------------------------------------------- the check


# Number as written: digits with optional thousands commas and decimals ("13,000", "6.36").
_N = r"\d[\d,]*(?:\.\d+)?"
# Two numbers with % after the second: "0.1%-5.6%", "0.1-5.6%", "0.1 to 5.6%", "between 0% and 25%".
_RANGE = re.compile(rf"(?:between\s+)?({_N})\s*%?\s*(?:-|\u2013|\u2014|to|and)\s*({_N})\s*%", re.I)
_PCT = re.compile(rf"({_N})\s*%")
# "once every 49 years", "1 in 13,000 years", "a 1-in-10-year flood".
_RP = re.compile(rf"(?:once every|(?:1|one)[ -]in[ -])\s*(?:about\s+)?({_N})[ -]*years?", re.I)
# The word "grade" in any case, optional "is"/"of"/":", then ONE CAPITAL letter A-D as a whole word.
_GRADE = re.compile(r"\b(?i:grade)(?:\s+(?i:of|is)\s+|\s*:\s*|\s+)([A-D])\b")


def _num(text: str) -> float:
    return float(text.replace(",", ""))


def extract_claims(answer: str) -> list[Claim]:
    """Find every percent, return period and grade in the answer text.

    Ranges are found first and their spans remembered, so the "5.6%" inside "0.1-5.6%" is not
    counted a second time as a single percent.
    """
    claims, taken = [], []
    for m in _RANGE.finditer(answer):
        taken.append(m.span())
        claims.append(Claim("percent", _num(m.group(1)), m.group(1) + "%"))
        claims.append(Claim("percent", _num(m.group(2)), m.group(2) + "%"))
    for m in _PCT.finditer(answer):
        if any(a <= m.start() < b for a, b in taken):
            continue
        claims.append(Claim("percent", _num(m.group(1)), m.group(0)))
    for m in _RP.finditer(answer):
        claims.append(Claim("return_period", _num(m.group(1)), m.group(0)))
    for m in _GRADE.finditer(answer):
        claims.append(Claim("grade", m.group(1), m.group(0)))
    return claims


def matches(claim_value: float, tool_value: float, claim_decimals: int, rel_tol: float) -> bool:
    """True if a quoted number is an honest rounding of a tool number.

    1. rounding: round(tool, d) equals the claim (d = decimals the claim was written with);
    2. closeness: relative difference at most rel_tol. Never for a tool value of 0.
    """
    if abs(round(tool_value, claim_decimals) - claim_value) < 1e-9:
        return True
    if tool_value == 0:
        return False
    return abs(claim_value - tool_value) / abs(tool_value) <= rel_tol


def check_answer(answer: str, tool_outputs: list[dict], rel_tol: float = 0.05) -> CheckResult:
    """Check every claim in `answer` against `tool_outputs` (the dicts the tools returned).

    A percent is checked only against tool percents (so an invented "38%" cannot lean on a
    "38 yr" record length), a return period against any tool number, a grade by membership.
    """
    vals = collect_tool_values(tool_outputs)
    claims = extract_claims(answer)
    bad = []
    for c in claims:
        if c.kind == "grade":
            ok = c.value in vals["grades"]
        else:
            pool = vals["percents"] if c.kind == "percent" else vals["numbers"]
            d = decimals(re.search(_N, c.text).group(0).replace(",", ""))
            ok = any(matches(c.value, t, d, rel_tol) for t in pool)
        if not ok:
            bad.append(c.text)
    msg = ("Unsupported numbers: " + ", ".join(bad)) if bad else "All numbers verified against tool results."
    return CheckResult(ok=not bad, claims=[c.text for c in claims], unsupported=bad, message=msg)
