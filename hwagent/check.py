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


# ---------------------------------------------------------------- YOUR PART (Matin)


def extract_claims(answer: str) -> list[Claim]:
    """Find every percent, return period and grade in the answer text.

    Tips:
      * Ranges: in "0.1-5.6%" the first number has no % sign but is still a percent.
        Handle "-", the en dash, and "to"/"and" between the two numbers.
      * Return periods may contain thousands separators: "13,000" -> 13000.0
      * Grades: one capital letter A-D after the word "grade" (any case), optionally with
        "is", "of" or ":" between: "grade C", "Grade: B", "grade is C", "grade of D".
        A lowercase letter is not a grade ("the grade is a rough guide").
      * Keep Claim.text as the matched piece of text; it is used in error messages.
    """
    raise NotImplementedError("extract_claims: see docs/agent_outline.md, part B")


def matches(claim_value: float, tool_value: float, claim_decimals: int, rel_tol: float) -> bool:
    """True if a quoted number is an honest rounding of a tool number.

    Rule: round(tool_value, claim_decimals) == claim_value, or relative difference <= rel_tol.
    Careful with tool_value == 0 (no relative difference possible).
    """
    raise NotImplementedError("matches: see docs/agent_outline.md, part B")


def check_answer(answer: str, tool_outputs: list[dict], rel_tol: float = 0.05) -> CheckResult:
    """Check every claim in `answer` against `tool_outputs` (the dicts the tools returned).

    Return CheckResult(ok, claims, unsupported, message). ok is True when nothing is
    unsupported (an answer with no numbers at all is ok). message lists the unsupported
    claims in a short sentence, or says all numbers were verified.
    """
    raise NotImplementedError("check_answer: see docs/agent_outline.md, part B")
