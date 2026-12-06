"""Turn a HazardWise dual report (report.json) into small, stable tool outputs.

The agent never sees the raw report. It sees these summaries, so every number
the agent may quote is produced here, in one place, with one rounding rule.
That is what makes the number check in check.py possible.
"""
from __future__ import annotations

from typing import Any

HAZARDS = ("flood", "fire")


def pct(p: float | None) -> float | None:
    """Probability (0-1) -> percent, rounded to 2 decimals (same as the reports)."""
    if p is None:
        return None
    return round(100.0 * float(p), 2)


def return_period(p: float | None) -> int | None:
    """'Roughly once every N years'. None when the probability rounds to zero."""
    if p is None or pct(p) == 0.0:
        return None
    return int(round(1.0 / float(p)))


def _hazard_block(report: dict, hazard: str) -> dict:
    """Pull one hazard's pieces out of the dual report, whatever its layout."""
    if hazard == "flood":
        return {
            "risk_class": report.get("risk_class") or report.get("flood_risk_class"),
            "estimate": report["estimate"],
            "indices": report.get("indices", {}),
        }
    fire = report["fire"]
    return {"risk_class": fire.get("risk_class"), "estimate": fire["estimate"],
            "indices": fire.get("indices", {})}


def _mode(est: dict, hazard: str) -> str:
    if est.get("gauges_used"):
        return "gauged"
    return "satellite-only" if hazard == "flood" else "archive-only"


def hazard_summary(report: dict, hazard: str) -> dict:
    b = _hazard_block(report, hazard)
    e = b["estimate"]
    return {
        "hazard": hazard,
        "risk_class": b["risk_class"],
        "grade": e.get("grade"),
        "annual_probability_pct": pct(e.get("aep_central")),
        "credible_range_pct": [pct(e.get("aep_ci_lo")), pct(e.get("aep_ci_hi"))],
        "return_period_years": return_period(e.get("aep_central")),
        "mode": _mode(e, hazard),
    }


def assess_summary(report: dict) -> dict:
    """Output of the assess_property tool."""
    return {
        "address": report.get("address"),
        "location_imprecise": bool(report.get("location_imprecise")),
        "flood": hazard_summary(report, "flood"),
        "fire": hazard_summary(report, "fire"),
        "note": ("Grades run A (strong evidence) to D (screening only). "
                 "Probabilities are annual; quote the credible range with them."),
    }


def evidence_summary(report: dict, hazard: str) -> dict:
    """Output of the get_evidence tool: why the number is what it is."""
    if hazard not in HAZARDS:
        raise ValueError(f"hazard must be one of {HAZARDS}, got {hazard!r}")
    b = _hazard_block(report, hazard)
    return {
        "address": report.get("address"),
        "hazard": hazard,
        "explanation_chain": list(b["estimate"].get("explanation_chain", [])),
        "caveats": list(b["estimate"].get("mandatory_caveats", [])),
        "indices": dict(b["indices"]),
    }


def history_summary(report: dict) -> dict:
    """Output of the get_event_history tool: past events near the address."""
    fire_idx = report.get("fire", {}).get("indices", {})
    flood_idx = report.get("indices", {})
    keep_fire = {k: v for k, v in fire_idx.items()
                 if k.startswith(("Fires within", "Historical burns", "Nearest historical"))}
    keep_flood = {k: v for k, v in flood_idx.items()
                  if k.startswith(("Observed flood events", "Effective satellite record"))}
    return {"address": report.get("address"), "fire_history": keep_fire,
            "flood_history": keep_flood}


def sources(report: dict) -> list[dict[str, Any]]:
    return [{"name": n, "url": u} for n, u in report.get("sources", [])]
