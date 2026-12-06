"""The agent's tools, as plain Python functions.

The same functions are exposed two ways:
  * mcp_server.py serves them over MCP, so any MCP client (Claude Desktop, other agents) can use them;
  * agent.py binds them to the model with LangChain (see as_langchain_tools below).

Tools never raise on a bad address. They return {"error": ...} so the model can read the
problem and tell the user, instead of the whole run crashing.
"""
from __future__ import annotations

from typing import Literal

from . import summarize
from .backends import AddressNotFound
from .config import make_backend

_backend = None


def set_backend(backend) -> None:
    """Swap the backend (tests use this)."""
    global _backend
    _backend = backend


def get_backend():
    global _backend
    if _backend is None:
        _backend = make_backend()
    return _backend


def _report(address: str):
    if not address or not address.strip():
        return None, {"error": "Empty address. Ask the user for a Canadian street address."}
    try:
        return get_backend().get_report(address.strip()), None
    except AddressNotFound as exc:
        return None, {"error": str(exc)}


def assess_property(address: str) -> dict:
    """Flood and wildfire risk for one Canadian address: risk class, evidence grade (A-D),
    annual probability in percent with its credible range, and return period in years.
    Call this first for any question about a property's risk."""
    rep, err = _report(address)
    return err or summarize.assess_summary(rep)


def get_evidence(address: str, hazard: Literal["flood", "fire"]) -> dict:
    """Why a hazard estimate is what it is: the step-by-step explanation chain, the
    mandatory caveats, and the raw indices (terrain height, fuel, record length...).
    Use when the user asks why, how sure, or what the estimate is based on."""
    rep, err = _report(address)
    if err:
        return err
    try:
        return summarize.evidence_summary(rep, hazard)
    except ValueError as exc:
        return {"error": str(exc)}


def get_event_history(address: str) -> dict:
    """Past fires and floods near the address: fires within 10/20/50 years and the
    nearest one, mapped burns at the address, observed flood events."""
    rep, err = _report(address)
    return err or summarize.history_summary(rep)


def list_available_addresses() -> dict:
    """Addresses that have a saved report (cached mode). Empty in live mode, where any
    Canadian address can be tried."""
    return {"addresses": get_backend().known_addresses()}


ALL_TOOLS = [assess_property, get_evidence, get_event_history, list_available_addresses]


def as_langchain_tools():
    """The tools wrapped for LangChain / LangGraph (bind_tools, ToolNode)."""
    from langchain_core.tools import StructuredTool
    return [StructuredTool.from_function(f) for f in ALL_TOOLS]
