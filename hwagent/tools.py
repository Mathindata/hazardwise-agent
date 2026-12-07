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


# ---------------------------------------------------------------- address resolver

_resolver = None

NEXT_STEP = {
    "located": "Location found. Call assess_property with the user's address.",
    "ambiguous": ("Several places fit this address. Do NOT assess yet. Ask the user which "
                  "municipality (county) or postal code it is in, then call resolve_address again "
                  "with that added."),
    "not_grid": ("This is a normal street address, which is fine: the grid resolver is only "
                 "needed for rural addresses. Do not ask the user anything. Call assess_property "
                 "now with address='{cleaned}'."),
    "not_found": ("The address could not be placed on the survey grid. Tell the user, and ask for "
                  "the municipality, postal code, or legal land description (e.g. NE-16-74-20-W4)."),
}


def set_resolver(fn) -> None:
    """Swap the resolver function (tests use this). fn(text) -> object with .to_dict()."""
    global _resolver
    _resolver = fn


def _get_resolver():
    global _resolver
    if _resolver is None:
        import sys
        from .config import Settings
        hw = Settings().hazardwise_path
        if hw and hw not in sys.path:
            sys.path.insert(0, hw)
        try:
            from hazardwise.address.resolve import resolve
        except Exception as exc:
            raise RuntimeError(f"address resolver not available ({exc}); set HW_HAZARDWISE") from exc
        _resolver = resolve
    return _resolver


def resolve_address(address: str) -> dict:
    """Clean a Canadian address and locate it. Handles rural addresses like
    '52137 Range Road 222, Strathcona County' and legal land descriptions like NE-16-74-20-W4,
    removes mailing parts (RR, Box, Site), fixes small typos. Returns status (located /
    ambiguous / not_grid / not_found), the cleaned address, location with radius in metres,
    candidates, and next_step telling you what to do. Call this first for any address."""
    if not address or not address.strip():
        return {"error": "Empty address. Ask the user for the property's address."}
    try:
        r = _get_resolver()(address.strip()).to_dict()
    except RuntimeError as exc:
        return {"error": str(exc), "next_step": "Call assess_property with the address as given."}
    if r.get("status") == "not_grid":
        # A street address. Keep the result short and clearly not an error: small models read
        # lat=None / confident=False as "address failed" and stop to ask the user.
        cleaned = r.get("cleaned") or address.strip()
        return {"status": "street_address", "cleaned": cleaned,
                "next_step": NEXT_STEP["not_grid"].format(cleaned=cleaned)}
    out = {k: r.get(k) for k in ("status", "kind", "cleaned", "lat", "lon", "radius_m",
                                 "confident", "reason", "changes", "warnings")}
    out["candidates"] = [{k: c.get(k) for k in ("lat", "lon", "radius_m", "meridian", "range",
                                                 "township")} for c in r.get("candidates", [])[:4]]
    out["next_step"] = NEXT_STEP.get(r.get("status"), "")
    if "not loaded" in (r.get("reason") or ""):     # setup problem, not the user's address
        out["next_step"] = "Resolver data missing. Call assess_property with the cleaned address."
    return out


ALL_TOOLS = [resolve_address, assess_property, get_evidence, get_event_history,
             list_available_addresses]


def as_langchain_tools():
    """The tools wrapped for LangChain / LangGraph (bind_tools, ToolNode)."""
    from langchain_core.tools import StructuredTool
    return [StructuredTool.from_function(f) for f in ALL_TOOLS]
