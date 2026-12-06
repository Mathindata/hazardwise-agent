"""HTTP API for the agent.

    uvicorn hwagent.api:app --port 8000
    curl -X POST localhost:8000/ask -H 'content-type: application/json' \
         -d '{"question": "What is the wildfire risk at T0A 1N1?"}'
"""
from __future__ import annotations

import logging
import time

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import tools
from .config import Settings

log = logging.getLogger("hwagent")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

app = FastAPI(title="HazardWise agent", version="0.1.0")


class Ask(BaseModel):
    question: str = Field(min_length=3, max_length=1000)


@app.get("/health")
def health() -> dict:
    s = Settings()
    return {"status": "ok", "backend": s.backend, "provider": s.provider, "model": s.model_name}


@app.get("/tools/assess")
def assess(address: str) -> dict:
    """The tool alone, without the model: handy for checking the data layer."""
    return tools.assess_property(address)


@app.post("/ask")
def ask(body: Ask) -> dict:
    from .agent import answer
    t0 = time.perf_counter()
    try:
        r = answer(body.question)
    except NotImplementedError as exc:
        raise HTTPException(501, f"Agent not finished yet: {exc}") from exc
    ms = round(1000 * (time.perf_counter() - t0))
    log.info("ask tools=%s rounds=%d revisions=%d check_ok=%s ms=%d",
             [c["name"] for c in r.tool_calls], r.tool_rounds, r.revisions,
             (r.check or {}).get("ok"), ms)
    return {**r.to_dict(), "latency_ms": ms}
