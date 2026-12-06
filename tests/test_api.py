"""Plumbing tests: the HTTP API (no model needed)."""
from conftest import JASPER, not_written
from fastapi.testclient import TestClient

from hwagent import agent
from hwagent.api import app

client = TestClient(app)


def test_health():
    r = client.get("/health").json()
    assert r["status"] == "ok" and r["backend"] == "cached"


def test_assess_endpoint():
    r = client.get("/tools/assess", params={"address": JASPER}).json()
    assert r["fire"]["grade"] == "C"


def test_ask_validates_input():
    assert client.post("/ask", json={"question": ""}).status_code == 422


def test_ask_before_agent_is_written_says_501():
    if not not_written(agent.build_graph):
        return  # agent exists; covered by the evals instead
    r = client.post("/ask", json={"question": "Flood risk at Jasper?"})
    assert r.status_code == 501
