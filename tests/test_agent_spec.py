"""SPEC for agent.py (Matin's part A). Uses a scripted fake model, so no LLM is needed.

Run only these:  pytest tests/test_agent_spec.py -v
They also need check.py (part B), because the graph runs the real number check.
"""
from conftest import JASPER, spec_for
from fakes import ScriptedModel, call, say
from langchain_core.messages import HumanMessage

from hwagent import agent, check
from hwagent.prompts import FALLBACK_TEXT
from hwagent.tools import as_langchain_tools

NEEDED = (agent.make_call_model, agent.make_route_after_model, agent.make_check_node,
          agent.give_up, agent.route_after_check, agent.build_graph,
          check.check_answer, check.extract_claims, check.matches)
GOOD = ("Connaught Drive has High flood risk: 10.4% a year (credible range 0%-25%), "
        "evidence grade C.")


def run(script, **kw):
    m = ScriptedModel(script=script, seen=[])
    r = agent.answer("What is the flood risk at Connaught Drive, Jasper?", model=m,
                     tools=as_langchain_tools(), max_revisions=kw.pop("max_revisions", 1), **kw)
    return r, m


@spec_for(*NEEDED)
def test_tool_then_good_answer():
    r, m = run([call("assess_property", address=JASPER), say(GOOD)])
    assert r.answer == GOOD
    assert [c["name"] for c in r.tool_calls] == ["assess_property"]
    assert r.tool_outputs[0]["flood"]["annual_probability_pct"] == 10.4
    assert r.check["ok"] is True and r.revisions == 0 and r.tool_rounds == 1


@spec_for(*NEEDED)
def test_bad_number_gets_one_revision():
    bad = "Flood risk is 35% a year, grade C."
    r, m = run([call("assess_property", address=JASPER), say(bad), say(GOOD)])
    assert r.answer == GOOD and r.revisions == 1 and r.check["ok"] is True
    note = m.seen[2][-1]                      # what the model saw on its third call
    assert isinstance(note, HumanMessage) and "35" in note.content


@spec_for(*NEEDED)
def test_still_bad_after_revisions_gives_fallback():
    bad = "Flood risk is 35% a year."
    r, _ = run([call("assess_property", address=JASPER), say(bad), say(bad)])
    assert r.answer == FALLBACK_TEXT
    assert r.check["ok"] is False and r.revisions == 1


@spec_for(*NEEDED)
def test_max_revisions_zero_means_no_retry():
    r, _ = run([call("assess_property", address=JASPER), say("It is 35%.")], max_revisions=0)
    assert r.answer == FALLBACK_TEXT and r.revisions == 0


@spec_for(*NEEDED)
def test_endless_tool_calls_stop():
    script = [call("list_available_addresses", call_id=f"c{i}") for i in range(10)]
    r, m = run(script, max_tool_rounds=3)
    assert r.answer == FALLBACK_TEXT
    assert r.tool_rounds == 4 and m.i == 4    # 3 allowed rounds, the 4th asks for more -> give up


@spec_for(*NEEDED)
def test_unknown_address_answer_without_numbers_passes():
    msg = "I have no HazardWise report for that address, so I cannot give risk numbers."
    r, _ = run([call("assess_property", address="10 Downing St, London"), say(msg)])
    assert "error" in r.tool_outputs[0]
    assert r.answer == msg and r.check["ok"] is True


@spec_for(*NEEDED)
def test_two_tools_in_one_turn():
    two = call("assess_property", address=JASPER)
    two.tool_calls.append({"name": "get_evidence", "args": {"address": JASPER, "hazard": "flood"},
                           "id": "c2", "type": "tool_call"})
    r, _ = run([two, say(GOOD)])
    assert [c["name"] for c in r.tool_calls] == ["assess_property", "get_evidence"]
    assert len(r.tool_outputs) == 2 and r.tool_rounds == 1


@spec_for(*NEEDED)
def test_answer_without_tools_is_still_checked():
    r, _ = run([say("Most of Jasper has about a 20% flood risk."), say("Please give me an address.")])
    assert r.revisions == 1 and r.answer == "Please give me an address."
