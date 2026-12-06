"""The HazardWise agent: a LangGraph loop with a number check before every answer.

    question
       |
       v
   [model] --tool calls--> [tools] --+
       ^                             |
       +-----------------------------+
       |
       | no tool calls (a draft answer)
       v
   [check] --numbers ok--> END (final = draft)
       |
       +--bad numbers, revisions left--> back to [model] with a note listing the bad numbers
       +--bad numbers, no revisions left--> END (final = FALLBACK_TEXT)

   Too many tool rounds --> [give_up] --> END (final = FALLBACK_TEXT)

Design notes and the reasons for each guard: docs/agent_outline.md.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Callable

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

from . import check as check_module
from .check import CheckResult
from .prompts import FALLBACK_TEXT, REVISION_PROMPT, SYSTEM_PROMPT

# ---------------------------------------------------------------- provided (plumbing)


class AgentState(MessagesState):
    """messages (from MessagesState) plus our own counters and results."""
    tool_rounds: int          # how many times the model has asked for tools
    revisions: int            # how many times the check sent a draft back
    check: dict | None        # last CheckResult, as a dict
    final: str | None         # the answer that goes to the user; set once, then END


def tool_outputs_from(messages) -> list[dict]:
    """The dicts the tools returned, read back from the ToolMessages in the conversation."""
    outs = []
    for m in messages:
        if isinstance(m, ToolMessage):
            c = m.content
            if isinstance(c, list):  # some providers wrap content in blocks
                c = "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in c)
            try:
                outs.append(json.loads(c))
            except (json.JSONDecodeError, TypeError):
                outs.append({"text": str(c)})
    return outs


def last_ai(messages) -> AIMessage | None:
    for m in reversed(messages):
        if isinstance(m, AIMessage):
            return m
    return None


def text_of(msg: AIMessage) -> str:
    """Plain text of an AI message (Anthropic can return a list of content blocks)."""
    c = msg.content
    if isinstance(c, str):
        return c
    return "".join(b.get("text", "") for b in c if isinstance(b, dict) and b.get("type") == "text")


# ---------------------------------------------------------------- the loop


def make_call_model(model) -> Callable[[AgentState], dict]:
    """The [model] node: call the model (tools already bound) on the conversation so far.
    Counts a tool round whenever the reply asks for tools."""
    def call_model(state: AgentState) -> dict:
        reply = model.invoke(state["messages"])
        update = {"messages": [reply]}
        if reply.tool_calls:
            update["tool_rounds"] = state.get("tool_rounds", 0) + 1
        return update
    return call_model


def make_route_after_model(max_tool_rounds: int) -> Callable[[AgentState], str]:
    """After [model]: run the tools, give up after too many rounds, or check a draft answer."""
    def route(state: AgentState) -> str:
        msg = last_ai(state["messages"])
        if msg.tool_calls:
            return "tools" if state.get("tool_rounds", 0) <= max_tool_rounds else "give_up"
        return "check"
    return route


def make_check_node(checker: Callable[[str, list[dict]], CheckResult],
                    max_revisions: int) -> Callable[[AgentState], dict]:
    """The [check] node: verify every number in the draft against the tool outputs.
    ok -> final answer; bad and revisions left -> one note back to the model; else fallback."""
    def check(state: AgentState) -> dict:
        draft = text_of(last_ai(state["messages"]))
        result = checker(draft, tool_outputs_from(state["messages"]))
        update = {"check": asdict(result)}
        if result.ok:
            update["final"] = draft
        elif state.get("revisions", 0) < max_revisions:
            update["messages"] = [HumanMessage(REVISION_PROMPT.format(
                unsupported=", ".join(result.unsupported)))]
            update["revisions"] = state.get("revisions", 0) + 1
        else:
            update["final"] = FALLBACK_TEXT
        return update
    return check


def give_up(state: AgentState) -> dict:
    """The [give_up] node: too many tool rounds, so no answer we can stand behind."""
    return {"final": FALLBACK_TEXT}


def route_after_check(state: AgentState) -> str:
    """After [check]: stop once an answer is final, otherwise let the model revise."""
    return END if state.get("final") else "model"


def build_graph(model, tools, *, checker=None, max_tool_rounds: int = 6,
                max_revisions: int = 1):
    """Wire model -> tools -> model ... -> check -> END (or one revision, or give_up)."""
    checker = checker or check_module.check_answer
    g = StateGraph(AgentState)
    g.add_node("model", make_call_model(model.bind_tools(tools)))
    g.add_node("tools", ToolNode(tools))
    g.add_node("check", make_check_node(checker, max_revisions))
    g.add_node("give_up", give_up)
    g.add_edge(START, "model")
    g.add_conditional_edges("model", make_route_after_model(max_tool_rounds),
                            ["tools", "check", "give_up"])
    g.add_edge("tools", "model")
    g.add_conditional_edges("check", route_after_check, ["model", END])
    g.add_edge("give_up", END)
    return g.compile()


# ---------------------------------------------------------------- provided (plumbing)


@dataclass
class AgentResult:
    question: str
    answer: str
    tool_calls: list[dict] = field(default_factory=list)   # [{"name":..., "args":...}]
    tool_outputs: list[dict] = field(default_factory=list)
    check: dict | None = None
    revisions: int = 0
    tool_rounds: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


def answer(question: str, *, model=None, tools=None, settings=None, **graph_kwargs) -> AgentResult:
    """Run the agent on one question. Used by the API, the CLI and the evals."""
    from .config import Settings
    from .llm import make_chat_model
    from .tools import as_langchain_tools

    s = settings or Settings()
    model = model if model is not None else make_chat_model(s)
    tools = tools if tools is not None else as_langchain_tools()
    graph_kwargs.setdefault("max_tool_rounds", s.max_tool_rounds)
    graph = build_graph(model, tools, **graph_kwargs)
    state = graph.invoke(
        {"messages": [SystemMessage(SYSTEM_PROMPT), HumanMessage(question)],
         "tool_rounds": 0, "revisions": 0, "check": None, "final": None},
        {"recursion_limit": 4 * (graph_kwargs["max_tool_rounds"] + 4)})
    msgs = state["messages"]
    calls = [{"name": tc["name"], "args": tc["args"]}
             for m in msgs if isinstance(m, AIMessage) for tc in (m.tool_calls or [])]
    return AgentResult(question=question, answer=state.get("final") or FALLBACK_TEXT,
                       tool_calls=calls, tool_outputs=tool_outputs_from(msgs),
                       check=state.get("check"), revisions=state.get("revisions", 0),
                       tool_rounds=state.get("tool_rounds", 0))


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description="Ask the HazardWise agent a question.")
    ap.add_argument("question")
    ap.add_argument("--json", action="store_true", help="print the full result")
    a = ap.parse_args()
    r = answer(a.question)
    print(json.dumps(r.to_dict(), indent=1) if a.json else r.answer)


if __name__ == "__main__":
    main()
