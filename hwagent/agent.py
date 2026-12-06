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

Read docs/agent_outline.md, part A, before you start.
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


# ---------------------------------------------------------------- YOUR PART (Matin)


def make_call_model(model) -> Callable[[AgentState], dict]:
    """Return the [model] node: a function state -> update.

    It calls model.invoke(state["messages"]) (the model already has the tools bound),
    returns {"messages": [reply]}, and adds 1 to tool_rounds when the reply has tool_calls.
    """
    raise NotImplementedError("make_call_model: see docs/agent_outline.md, part A")


def make_route_after_model(max_tool_rounds: int) -> Callable[[AgentState], str]:
    """Return the router after [model]. It returns one of "tools", "check", "give_up".

    - reply has tool_calls and tool_rounds <= max_tool_rounds  -> "tools"
    - reply has tool_calls and tool_rounds  > max_tool_rounds  -> "give_up"
    - reply has no tool_calls (it is a draft answer)           -> "check"
    """
    raise NotImplementedError("make_route_after_model: see docs/agent_outline.md, part A")


def make_check_node(checker: Callable[[str, list[dict]], CheckResult],
                    max_revisions: int) -> Callable[[AgentState], dict]:
    """Return the [check] node.

    Run checker(draft_text, tool_outputs). Always store asdict(result) under "check".
    - ok                                   -> set "final" to the draft
    - not ok and revisions < max_revisions -> add a HumanMessage with
                                              REVISION_PROMPT.format(unsupported=...),
                                              and add 1 to revisions (final stays None)
    - not ok and no revisions left         -> set "final" to FALLBACK_TEXT
    """
    raise NotImplementedError("make_check_node: see docs/agent_outline.md, part A")


def give_up(state: AgentState) -> dict:
    """The [give_up] node: too many tool rounds. Set final to FALLBACK_TEXT."""
    raise NotImplementedError("give_up: see docs/agent_outline.md, part A")


def route_after_check(state: AgentState) -> str:
    """After [check]: END when final is set, otherwise back to "model"."""
    raise NotImplementedError("route_after_check: see docs/agent_outline.md, part A")


def build_graph(model, tools, *, checker=None, max_tool_rounds: int = 6,
                max_revisions: int = 1):
    """Wire the nodes into a StateGraph(AgentState) and return graph.compile().

    checker=None means use check.check_answer (look it up here, at call time).

    Nodes: "model", "tools" (ToolNode(tools)), "check", "give_up".
    Bind the tools to the model here: model.bind_tools(tools).
    """
    raise NotImplementedError("build_graph: see docs/agent_outline.md, part A")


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
