"""A scripted chat model for testing the agent without any real LLM.

You give it the list of AI messages it should reply with, in order. Each call to invoke()
returns the next one. bind_tools() returns the same object, so it drops into agent code
that was written for a real model.
"""
from __future__ import annotations

from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult


class ScriptedModel(BaseChatModel):
    script: list[AIMessage]
    seen: list[list[BaseMessage]] = []   # every message list the model was called with
    i: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "ScriptedModel":
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        self.seen.append(list(messages))
        if self.i >= len(self.script):
            raise AssertionError(f"Model was called {self.i + 1} times; script has only "
                                 f"{len(self.script)} replies. The agent loop did not stop.")
        msg = self.script[self.i]
        self.i += 1
        return ChatResult(generations=[ChatGeneration(message=msg)])


def call(tool: str, call_id: str = "c1", **args) -> AIMessage:
    """An AI message that asks to run one tool."""
    return AIMessage(content="", tool_calls=[{"name": tool, "args": args, "id": call_id,
                                               "type": "tool_call"}])


def say(text: str) -> AIMessage:
    """An AI message with a final answer and no tool calls."""
    return AIMessage(content=text)
