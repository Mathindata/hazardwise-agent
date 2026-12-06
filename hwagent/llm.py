"""One function that gives you a chat model, whichever provider is configured.

Every provider returns a LangChain chat model with the same interface, so agent.py does
not care which one it gets:  model.bind_tools(tools).invoke(messages)
"""
from __future__ import annotations

import os

from .config import Settings


def make_chat_model(s: Settings | None = None, temperature: float = 0.0):
    s = s or Settings()
    if s.provider == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(model=s.model_name, temperature=temperature,
                          base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"))
    if s.provider == "anthropic":
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(model=s.model_name, temperature=temperature, max_tokens=1024)
    if s.provider == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=s.model_name, temperature=temperature)
    raise ValueError(f"HW_PROVIDER must be ollama, anthropic or openai, got {s.provider!r}")
