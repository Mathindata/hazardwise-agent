"""All settings come from environment variables (or a .env file you load yourself).

HW_BACKEND        cached | live                     (default: cached)
HW_FIXTURES       folder of saved report.json files  (default: fixtures/reports)
HW_HAZARDWISE     path to your hazardwise repo, for live mode
HW_PROVIDER       ollama | anthropic | openai         (default: ollama)
HW_MODEL          model name for that provider        (default per provider)
OLLAMA_BASE_URL   default http://localhost:11434
ANTHROPIC_API_KEY / OPENAI_API_KEY  for the API providers
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DEFAULT_MODELS = {
    "ollama": "qwen2.5:7b-instruct",
    "anthropic": "claude-haiku-5-5",
    "openai": "gpt-4.1-mini",
}


@dataclass
class Settings:
    backend: str = field(default_factory=lambda: os.getenv("HW_BACKEND", "cached"))
    fixtures: Path = field(default_factory=lambda: Path(
        os.getenv("HW_FIXTURES", ROOT / "fixtures" / "reports")))
    hazardwise_path: str | None = field(default_factory=lambda: os.getenv("HW_HAZARDWISE"))
    provider: str = field(default_factory=lambda: os.getenv("HW_PROVIDER", "ollama"))
    model: str | None = field(default_factory=lambda: os.getenv("HW_MODEL"))
    max_tool_rounds: int = field(default_factory=lambda: int(os.getenv("HW_MAX_TOOL_ROUNDS", "6")))

    @property
    def model_name(self) -> str:
        return self.model or DEFAULT_MODELS[self.provider]


def make_backend(s: Settings | None = None):
    from .backends import CachedBackend, LiveBackend
    s = s or Settings()
    if s.backend == "live":
        return LiveBackend(s.hazardwise_path, save_to=s.fixtures)
    if s.backend == "cached":
        return CachedBackend(s.fixtures)
    raise ValueError(f"HW_BACKEND must be 'cached' or 'live', got {s.backend!r}")
