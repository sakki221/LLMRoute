"""Core data types shared across the router."""

from __future__ import annotations

from dataclasses import dataclass, field

TIERS = ("simple", "medium", "complex", "reasoning")


@dataclass
class ModelInfo:
    """One model the router may send a request to."""

    id: str  # "ollama/llama3.1:8b" (provider/name), unique in the registry
    provider: str  # "ollama", "openai", ...
    name: str  # the name the upstream server expects
    base_url: str  # OpenAI-compatible base, e.g. http://localhost:11434/v1
    local: bool
    api_key_env: str | None = None
    context: int = 8192
    vision: bool = False
    tools: bool = False
    cost_in: float = 0.0  # USD per million input tokens
    cost_out: float = 0.0  # USD per million output tokens
    capability: float = 7.0  # rough strength; roughly "billions of parameters"
    cost_known: bool = True  # False when a hosted model's price was not set in config


@dataclass
class Features:
    """Cheap facts about a request. Computed without calling any model."""

    tokens: int = 0
    has_code: bool = False
    has_images: bool = False
    has_tools: bool = False
    reasoning_hits: int = 0
    multi_step_hits: int = 0
    simple_hits: int = 0
    private: bool = False
    private_reasons: list[str] = field(default_factory=list)
    text: str = ""  # kept in memory only, never logged
    score: float = 0.0
    tier: str = "simple"


@dataclass
class Prefs:
    """Per-request preferences, from config defaults plus headers."""

    prefer: str = "local"  # local | cheapest | fastest | best
    local_only: bool = False
    max_cost_usd: float | None = None


@dataclass
class Decision:
    """The outcome of routing one request."""

    candidates: list[ModelInfo]
    tier: str
    reason: str
    private: bool = False
    summary: str = ""  # the same reason in plain words, for people


class NoRouteError(Exception):
    """Raised when no model can serve a request. The message is shown to the caller."""
