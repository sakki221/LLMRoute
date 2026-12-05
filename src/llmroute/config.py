"""Configuration. Everything is optional: with no file, local models are discovered and used."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

from .models import TIERS

# Well-known OpenAI-compatible endpoints. Anthropic offers an OpenAI-compatible
# surface at this address; check its docs if a feature behaves differently.
BUILTIN_PROVIDERS: dict[str, dict[str, str]] = {
    "openai": {"base_url": "https://api.openai.com/v1", "api_key_env": "OPENAI_API_KEY"},
    "anthropic": {"base_url": "https://api.anthropic.com/v1", "api_key_env": "ANTHROPIC_API_KEY"},
    "openrouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "api_key_env": "OPENROUTER_API_KEY",
    },
}


class ServerCfg(BaseModel):
    host: str = "127.0.0.1"  # local only by default
    port: int = 4000
    api_key_env: str | None = None  # if set, callers must send this key


class PrivacyCfg(BaseModel):
    default: str = "allow-hosted"  # allow-hosted | local-only
    local_only_if: list[str] = Field(default_factory=lambda: ["secrets", "pii"])


class BudgetCfg(BaseModel):
    max_cost_per_request_usd: float | None = None


class ProviderCfg(BaseModel):
    name: str
    base_url: str | None = None
    api_key_env: str | None = None


class HostedModelCfg(BaseModel):
    id: str  # "openai/<model name>"
    context: int = 128_000
    vision: bool = False
    tools: bool = True
    cost_in: float = 0.0
    cost_out: float = 0.0
    capability: float = 100.0


class DiscoveryCfg(BaseModel):
    enabled: bool = True
    refresh_seconds: int = 60
    ollama: list[str] = Field(default_factory=lambda: ["http://localhost:11434"])
    openai_compat: dict[str, str] = Field(
        default_factory=lambda: {
            "lmstudio": "http://localhost:1234/v1",
            "llamacpp": "http://localhost:8080/v1",
        }
    )


class RuleCfg(BaseModel):
    when: dict[str, Any] = Field(default_factory=dict)
    use: list[str]


class LogCfg(BaseModel):
    path: str = "~/.llmroute/decisions.db"


class Config(BaseModel):
    server: ServerCfg = Field(default_factory=ServerCfg)
    prefer: str = "local"
    privacy: PrivacyCfg = Field(default_factory=PrivacyCfg)
    budget: BudgetCfg = Field(default_factory=BudgetCfg)
    providers: list[ProviderCfg] = Field(default_factory=list)
    models: list[HostedModelCfg] = Field(default_factory=list)
    tiers: dict[str, list[str]] = Field(default_factory=dict)
    rules: list[RuleCfg] = Field(default_factory=list)
    fallback: list[str] = Field(default_factory=list)
    discovery: DiscoveryCfg = Field(default_factory=DiscoveryCfg)
    log: LogCfg = Field(default_factory=LogCfg)
    request_timeout_seconds: float = 120.0
    first_token_timeout_seconds: float = 30.0

    def provider(self, name: str) -> ProviderCfg | None:
        for p in self.providers:
            if p.name == name:
                base = BUILTIN_PROVIDERS.get(name, {})
                return ProviderCfg(
                    name=name,
                    base_url=p.base_url or base.get("base_url"),
                    api_key_env=p.api_key_env or base.get("api_key_env"),
                )
        if name in BUILTIN_PROVIDERS:
            b = BUILTIN_PROVIDERS[name]
            return ProviderCfg(name=name, base_url=b["base_url"], api_key_env=b["api_key_env"])
        return None

    def validate_tiers(self) -> None:
        bad = [t for t in self.tiers if t not in TIERS]
        if bad:
            raise ValueError(f"Unknown tier(s) in config: {bad}. Use one of {list(TIERS)}.")


def load_config(path: str | os.PathLike[str] | None = None) -> Config:
    """Load config from a path, $LLMROUTE_CONFIG, ./router.yaml, or fall back to defaults."""
    candidates = [path, os.environ.get("LLMROUTE_CONFIG"), "router.yaml"]
    for c in candidates:
        if c and Path(c).expanduser().is_file():
            data = yaml.safe_load(Path(c).expanduser().read_text()) or {}
            cfg = Config.model_validate(data)
            cfg.validate_tiers()
            return cfg
    if path:
        raise FileNotFoundError(f"Config file not found: {path}")
    return Config()
