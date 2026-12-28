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
    # Free tiers available (no card needed at the time of writing). See docs/FREE_SETUP.md.
    "groq": {"base_url": "https://api.groq.com/openai/v1", "api_key_env": "GROQ_API_KEY"},
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
        "api_key_env": "GEMINI_API_KEY",
    },
}


class ServerCfg(BaseModel):
    host: str = "127.0.0.1"  # local only by default
    port: int = 4000
    api_key_env: str | None = None  # if set, callers must send this key
    # Without a key, other websites are refused. Name the ones you trust here.
    allowed_hosts: list[str] = Field(default_factory=list)  # e.g. "llm.home.example"
    allowed_origins: list[str] = Field(default_factory=list)  # e.g. "http://localhost:3000"


class PrivacyCfg(BaseModel):
    default: str = "allow-hosted"  # allow-hosted | local-only
    local_only_if: list[str] = Field(default_factory=lambda: ["secrets", "pii"])


class BudgetCfg(BaseModel):
    max_cost_per_request_usd: float | None = None


class ProviderCfg(BaseModel):
    name: str
    base_url: str | None = None
    api_key_env: str | None = None
    # How many requests a task may send to this provider at the same time. Free tiers
    # limit requests and tokens per minute, so spreading work over providers beats
    # piling it on one. Unset: 1 for local servers (one GPU), 2 for hosted ones.
    max_concurrent: int | None = None


class HostedModelCfg(BaseModel):
    id: str  # "openai/<model name>"
    context: int = 128_000
    vision: bool = False
    tools: bool = True
    cost_in: float | None = None  # USD per million tokens; None = not set (treated as 0)
    cost_out: float | None = None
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


class SupportCfg(BaseModel):
    """The support agent. Without settings it runs the built-in sample shop."""

    shop: str = "Tidepool Goods"
    docs: str | None = None  # folder of Markdown files; default: the sample shop's
    orders: str | None = None  # JSON file of orders; default: the sample shop's
    path: str | None = None  # conversations; default: support.db next to the decision log
    refund_limit_usd: float = 50.0  # above this, a person decides
    refund_window_days: int = 30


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
    support: SupportCfg = Field(default_factory=SupportCfg)
    request_timeout_seconds: float = 120.0
    first_token_timeout_seconds: float = 30.0
    # When every model answered "too many requests" and asked us to wait at most this
    # long, wait and try once more instead of failing.
    rate_limit_max_wait_seconds: float = 30.0

    def provider(self, name: str) -> ProviderCfg | None:
        for p in self.providers:
            if p.name == name:
                base = BUILTIN_PROVIDERS.get(name, {})
                return ProviderCfg(
                    name=name,
                    base_url=p.base_url or base.get("base_url"),
                    api_key_env=p.api_key_env or base.get("api_key_env"),
                    max_concurrent=p.max_concurrent,
                )
        if name in BUILTIN_PROVIDERS:
            b = BUILTIN_PROVIDERS[name]
            return ProviderCfg(name=name, base_url=b["base_url"], api_key_env=b["api_key_env"])
        return None

    def max_concurrent(self, provider: str, local: bool) -> int:
        for p in self.providers:
            if p.name == provider and p.max_concurrent:
                return max(1, p.max_concurrent)
        return 1 if local else 2

    def support_path(self) -> str:
        if self.support.path or self.log.path == ":memory:":
            return self.support.path or ":memory:"
        return str(Path(self.log.path).with_name("support.db"))

    def validate_tiers(self) -> None:
        bad = [t for t in self.tiers if t not in TIERS]
        if bad:
            raise ValueError(f"Unknown tier(s) in config: {bad}. Use one of {list(TIERS)}.")


def env_txt_hint(config_path: str | None = None) -> str | None:
    """Notepad on Windows likes to save `.env` as `.env.txt`, and hides the `.txt`."""
    folders = {Path.cwd()}
    if config_path:
        folders.add(Path(config_path).expanduser().resolve().parent)
    for d in folders:
        if (d / ".env.txt").is_file() and not (d / ".env").is_file():
            return (f"Found {d / '.env.txt'} but no .env. Notepad added .txt to the name. "
                    "Rename it: in Command Prompt run  ren .env.txt .env  "
                    "(in PowerShell:  Rename-Item .env.txt .env)")
    return None


def load_dotenv(path: str | os.PathLike[str]) -> list[str]:
    """Read KEY=value lines from a .env file into the environment.

    Variables that are already set win, so a real environment variable always overrides the
    file. Returns the names that were loaded (never the values). Lines starting with # and
    blank lines are skipped; surrounding quotes and an optional `export ` are removed.
    """
    p = Path(path).expanduser()
    if not p.is_file():
        return []
    loaded = []
    for raw in p.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.removeprefix("export ").partition("=")
        key, value = key.strip(), value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if key and key not in os.environ:
            os.environ[key] = value
            loaded.append(key)
    return loaded


def resolve_config_path(path: str | os.PathLike[str] | None = None) -> str | None:
    """The config file load_config would read, or None when it falls back to defaults."""
    for c in [path, os.environ.get("LLMROUTE_CONFIG"), "router.yaml"]:
        if c and Path(c).expanduser().is_file():
            return str(Path(c).expanduser().resolve())
    return None


def load_config(path: str | os.PathLike[str] | None = None) -> Config:
    """Load config from a path, $LLMROUTE_CONFIG, ./router.yaml, or fall back to defaults.

    API keys can live in a `.env` file in the current folder or next to the config file.
    """
    load_dotenv(".env")
    candidates = [path, os.environ.get("LLMROUTE_CONFIG"), "router.yaml"]
    for c in candidates:
        if c and Path(c).expanduser().is_file():
            load_dotenv(Path(c).expanduser().parent / ".env")
            data = yaml.safe_load(Path(c).expanduser().read_text(encoding="utf-8")) or {}
            cfg = Config.model_validate(data)
            cfg.validate_tiers()
            return cfg
    if path:
        raise FileNotFoundError(f"Config file not found: {path}")
    return Config()
