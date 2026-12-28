"""Model registry: local discovery plus hosted models declared in config."""

from __future__ import annotations

import logging
import re

import httpx

from .config import Config
from .models import ModelInfo

log = logging.getLogger("llmroute.registry")

# Name-based guesses. Local servers rarely report capabilities, so these are
# heuristics and can be wrong; users can override by declaring a model in config.
_VISION = re.compile(r"llava|vision|-vl|vl:|minicpm-v|gemma3|moondream|bakllava", re.I)
_TOOLS = re.compile(
    r"llama3\.[123]|qwen2\.5|qwen3|mistral|mixtral|command-r|granite|gpt-oss|firefunction", re.I
)
_EMBED = re.compile(r"embed|rerank|bge-|nomic", re.I)
_SIZE = re.compile(r"(\d+(?:\.\d+)?)\s*b\b", re.I)


def guess_capability(name: str, parameter_size: str | None = None) -> float:
    """Rough strength estimate: parameter count in billions, default 7."""
    for text in (parameter_size or "", name):
        m = _SIZE.search(text.replace("-", " ").replace(":", " ").replace("_", " "))
        if m:
            return float(m.group(1))
    return 7.0


def _local_model(provider: str, name: str, base_url: str, size: str | None = None) -> ModelInfo:
    return ModelInfo(
        id=f"{provider}/{name}",
        provider=provider,
        name=name,
        base_url=base_url,
        local=True,
        vision=bool(_VISION.search(name)),
        tools=bool(_TOOLS.search(name)),
        capability=guess_capability(name, size),
    )


async def discover_ollama(client: httpx.AsyncClient, base: str) -> list[ModelInfo]:
    base = base.rstrip("/")
    r = await client.get(f"{base}/api/tags", timeout=2.0)
    r.raise_for_status()
    out = []
    for m in r.json().get("models", []):
        name = m.get("name") or m.get("model")
        if not name or _EMBED.search(name):
            continue
        size = (m.get("details") or {}).get("parameter_size")
        out.append(_local_model("ollama", name, f"{base}/v1", size))
    return out


async def discover_openai_compat(
    client: httpx.AsyncClient, provider: str, base: str
) -> list[ModelInfo]:
    base = base.rstrip("/")
    r = await client.get(f"{base}/models", timeout=2.0)
    r.raise_for_status()
    out = []
    for m in r.json().get("data", []):
        name = m.get("id")
        if name and not _EMBED.search(name):
            out.append(_local_model(provider, name, base))
    return out


class Registry:
    def __init__(self, config: Config, client: httpx.AsyncClient):
        self.config = config
        self.client = client
        self.models: dict[str, ModelInfo] = {}
        self._hosted = self._build_hosted()

    def _build_hosted(self) -> dict[str, ModelInfo]:
        out: dict[str, ModelInfo] = {}
        for m in self.config.models:
            provider, _, name = m.id.partition("/")
            p = self.config.provider(provider)
            if not name or p is None or not p.base_url:
                log.warning("Skipping hosted model %r: unknown provider or bad id", m.id)
                continue
            out[m.id] = ModelInfo(
                id=m.id,
                provider=provider,
                name=name,
                base_url=p.base_url,
                local=False,
                api_key_env=p.api_key_env,
                context=m.context,
                vision=m.vision,
                tools=m.tools,
                cost_in=m.cost_in or 0.0,
                cost_out=m.cost_out or 0.0,
                cost_known=m.cost_in is not None and m.cost_out is not None,
                capability=m.capability,
            )
        return out

    async def refresh(self) -> None:
        found: dict[str, ModelInfo] = {}
        d = self.config.discovery
        if d.enabled:
            for base in d.ollama:
                try:
                    for m in await discover_ollama(self.client, base):
                        found[m.id] = m
                except (httpx.HTTPError, ValueError):
                    pass  # not running; that's normal
            for provider, base in d.openai_compat.items():
                try:
                    for m in await discover_openai_compat(self.client, provider, base):
                        found[m.id] = m
                except (httpx.HTTPError, ValueError):
                    pass
        found.update(self._hosted)
        self.models = found

    def get(self, model_id: str) -> ModelInfo | None:
        return self.models.get(model_id)

    def all(self) -> list[ModelInfo]:
        return sorted(self.models.values(), key=lambda m: (not m.local, m.id))
