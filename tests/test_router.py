import httpx
import pytest

from llmroute.config import Config, HostedModelCfg, RuleCfg
from llmroute.features import inspect_request
from llmroute.health import Health
from llmroute.models import ModelInfo, NoRouteError, Prefs
from llmroute.registry import Registry
from llmroute.router import route


def local(name, cap, vision=False, tools=True, ctx=8192):
    return ModelInfo(f"ollama/{name}", "ollama", name, "http://x/v1", True,
                     capability=cap, vision=vision, tools=tools, context=ctx)


def hosted(name, cap=100, cost=(1.0, 2.0)):
    return ModelInfo(f"openai/{name}", "openai", name, "http://y/v1", False,
                     api_key_env="K", capability=cap, cost_in=cost[0], cost_out=cost[1],
                     context=128_000, vision=True, tools=True)


def make_registry(models, config=None):
    reg = Registry(config or Config(), httpx.AsyncClient())
    reg.models = {m.id: m for m in models}
    return reg


def req(text, **kw):
    return inspect_request({"messages": [{"role": "user", "content": text}], **kw})


MODELS = [local("llama3.1:8b", 8), local("qwen2.5:32b", 32), hosted("big")]


def test_simple_goes_to_smallest_local():
    d = route(req("What is the capital of France?"), Prefs(), make_registry(MODELS),
              Config(), Health())
    assert d.candidates[0].id == "ollama/llama3.1:8b"
    assert "tier=simple" in d.reason


def test_reasoning_goes_to_hosted_when_local_too_weak():
    f = req("Prove this step by step and analyze every edge case.")
    d = route(f, Prefs(), make_registry(MODELS), Config(), Health())
    assert d.candidates[0].id == "openai/big"


def test_best_prefers_strongest():
    d = route(req("hi"), Prefs(prefer="best"), make_registry(MODELS), Config(), Health())
    assert d.candidates[0].id == "openai/big"


def test_cheapest_prefers_free_local():
    d = route(req("hi"), Prefs(prefer="cheapest"), make_registry(MODELS), Config(), Health())
    assert d.candidates[0].local


def test_private_never_picks_hosted_and_errors_if_no_local():
    f = req("my key is sk-abcdefghijklmnopqrstuvwxyz123456")
    d = route(f, Prefs(), make_registry(MODELS), Config(), Health())
    assert all(m.local for m in d.candidates)
    with pytest.raises(NoRouteError, match="stay on your machine"):
        route(f, Prefs(), make_registry([hosted("big")]), Config(), Health())


def test_vision_filter():
    f = inspect_request({"messages": [{"role": "user", "content": [
        {"type": "text", "text": "what is this"},
        {"type": "image_url", "image_url": {"url": "data:,x"}}]}]})
    d = route(f, Prefs(), make_registry(MODELS), Config(), Health())
    assert [m.id for m in d.candidates] == ["openai/big"]


def test_context_filter():
    f = req("x" * 80_000)  # ~20k tokens
    d = route(f, Prefs(), make_registry(MODELS), Config(), Health())
    assert d.candidates[0].id == "openai/big"


def test_unhealthy_model_is_skipped():
    h = Health(failure_threshold=1)
    h.record_failure("ollama/llama3.1:8b")
    d = route(req("hi"), Prefs(), make_registry(MODELS), Config(), h)
    assert d.candidates[0].id != "ollama/llama3.1:8b"


def test_budget_excludes_expensive():
    d = route(req("hi"), Prefs(prefer="best", max_cost_usd=0.0), make_registry(MODELS),
              Config(), Health(), max_tokens=100)
    assert d.candidates[0].local


def test_tier_mapping_and_rules_and_fallback():
    cfg = Config(tiers={"simple": ["openai/big"]}, fallback=["ollama/llama3.1:8b"])
    d = route(req("hi"), Prefs(), make_registry(MODELS, cfg), cfg, Health())
    assert d.candidates[0].id == "openai/big"
    assert "ollama/llama3.1:8b" in [m.id for m in d.candidates]

    cfg = Config(rules=[RuleCfg(when={"contains": "sql"}, use=["ollama/qwen2.5:32b"])])
    d = route(req("write some SQL"), Prefs(), make_registry(MODELS, cfg), cfg, Health())
    assert d.candidates[0].id == "ollama/qwen2.5:32b"
    assert "rule matched" in d.reason


def test_no_models_message():
    with pytest.raises(NoRouteError, match="No models found"):
        route(req("hi"), Prefs(), make_registry([]), Config(), Health())


def test_hosted_config_builds_registry():
    cfg = Config(models=[HostedModelCfg(id="openai/some-model", cost_in=1, cost_out=2)])
    reg = Registry(cfg, httpx.AsyncClient())
    assert reg._hosted["openai/some-model"].base_url == "https://api.openai.com/v1"


def test_plain_summary_is_human_readable():
    from llmroute.router import plain_summary

    local = ModelInfo("ollama/qwen3:8b", "ollama", "qwen3:8b", "http://x/v1", True, capability=8)
    from llmroute.models import Features

    f = Features(tier="simple")
    text = plain_summary(f, Prefs(), "auto", local, False)
    assert text == "Looks like a quick question: qwen3:8b on this computer can handle it, for free."
    f = Features(tier="simple", private=True, private_reasons=["email"])
    assert plain_summary(f, Prefs(), "auto", local, False).startswith(
        "Contains private details (email), so it stays on this computer"
    )


def test_decision_carries_a_summary():
    d = route(req("What is the capital of France?"), Prefs(), make_registry(MODELS),
              Config(), Health())
    assert d.summary and "tier=" not in d.summary
