"""Spreading work over free providers, and riding out "too many requests"."""

import asyncio

import httpx

from llmroute.config import Config, ProviderCfg
from llmroute.executor import AllFailedError, Executor, retry_after_seconds
from llmroute.health import Health
from llmroute.models import ModelInfo
from llmroute.orchestrator import ProviderPool, spread_note


def m(mid, local=False, cap=50.0, cost=0.0, known=True):
    provider, name = mid.split("/", 1)
    return ModelInfo(mid, provider, name, f"http://{provider}.test/v1", local,
                     capability=cap, cost_in=cost, cost_out=cost, cost_known=known)


def test_retry_after_parsing():
    assert retry_after_seconds({"Retry-After": "7"}) == 7
    assert retry_after_seconds({"x-ratelimit-reset-tokens": "2m59.5s"}) == 179.5
    assert retry_after_seconds({"x-ratelimit-reset-requests": "120ms"}) == 0.12
    assert retry_after_seconds({}) is None


def test_pool_spreads_parallel_steps_over_providers():
    cfg = Config(providers=[ProviderCfg(name="groq", max_concurrent=1),
                            ProviderCfg(name="gemini", max_concurrent=1)])
    pool = ProviderPool(cfg, Health())
    cands = [m("groq/oss", cap=70), m("gemini/flash", cap=60), m("openrouter/free", cap=55)]

    async def go():
        a = await pool.acquire(cands)
        b = await pool.acquire(cands)
        c = await pool.acquire(cands)
        return a, b, c

    a, b, c = asyncio.run(go())
    assert [a.provider, b.provider, c.provider] == ["groq", "gemini", "openrouter"]


def test_pool_never_swaps_in_a_paid_unpriced_or_much_weaker_model():
    pool = ProviderPool(Config(), Health())
    first = m("groq/oss", cap=70)
    opts = pool.options([first, m("openai/gpt", cap=100, cost=2.0),
                         m("x/unpriced", cap=90, known=False), m("y/tiny", cap=10)])
    assert opts == [first]


def test_pool_local_gpu_runs_one_at_a_time_then_free_hosted_helps():
    pool = ProviderPool(Config(), Health())
    cands = [m("ollama/qwen3:8b", local=True, cap=8), m("groq/oss", cap=70)]

    async def go():
        a = await pool.acquire(cands)
        b = await pool.acquire(cands)
        await pool.release(a)
        c = await pool.acquire(cands)
        return a, b, c

    a, b, c = asyncio.run(go())
    assert a.local and not b.local and c.local
    assert "same time" in spread_note(cands[0], b, Health())


def _ok(model):
    return httpx.Response(200, json={"choices": [{"message": {"content": f"hi from {model}"}}],
                                     "usage": {"prompt_tokens": 1, "completion_tokens": 1}})


def test_429_moves_to_another_provider_and_rests_the_first():
    def handler(request):
        if request.url.host == "groq.test":
            return httpx.Response(429, headers={"retry-after": "20"})
        return _ok("gemini")

    h = Health()
    ex = Executor(httpx.AsyncClient(transport=httpx.MockTransport(handler)), h)
    r = asyncio.run(ex.run([m("groq/oss"), m("gemini/flash")], {"messages": []}))
    assert r.model.id == "gemini/flash" and r.fallbacks == 1
    assert not h.is_available("groq/oss") and h.seconds_until_available("groq/oss") > 15


def test_all_rate_limited_waits_briefly_then_retries(monkeypatch):
    calls = {"n": 0}
    slept = []

    def handler(request):
        calls["n"] += 1
        if calls["n"] <= 2:
            return httpx.Response(429, headers={"retry-after": "3"})
        return _ok("x")

    async def fake_sleep(s):
        slept.append(s)

    monkeypatch.setattr("llmroute.executor.asyncio.sleep", fake_sleep)
    ex = Executor(httpx.AsyncClient(transport=httpx.MockTransport(handler)), Health())
    r = asyncio.run(ex.run([m("groq/oss"), m("gemini/flash")], {"messages": []}))
    assert slept == [3.0] and r.model.id == "groq/oss"


def test_long_rate_limit_fails_fast_instead_of_hanging():
    def handler(request):
        return httpx.Response(429, headers={"retry-after": "3600"})

    ex = Executor(httpx.AsyncClient(transport=httpx.MockTransport(handler)), Health())
    try:
        asyncio.run(ex.run([m("groq/oss")], {"messages": []}))
        raise AssertionError("should have failed")
    except AllFailedError as e:
        assert "429" in str(e)


def test_503_is_retried_once_on_the_same_model(monkeypatch):
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        return httpx.Response(503) if calls["n"] == 1 else _ok("x")

    async def no_sleep(s):
        pass

    monkeypatch.setattr("llmroute.executor.asyncio.sleep", no_sleep)
    ex = Executor(httpx.AsyncClient(transport=httpx.MockTransport(handler)), Health())
    r = asyncio.run(ex.run([m("gemini/flash"), m("groq/oss")], {"messages": []}))
    assert r.model.id == "gemini/flash" and calls["n"] == 2


def test_provider_down_falls_back_to_the_next(monkeypatch):
    def handler(request):
        return httpx.Response(503) if request.url.host == "gemini.test" else _ok("groq")

    async def no_sleep(s):
        pass

    monkeypatch.setattr("llmroute.executor.asyncio.sleep", no_sleep)
    ex = Executor(httpx.AsyncClient(transport=httpx.MockTransport(handler)), Health())
    r = asyncio.run(ex.run([m("gemini/flash"), m("groq/oss")], {"messages": []}))
    assert r.model.id == "groq/oss" and r.fallbacks == 1


def test_env_txt_hint(tmp_path, monkeypatch):
    from llmroute.config import env_txt_hint

    monkeypatch.chdir(tmp_path)
    assert env_txt_hint() is None
    (tmp_path / ".env.txt").write_text("GROQ_API_KEY=x")
    assert "ren .env.txt .env" in env_txt_hint()
    (tmp_path / ".env").write_text("GROQ_API_KEY=x")
    assert env_txt_hint() is None
