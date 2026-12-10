"""End to end through the HTTP API, with fake Ollama and hosted servers."""

import json

import httpx
import pytest
from fastapi.testclient import TestClient

from llmroute.config import Config, HostedModelCfg, ProviderCfg
from llmroute.server import create_app


def chat_reply(model, text="ok"):
    return {"id": "x", "object": "chat.completion", "model": model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                         "finish_reason": "stop"}]}


class Fake:
    """Pretends to be Ollama on :11434 and a hosted provider at hosted.test."""

    def __init__(self, ollama_status=200, hosted_status=200):
        self.ollama_status = ollama_status
        self.hosted_status = hosted_status
        self.calls = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        self.calls.append(url)
        if url.endswith("/api/tags"):
            return httpx.Response(200, json={"models": [
                {"name": "llama3.1:8b", "details": {"parameter_size": "8B"}}]})
        if "localhost:1234" in url or "localhost:8080" in url:
            raise httpx.ConnectError("down")
        body = json.loads(request.content) if request.content else {}
        if "localhost:11434" in url:
            if self.ollama_status != 200:
                return httpx.Response(self.ollama_status, json={"error": "boom"})
            if body.get("stream"):
                # a real stream (not pre-read bytes), like a live upstream server
                return httpx.Response(
                    200,
                    stream=httpx.ByteStream(b'data: {"x":1}\n\ndata: [DONE]\n\n'),
                    headers={"content-type": "text/event-stream"},
                )
            return httpx.Response(200, json=chat_reply(body["model"], "local"))
        if "hosted.test" in url:
            if self.hosted_status != 200:
                return httpx.Response(self.hosted_status, json={"error": "boom"})
            return httpx.Response(200, json=chat_reply(body["model"], "hosted"))
        return httpx.Response(404)


def make_client(fake, **cfg_kw):
    cfg = Config(
        providers=[ProviderCfg(name="acme", base_url="https://hosted.test/v1")],
        models=[HostedModelCfg(id="acme/big", cost_in=1, cost_out=2)],
        log={"path": ":memory:"},
        **cfg_kw,
    )
    http = httpx.AsyncClient(transport=httpx.MockTransport(fake))
    return TestClient(create_app(cfg, http))


def post(c, text, **kw):
    headers = kw.pop("headers", {})
    return c.post("/v1/chat/completions", headers=headers,
                  json={"model": kw.pop("model", "auto"),
                        "messages": [{"role": "user", "content": text}], **kw})


def test_models_lists_virtual_and_real():
    with make_client(Fake()) as c:
        ids = [m["id"] for m in c.get("/v1/models").json()["data"]]
    assert {"auto", "auto-private", "ollama/llama3.1:8b", "acme/big"} <= set(ids)


def test_simple_request_goes_local_with_reason_headers():
    fake = Fake()
    with make_client(fake) as c:
        r = post(c, "What is the capital of France?")
        assert r.status_code == 200
        assert r.json()["choices"][0]["message"]["content"] == "local"
        assert r.headers["x-route-model"] == "ollama/llama3.1:8b"
        assert r.headers["x-route-fallbacks"] == "0"
        assert "tier=simple" in r.headers["x-route-reason"]
        log = c.get("/router/decisions").json()
        assert log[0]["chosen"] == "ollama/llama3.1:8b" and log[0]["status"] == "ok"
        assert "capital" not in json.dumps(log)  # prompts are never logged


def test_falls_back_when_first_choice_fails():
    fake = Fake(ollama_status=500)
    with make_client(fake) as c:
        r = post(c, "What is the capital of France?")
    assert r.status_code == 200
    assert r.headers["x-route-model"] == "acme/big"
    assert r.headers["x-route-fallbacks"] == "1"


def test_private_request_never_reaches_hosted_even_if_local_fails():
    fake = Fake(ollama_status=500)
    with make_client(fake) as c:
        r = post(c, "token sk-abcdefghijklmnopqrstuvwxyz123456 is this valid?")
    assert r.status_code == 502
    assert not any("hosted.test" in u for u in fake.calls)


def test_private_header_blocks_explicit_hosted_model():
    with make_client(Fake()) as c:
        r = post(c, "hello", model="acme/big", headers={"X-Route-Privacy": "local-only"})
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "no_route"


def test_explicit_model_bypasses_routing():
    with make_client(Fake()) as c:
        r = post(c, "hi", model="acme/big")
    assert r.headers["x-route-model"] == "acme/big"


def test_unknown_model_404():
    with make_client(Fake()) as c:
        assert post(c, "hi", model="nope/none").status_code == 404


def test_bad_body_400():
    with make_client(Fake()) as c:
        assert c.post("/v1/chat/completions", json={"model": "auto"}).status_code == 400


def test_client_error_is_passed_through_not_retried():
    fake = Fake(ollama_status=400)
    with make_client(fake) as c:
        r = post(c, "What is the capital of France?")
    assert r.status_code == 400
    assert not any("hosted.test" in u for u in fake.calls)


def test_streaming_passes_through():
    with make_client(Fake()) as c:
        r = post(c, "What is the capital of France?", stream=True)
        assert r.status_code == 200
        assert "[DONE]" in r.text
        assert r.headers["x-route-model"] == "ollama/llama3.1:8b"


def test_api_key_enforced(monkeypatch):
    monkeypatch.setenv("LLMROUTE_KEY", "secret")
    cfg = Config(server={"api_key_env": "LLMROUTE_KEY"}, log={"path": ":memory:"},
                 discovery={"enabled": False})
    http = httpx.AsyncClient(transport=httpx.MockTransport(Fake()))
    with TestClient(create_app(cfg, http)) as c:
        assert c.get("/v1/models").status_code == 401
        ok = c.get("/v1/models", headers={"Authorization": "Bearer secret"})
        assert ok.status_code == 200


@pytest.mark.parametrize("path", ["/health"])
def test_health_open(path):
    with make_client(Fake()) as c:
        assert c.get(path).json()["status"] == "ok"


def test_dashboard_and_ui_endpoints():
    with make_client(Fake()) as c:
        page = c.get("/")
        assert page.status_code == 200 and "LLMRoute" in page.text
        assert c.get("/ui/app.js").status_code == 200
        post(c, "What is the capital of France?")
        st = c.get("/router/stats").json()
        assert st["total"] == 1 and st["local_answered"] == 1
        cfg = c.get("/router/config").json()
        assert "keys" in cfg and "OPENAI" not in json.dumps(cfg).replace("OPENAI_API_KEY", "")
        ex = c.post("/router/explain", json={"prompt": "hi"}).json()
        assert ex["candidates"][0] == "ollama/llama3.1:8b"
        priv = c.post("/router/explain", json={"prompt": "a@b.com", "local_only": True}).json()
        assert priv["private"] and all("acme" not in x for x in priv["candidates"])


def test_serve_passes_config_path(tmp_path, monkeypatch):
    from llmroute.config import resolve_config_path

    monkeypatch.chdir(tmp_path)
    assert resolve_config_path() is None
    (tmp_path / "router.yaml").write_text("prefer: local\n", encoding="utf-8")
    assert resolve_config_path() == str((tmp_path / "router.yaml").resolve())
