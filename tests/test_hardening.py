"""Regression tests: privacy across steps, secret detection, broken plans, cross-site calls,
the spending cap and compressed streams."""

import gzip
import json
import time

import httpx
import pytest
from fastapi.testclient import TestClient

from llmroute.config import Config
from llmroute.features import inspect_request
from llmroute.orchestrator import parse_plan
from llmroute.server import create_app, trusted_host

BIG = {"id": "openai/big", "cost_in": 50, "cost_out": 100}


def setup(plan="", step_output="fine", gz=False, model=None, **cfg):
    """A client over one local model and one hosted model, plus what the hosted one saw."""
    hosted: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "small:8b"}]})
        body = req.content.decode()
        if req.url.host != "localhost":
            hosted.append(body)
        if gz:
            return httpx.Response(200, headers={"content-encoding": "gzip"},
                                  stream=httpx.ByteStream(gzip.compress(b"data: hello\n\n")))
        text = plan if "You are the planner" in body else (
            "merged" if "combining the work" in body else step_output)
        return httpx.Response(200, json={"choices": [{"message": {"content": text}}]})

    config = Config.model_validate({
        "log": {"path": ":memory:"}, "discovery": {"openai_compat": {}},
        "models": [model or BIG], "tiers": {"complex": ["openai/big"]}, **cfg})
    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return TestClient(create_app(config, http)), hosted


def run_task(client, task):
    run = client.post("/router/tasks", json={"task": task}).json()
    for _ in range(100):
        run = client.get(f"/router/tasks/{run['id']}").json()
        if run["finished"]:
            return run
        time.sleep(0.02)
    raise AssertionError("task never finished")


def steps(*items):
    return json.dumps({"steps": list(items)})


def test_private_step_result_never_reaches_a_hosted_merger():
    plan = steps({"id": "a", "title": "A", "prompt": "look up the contact"},
                 {"id": "b", "title": "B", "prompt": "write a haiku"})
    client, hosted = setup(plan, "it is bob@corp.example")
    with client as c:
        run = run_task(c, "write a contact card")
    assert run["status"] == "done" and run["merger"]["local"] is True
    assert hosted and not any("bob@corp.example" in body for body in hosted)


def test_privacy_follows_a_result_into_a_dependent_hosted_step():
    hard = "Prove and derive, step by step, the optimal architecture and its trade-offs"
    plan = steps({"id": "a", "title": "A", "prompt": "look up the contact"},
                 {"id": "b", "title": "B", "prompt": hard, "depends_on": ["a"]})
    client, hosted = setup(plan, "it is bob@corp.example", tiers={
        "complex": ["openai/big"], "reasoning": ["openai/big"]})
    with client as c:
        run = run_task(c, "write a contact card")
    assert run["steps"][1]["local"] is True
    assert not any("bob@corp.example" in body for body in hosted)


@pytest.mark.parametrize("plan", ['{"steps": 5}', steps({"prompt": "x", "depends_on": 3}),
                                  steps("not a step"), "[]", "no json at all"])
def test_malformed_plans_still_finish(plan):
    client, _ = setup(plan)
    with client as c:
        assert run_task(c, "hi there")["status"] == "done"


def test_plan_ids_are_unique():
    plan = parse_plan(steps({"id": "s2", "prompt": "x"}, {"id": "s2", "prompt": "y"},
                            {"id": "s2", "prompt": "z"}), "t")
    assert len({s.id for s in plan}) == 3


@pytest.mark.parametrize("text,kind", [
    ("gsk_" + "a1B2" * 13, "groq key"),
    ("AIza" + "Sy12" * 8 + "abc", "google key"),
    ("github_pat_" + "a1B2" * 20, "github token"),
    ("xoxb-123456789012-abcdefghijkl", "slack token"),
    ("card 4242 4242 4242 4242 please", "card number"),
])
def test_private_content_is_recognised(text, kind):
    f = inspect_request({"messages": [{"role": "user", "content": text}]})
    assert f.private_reasons == [kind]


@pytest.mark.parametrize("text", ["event at 1733850000000", "id 4242 4242 4242 4241"])
def test_ordinary_long_numbers_are_not_cards(text):
    assert not inspect_request({"messages": [{"role": "user", "content": text}]}).private


def test_secrets_in_tool_call_arguments_are_private():
    args = json.dumps({"note": "line\nghp_" + "a1B2" * 9})
    call = {"role": "assistant", "content": None,
            "tool_calls": [{"type": "function", "function": {"name": "f", "arguments": args}}]}
    assert inspect_request({"messages": [call]}).private_reasons[0] == "github token"


CHAT = {"model": "openai/big", "messages": [{"role": "user", "content": "hi"}]}


@pytest.mark.parametrize("headers", [
    {"origin": "https://evil.example"}, {"origin": "null"}, {"host": "evil.example"},
    {"host": "evil.example", "origin": "http://evil.example"}])
def test_other_websites_are_refused(headers):
    client, hosted = setup()
    with client as c:
        r = c.post("/v1/chat/completions", content=json.dumps(CHAT),
                   headers={"content-type": "text/plain", **headers})
    assert r.status_code == 403 and not hosted


def test_own_dashboard_and_allowed_sites_are_accepted():
    client, _ = setup(server={"allowed_origins": ["http://localhost:3000"]})
    with client as c:
        for origin in ("http://testserver", "http://localhost:3000"):
            headers = {"origin": origin}
            assert c.post("/v1/chat/completions", json=CHAT, headers=headers).status_code == 200


def test_trusted_hosts():
    good = ["localhost:4000", "127.0.0.1:4000", "[::1]:4000", "192.168.1.5", "llmroute:4000"]
    assert all(trusted_host(h, []) for h in good)
    assert not trusted_host("evil.example:4000", []) and not trusted_host("", [])
    assert trusted_host("llm.home.example", ["llm.home.example"])


def test_spending_cap_covers_named_and_unpriced_models():
    cap = {"max_cost_per_request_usd": 0.0001}
    with setup(budget=cap)[0] as c:
        r = c.post("/v1/chat/completions", json=CHAT)
    assert r.status_code == 422 and "over budget" in r.text
    client, hosted = setup(budget=cap, model={"id": "openai/big"})
    with client as c:
        assert "no price set" in c.post("/v1/chat/completions", json=CHAT).text
        c.post("/v1/chat/completions", json={**CHAT, "model": "auto-best"})
    assert not hosted


def test_compressed_streams_are_decoded():
    with setup(gz=True)[0] as c:
        r = c.post("/v1/chat/completions", json={**CHAT, "stream": True})
    assert r.content == b"data: hello\n\n"
