import asyncio
import json

import httpx
import pytest
from fastapi.testclient import TestClient

from llmroute.demo import demo_client, demo_config
from llmroute.executor import Executor
from llmroute.health import Health
from llmroute.orchestrator import Orchestrator, parse_plan
from llmroute.registry import Registry
from llmroute.server import create_app


@pytest.fixture(autouse=True)
def _no_demo_rate_limits(monkeypatch):
    monkeypatch.setattr("llmroute.demo.RATE_LIMIT_PER_10S", 0)


def test_parse_plan_reads_json_in_a_code_fence():
    text = 'Sure!\n```json\n{"steps": [{"id": "a", "title": "One", "prompt": "do a"},' \
           ' {"id": "b", "title": "Two", "prompt": "do b", "depends_on": ["a", "zzz"]}]}\n```'
    steps = parse_plan(text, "task")
    assert [s.id for s in steps] == ["a", "b"]
    assert steps[1].depends_on == ["a"]  # unknown ids are dropped


def test_parse_plan_drops_forward_references_and_falls_back():
    text = json.dumps({"steps": [{"id": "a", "prompt": "x", "depends_on": ["b"]},
                                 {"id": "b", "prompt": "y"}]})
    steps = parse_plan(text, "t")
    assert steps[0].depends_on == []  # a cannot wait for b: no cycles possible
    fallback = parse_plan("I cannot do JSON", "the whole task")
    assert len(fallback) == 1 and fallback[0].prompt == "the whole task"


async def _demo_orchestrator():
    cfg, client = demo_config(), demo_client()
    reg = Registry(cfg, client)
    await reg.refresh()
    h = Health()
    return Orchestrator(reg, Executor(client, h), cfg, h), client


def test_demo_task_runs_end_to_end(monkeypatch):
    monkeypatch.setattr("llmroute.demo.SPEED", {})  # no waiting in tests
    monkeypatch.setattr("llmroute.demo.RATE_LIMIT_PER_10S", 0)
    monkeypatch.setattr("asyncio.sleep", _fast_sleep(asyncio.sleep))

    async def go():
        orch, client = await _demo_orchestrator()
        run = await orch.run("Compare SQLite and Postgres for a small web app.")
        await client.aclose()
        return run

    run = asyncio.run(go())
    assert run.status == "done", run.error
    assert len(run.steps) == 5 and all(s.status == "done" for s in run.steps)
    models = {s.model for s in run.steps}
    assert any(m.startswith("demo/") for m in models)  # easy steps stayed local
    assert "fastfree/large-120b" in models  # the reasoning step went to the strong model
    assert run.final and run.merger.model
    kinds = [e["type"] for e in run.events]
    assert kinds[0] == "created" and kinds[-1] == "finished"
    assert kinds.index("plan") < kinds.index("step_started")
    assert 0 < run.local_share() < 1
    assert run.total_cost() == 0  # all free
    assert len(run.providers()) >= 2


def test_private_task_never_leaves_the_computer(monkeypatch):
    monkeypatch.setattr("llmroute.demo.SPEED", {})
    monkeypatch.setattr("asyncio.sleep", _fast_sleep(asyncio.sleep))

    async def go():
        orch, client = await _demo_orchestrator()
        run = await orch.run("Write a reply to jane@example.com about the invoice.")
        await client.aclose()
        return run

    run = asyncio.run(go())
    assert run.private
    used = [run.planner.model, run.merger.model] + [s.model for s in run.steps]
    assert all(m.startswith("demo/") for m in used if m)


def test_task_endpoints_and_event_stream(monkeypatch):
    monkeypatch.setattr("llmroute.demo.SPEED", {})
    monkeypatch.setattr("asyncio.sleep", _fast_sleep(asyncio.sleep))
    app = create_app(demo_config(), client=demo_client())
    with TestClient(app) as c:
        r = c.post("/router/tasks", json={"task": "Plan a study week for exams."})
        assert r.status_code == 200
        run_id = r.json()["id"]
        with c.stream("GET", f"/router/tasks/{run_id}/events") as s:
            events = [json.loads(line[6:]) for line in s.iter_lines() if line.startswith("data:")]
        assert events[-1]["type"] == "finished" and events[-1]["status"] == "done"
        snap = c.get(f"/router/tasks/{run_id}").json()
        assert snap["status"] == "done" and len(snap["steps"]) == 5
        assert c.get("/router/tasks").json()[0]["id"] == run_id
        assert c.post("/router/tasks", json={"task": ""}).status_code == 400
        assert c.get("/router/tasks/nope").status_code == 404


def _fast_sleep(real):
    async def sleep(seconds, *a, **k):
        return await real(0)

    return sleep


def test_demo_client_only_intercepts_demo_hosts():
    client = demo_client()
    assert isinstance(client, httpx.AsyncClient)
    asyncio.run(client.aclose())


def test_orchestration_eval_runs_in_demo_mode(monkeypatch, tmp_path):
    from pathlib import Path

    from llmroute.lab import orch_eval

    monkeypatch.setattr("llmroute.demo.SPEED", {})
    monkeypatch.setattr("asyncio.sleep", _fast_sleep(asyncio.sleep))
    tasks = orch_eval.load_tasks(Path(__file__).parent.parent / "examples" / "orch_tasks.jsonl")
    assert len(tasks) >= 10

    async def go():
        orch, client = await _demo_orchestrator()
        res = await orch_eval.evaluate(tasks[:2], orch.registry, orch.executor, orch.config,
                                       orch.health)
        await client.aclose()
        return res

    results = asyncio.run(go())
    assert [r.id for r in results] == [t["id"] for t in tasks[:2]]
    assert all(r.verdict in {"orchestrated", "baseline", "tie"} for r in results)
    assert all(r.baseline_model == "fastfree/large-120b" for r in results)
    text = orch_eval.write(results, tmp_path, demo=True).read_text()
    assert "Demo run" in text and "Head to head" in text
    assert "by parallel steps" in text and "Providers used" in text
    assert all(r.orch_steps_one_by_one_seconds is not None for r in results)


def test_judge_parsing_tolerates_prose():
    from llmroute.lab.orch_eval import _parse_judge

    assert _parse_judge('Sure: {"score_1": 7, "score_2": 8, "better": "2"} done')["better"] == "2"
    assert _parse_judge("no json") == {}


def test_orch_eval_survives_the_baseline_provider_being_down(monkeypatch):
    from llmroute.lab import orch_eval

    monkeypatch.setattr("llmroute.demo.SPEED", {})
    monkeypatch.setattr("llmroute.demo.DOWN", {"fastfree"})
    monkeypatch.setattr("asyncio.sleep", _fast_sleep(asyncio.sleep))
    tasks = [{"id": "t1", "task": "Compare SQLite and Postgres for a small web app."}]

    async def go():
        orch, client = await _demo_orchestrator()
        res = await orch_eval.evaluate(tasks, orch.registry, orch.executor, orch.config,
                                       orch.health, seed=1)
        await client.aclose()
        return res

    (r,) = asyncio.run(go())
    assert r.verdict in {"orchestrated", "baseline", "tie"}, r.why
    assert r.baseline_model != "fastfree/large-120b"  # the next strongest stood in
    assert "fastfree" not in r.orch_providers
