"""Demo mode: stand-in models that answer instantly-ish, so everything runs without keys.

`llmroute demo` starts the router with two "local" models and two "hosted" ones, all served
in-process by the small fake below. Answers are canned text and clearly labelled as demo
output; the routing, the orchestration, the dashboard and the costs work for real. Hosted
demo models carry example prices so the cost numbers have something to show.
"""

from __future__ import annotations

import asyncio
import json
import random
import re
from typing import Any

import httpx
from fastapi import FastAPI, Request

from .config import Config, DiscoveryCfg, HostedModelCfg, LogCfg, ProviderCfg
from .lab.orch_eval import JUDGE_PROMPT
from .orchestrator import MERGER_PROMPT, PLANNER_PROMPT

BASE = "http://demo.llmroute"

# name -> (seconds per answer, local?)
SPEED = {"qwen3:8b": 1.4, "gemma3:4b": 0.9, "flash-mini": 1.1, "frontier-xl": 2.6}


def demo_config() -> Config:
    return Config(
        prefer="local",
        providers=[ProviderCfg(name="cloud", base_url=f"{BASE}/cloud/v1")],
        models=[
            HostedModelCfg(id="cloud/flash-mini", capability=60, cost_in=0.15, cost_out=0.6,
                           context=1_000_000, vision=True),
            HostedModelCfg(id="cloud/frontier-xl", capability=100, cost_in=3.0, cost_out=15.0,
                           context=200_000, vision=True),
        ],
        tiers={"complex": ["cloud/flash-mini", "cloud/frontier-xl"],
               "reasoning": ["cloud/frontier-xl"]},
        fallback=["demo/qwen3:8b"],
        discovery=DiscoveryCfg(ollama=[], openai_compat={"demo": f"{BASE}/local/v1"}),
        log=LogCfg(path=":memory:"),
    )


def _plan_for(task: str) -> dict[str, Any]:
    """A believable plan: a few independent easy steps, one hard one, then a write-up."""
    topic = re.sub(r"\s+", " ", task).strip().rstrip(".?!")[:120]
    return {
        "steps": [
            {"id": "s1", "title": "Pin down the goal",
             "prompt": f"In three short bullet points, say what a good answer to this needs: "
                       f"{topic}", "depends_on": []},
            {"id": "s2", "title": "Gather key facts",
             "prompt": f"First list the key facts someone needs for: {topic}. Then add a "
                       "short definition for each, and finally one example.",
             "depends_on": []},
            {"id": "s3", "title": "Weigh trade-offs",
             "prompt": f"Analyze the trade-offs and edge cases step by step, and reason about "
                       f"which option is best and why, for: {topic}", "depends_on": []},
            {"id": "s4", "title": "Draft the answer",
             "prompt": f"Write a clear first draft that answers: {topic}. First give the "
                       "recommendation, then the reasons, and finally the main caveat.",
             "depends_on": ["s1", "s2", "s3"]},
            {"id": "s5", "title": "Check the draft",
             "prompt": "Proofread the draft. List any mistakes, gaps or unclear sentences.",
             "depends_on": ["s4"]},
        ]
    }


def make_demo_app() -> FastAPI:
    app = FastAPI()

    @app.get("/{where}/v1/models")
    async def models(where: str) -> dict[str, Any]:
        names = ["qwen3:8b", "gemma3:4b"] if where == "local" else ["flash-mini", "frontier-xl"]
        return {"data": [{"id": n} for n in names]}

    @app.post("/{where}/v1/chat/completions")
    async def chat(where: str, request: Request) -> dict[str, Any]:
        body = await request.json()
        model = body.get("model", "?")
        msgs = body.get("messages") or []
        system = next((m["content"] for m in msgs if m.get("role") == "system"), "")
        user = next((m["content"] for m in reversed(msgs) if m.get("role") == "user"), "")
        await asyncio.sleep(SPEED.get(model, 1.0) * random.uniform(0.7, 1.3))
        if system == PLANNER_PROMPT:
            text = json.dumps(_plan_for(user))
        elif system == JUDGE_PROMPT:
            a, b = random.randint(5, 9), random.randint(5, 9)
            better = "tie" if a == b else ("1" if a > b else "2")
            text = json.dumps({"score_1": a, "score_2": b, "better": better,
                               "why": "Demo judge: random scores."})
        elif system == MERGER_PROMPT:
            task = user.split("\n", 1)[0].removeprefix("Task: ")
            text = (f"[Demo answer from {model}] Here is a combined answer to “{task}”. "
                    "In a real run this is written by the merging model from every step's "
                    "result, with mistakes between steps fixed.")
        else:
            step = re.search(r"Your step: (.*)", user)
            what = (step.group(1) if step else user)[:90]
            text = f"[Demo output from {model}] Result for: {what}…"
        tin = max(1, len(json.dumps(msgs)) // 4)
        tout = max(1, len(text) // 4) * (6 if where == "cloud" else 4)
        return {
            "id": "demo", "object": "chat.completion", "model": model,
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": text}}],
            "usage": {"prompt_tokens": tin, "completion_tokens": tout,
                      "total_tokens": tin + tout},
        }

    return app


def demo_client(timeout: float = 120.0) -> httpx.AsyncClient:
    """An HTTP client that sends demo hosts to the in-process fake and everything else out."""
    return httpx.AsyncClient(
        timeout=timeout,
        mounts={BASE: httpx.ASGITransport(app=make_demo_app())},
    )
