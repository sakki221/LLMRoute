"""Demo mode: stand-in models that answer instantly-ish, so everything runs without keys.

`llmroute demo` starts the router with two "local" models and three free "hosted" ones on
three different providers (like Groq, Gemini and OpenRouter in a real free setup), all
served in-process by the small fake below. Answers are canned text and clearly labelled as
demo output; the routing, the spreading across providers, the rate-limit handling and the
dashboard work for real. One stand-in provider sometimes answers "too many requests", the
way free tiers do, so you can see LLMRoute move the work elsewhere.
"""

from __future__ import annotations

import asyncio
import json
import random
import re
import time
from collections import deque
from typing import Any

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from .config import Config, DiscoveryCfg, HostedModelCfg, LogCfg, ProviderCfg
from .lab.orch_eval import JUDGE_PROMPT
from .orchestrator import MERGER_PROMPT, PLANNER_PROMPT
from .support.agent import SYSTEM_PROMPT as SUPPORT_PROMPT
from .support.knowledge import words

BASE = "http://demo.llmroute"

# model name -> seconds per answer (local models are slower, like a laptop GPU)
SPEED = {"qwen3:8b": 1.6, "gemma3:4b": 1.0, "large-120b": 1.2, "flash-lite": 1.4,
         "open-31b": 1.8}
# The "fastfree" stand-in allows this many requests per 10 seconds, then answers 429 Too
# Many Requests with a Retry-After, like a free tier's requests-per-minute limit. 0 = no limit.
RATE_LIMIT_PER_10S = 4

# stand-in providers that answer 503 Service Unavailable, to try outages (tests use this)
DOWN: set[str] = set()

FREE_PROVIDERS = {"fastfree": "large-120b", "flashfree": "flash-lite", "openfree": "open-31b"}


def demo_config() -> Config:
    return Config(
        prefer="local",
        providers=[ProviderCfg(name=p, base_url=f"{BASE}/{p}/v1", max_concurrent=2)
                   for p in FREE_PROVIDERS],
        models=[
            HostedModelCfg(id="fastfree/large-120b", capability=70, cost_in=0, cost_out=0,
                           context=131_072),
            HostedModelCfg(id="flashfree/flash-lite", capability=60, cost_in=0, cost_out=0,
                           context=1_000_000, vision=True),
            HostedModelCfg(id="openfree/open-31b", capability=50, cost_in=0, cost_out=0,
                           context=131_072),
        ],
        tiers={"complex": ["fastfree/large-120b", "flashfree/flash-lite"],
               "reasoning": ["fastfree/large-120b", "flashfree/flash-lite"]},
        fallback=["flashfree/flash-lite", "openfree/open-31b", "demo/qwen3:8b"],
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


def _support_reply(prompt: str, small: bool) -> dict[str, Any]:
    """A stand-in for a support model: simple word matching over the sources it was given.

    The small one makes something up when it is unsure, as small models do, so the demo shows
    the agent catching it. The strong one hands off instead.
    """
    head, _, question = prompt.partition("New message from the customer:\n")
    question = question.rpartition("\n\n")[0]  # without the format reminder
    sources = re.findall(r"^\[([^\]\n]+#[^\]\n]+|order:[^\]\n]*)\] (.*)\n(.*)$",
                         head.partition("Conversation so far:")[0], re.M)
    asked = set(words(question))
    order = re.search(r"\bTG-\d+\b", question, re.I)
    if order:
        oid = order.group(0).upper()
        if re.search(r"\brefund\b|money back", question, re.I):
            known = " ".join(text for sid, _title, text in sources if sid == f"order:{oid}")
            if "refunded" not in known and "No order" not in known:
                return {"action": "refund", "order_id": oid}
        for sid, _title, text in sources:
            if sid == f"order:{oid}":
                if "Ask for the email" in text:
                    return {"action": "ask", "question": "Which email address did you use for "
                                                         "the order?"}
                if "No order matches" in text:
                    return {"action": "ask", "question": "I couldn't match those details. Could "
                                                         "you check the order number and email?"}
                return {"action": "answer", "answer": text,
                        "quotes": [{"source": sid, "quote": text}]}
        return {"action": "lookup_order", "order_id": oid}

    best, share = None, 0.0
    for sid, title, text in sources:
        hit = len(asked & set(words(f"{title} {text}"))) / max(1, len(asked))
        if hit > share:
            best, share = (sid, text), hit
    if best and share >= 0.5:
        lines = re.split(r"(?<=[.])\s+(?=[A-Z])", best[1])
        top = max(lines, key=lambda s: len(asked & set(words(s))))
        return {"action": "answer", "answer": top, "quotes": [{"source": best[0], "quote": top}]}
    if small:
        return {"action": "answer", "answer": "Yes, we can do that for you within 14 days!",
                "quotes": [{"source": best[0] if best else "shop", "quote": "within 14 days"}]}
    return {"action": "handoff", "reason": "The documents do not cover this question."}


def make_demo_app() -> FastAPI:
    app = FastAPI()
    recent: deque[float] = deque()  # request times at the rate-limited stand-in

    @app.get("/{where}/v1/models")
    async def models(where: str) -> dict[str, Any]:
        names = ["qwen3:8b", "gemma3:4b"] if where == "local" else [FREE_PROVIDERS[where]]
        return {"data": [{"id": n} for n in names]}

    @app.post("/{where}/v1/chat/completions")
    async def chat(where: str, request: Request) -> Any:
        body = await request.json()
        model = body.get("model", "?")
        if where in DOWN:
            return JSONResponse({"error": {"message": "overloaded (demo)"}}, status_code=503)
        if where == "fastfree" and RATE_LIMIT_PER_10S:
            now = time.monotonic()
            while recent and now - recent[0] > 10:
                recent.popleft()
            if len(recent) >= RATE_LIMIT_PER_10S:
                wait = 10 - (now - recent[0]) + 0.2
                return JSONResponse({"error": {"message": "Rate limit reached (demo)"}},
                                    status_code=429, headers={"retry-after": f"{wait:.1f}"})
            recent.append(now)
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
        elif system.startswith(SUPPORT_PROMPT.split("{shop}")[0]):
            text = json.dumps(_support_reply(user, small=where == "local"))
        else:
            step = re.search(r"Your step: (.*)", user)
            what = (step.group(1) if step else user)[:90]
            text = f"[Demo output from {model}] Result for: {what}…"
        tin = max(1, len(json.dumps(msgs)) // 4)
        tout = max(1, len(text) // 4) * (4 if where == "local" else 6)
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
