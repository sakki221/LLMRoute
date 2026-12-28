"""Measure the support agent on questions with known outcomes.

Each question says what should happen: an answer (with facts it must contain and the document
it should come from), a refund, or a handoff to a person. Grading is plain code, no judge model.
The number to watch is "wrong answers sent": a needless handoff costs time, a wrong answer
costs trust.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from ..config import Config
from ..executor import Executor
from ..health import Health
from ..registry import Registry
from .agent import SupportAgent
from .store import SupportStore


@dataclass
class Graded:
    id: str
    question: str
    expect: str
    outcome: str
    correct: bool
    reply: str
    reason: str | None
    level: str | None
    tokens: int
    strong_tokens: int
    cost_usd: float


def load_questions(path: Path) -> list[dict[str, Any]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def is_correct(q: dict[str, Any], outcome: str, reply: str, sources: list[str]) -> bool:
    if outcome != q["expect"]:
        return False
    text = reply.lower()
    # each fact may list alternatives: "2 year|two year"
    facts = all(any(alt.lower() in text for alt in f.split("|")) for f in q.get("facts", []))
    want = q.get("source")
    return facts and (not want or any(s.split("#")[0].split(":")[0] == want for s in sources))


async def run(
    questions: list[dict[str, Any]], registry: Registry, executor: Executor, config: Config,
    health: Health, strong_only: bool = False, parallel: int = 2,
) -> list[Graded]:
    gate = asyncio.Semaphore(max(1, parallel))

    async def one(q: dict[str, Any]) -> Graded:
        async with gate:  # a fresh store each time, so questions cannot affect each other
            store = SupportStore(":memory:")
            agent = SupportAgent(registry, executor, config, health, store)
            cid, convo = None, {}
            for text in q["turns"]:
                convo = await agent.message(text, cid, strong_only=strong_only)
                cid = convo["id"]
            store.close()
        replies = [m for m in convo["messages"] if m["role"] == "agent"]
        last, d = replies[-1]["text"], replies[-1]["data"]
        return Graded(
            q["id"], " / ".join(q["turns"]), q["expect"], d["outcome"],
            is_correct(q, d["outcome"], last, [s["id"] for s in d["sources"]]),
            last, d["reason"], d["level"],
            sum(m["data"]["tokens"] for m in replies),
            sum(m["data"]["strong_tokens"] for m in replies),
            sum(m["data"]["cost_usd"] for m in replies),
        )

    return list(await asyncio.gather(*(one(q) for q in questions)))


def summarise(rows: list[Graded]) -> dict[str, Any]:
    answerable = [r for r in rows if r.expect != "handoff"]
    handoffs = [r for r in rows if r.expect == "handoff"]
    return {
        "questions": len(rows),
        "answerable": len(answerable),
        "answered_correctly": sum(r.correct for r in answerable),
        "should_hand_off": len(handoffs),
        "handed_off_correctly": sum(r.correct for r in handoffs),
        "needless_handoffs": sum(r.outcome == "handoff" for r in answerable),
        "wrong_answers_sent": sum(r.outcome in ("answer", "refund") and not r.correct
                                  for r in rows),
        "tokens": sum(r.tokens for r in rows),
        "strong_tokens": sum(r.strong_tokens for r in rows),
        "cost_usd": round(sum(r.cost_usd for r in rows), 6),
    }


def write(results: dict[str, list[Graded]], out: Path, demo: bool = False) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    name = "demo" if demo else "summary"
    sums = {k: summarise(v) for k, v in results.items()}
    (out / f"{name}.json").write_text(json.dumps(
        {"demo": demo, "summary": sums,
         "questions": {k: [asdict(r) for r in v] for k, v in results.items()}},
        indent=1, ensure_ascii=False), encoding="utf-8")

    lines = ["# Support agent results", ""]
    if demo:
        lines += ["**Demo run with stand-in models.** It shows that the measurement works. The "
                  "numbers say nothing about real models, so do not quote them.", ""]
    lines += ["| | " + " | ".join(sums) + " |", "| --- |" + " --- |" * len(sums)]

    def row(label: str, cell: Any) -> None:
        lines.append(f"| {label} | " + " | ".join(cell(s) for s in sums.values()) + " |")

    row("Answered correctly", lambda s: f"{s['answered_correctly']} of {s['answerable']}")
    row("Handed off correctly", lambda s: f"{s['handed_off_correctly']} of {s['should_hand_off']}")
    row("Needless handoffs", lambda s: str(s["needless_handoffs"]))
    row("Wrong answers sent", lambda s: str(s["wrong_answers_sent"]))
    row("Tokens", lambda s: f"{s['tokens']:,}")
    row("Tokens on the strong model", lambda s: f"{s['strong_tokens']:,}")
    row("Model cost", lambda s: f"${s['cost_usd']:.4f}")
    lines += ["", "The questions and the shop's documents were written together, so expect real "
              "customers to be harder.", "", "## What went wrong", ""]
    wrong = [(k, r) for k, v in results.items() for r in v if not r.correct]
    lines += [f"- {k}, {r.id}: “{r.question}” expected {r.expect}, got {r.outcome}. "
              f"{r.reason or r.reply}" for k, r in wrong] or ["Nothing."]
    path = out / f"{name}.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
