"""Does splitting a task and routing the pieces beat sending it all to one strong model?

For each task in a small set we produce two answers:

  A. baseline:     the whole task sent to one strong model
  B. orchestrated: planner -> routed steps -> merger (llmroute.orchestrator)

A judge model then compares the two answers blind (their order is shuffled) against the
task's rubric, and we record quality, cost, time, and how much work stayed on local models.

Judging with an LLM is imperfect: judges can prefer longer answers or their own style. The
shuffle removes position bias; the rest is noted in the report. Use a judge that is not one
of the models being compared when you can.
"""

from __future__ import annotations

import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from ..config import Config
from ..executor import Executor
from ..health import Health
from ..models import Decision, ModelInfo
from ..orchestrator import Orchestrator, _cost, _usage
from ..registry import Registry

JUDGE_PROMPT = """You are a strict, fair judge. Compare two answers to the same task.
Judge only by the rubric and correctness, not by length or style.
Reply with JSON only: {"score_1": <1-10>, "score_2": <1-10>, "better": "1" | "2" | "tie",
"why": "<one sentence>"}"""


@dataclass
class TaskResult:
    id: str
    baseline_model: str
    baseline_score: float | None
    baseline_cost: float
    baseline_seconds: float
    baseline_hosted_calls: int
    orch_score: float | None
    orch_cost: float
    orch_seconds: float
    orch_hosted_calls: int
    orch_local_share: float | None
    orch_steps: int
    verdict: str  # "orchestrated" | "baseline" | "tie" | "error"
    why: str = ""
    orch_steps_seconds: float | None = None  # wall-clock of the steps, run in parallel
    orch_steps_one_by_one_seconds: float | None = None  # same steps, if run one at a time
    orch_providers: str = ""


def load_tasks(path: Path) -> list[dict[str, str]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _pick(registry: Registry, model_id: str | None) -> ModelInfo:
    if model_id:
        m = registry.get(model_id)
        if m is None:
            raise SystemExit(f"model {model_id!r} not found; see `llmroute models`")
        return m
    return max(registry.all(), key=lambda m: (m.capability, not m.local))


async def _single(
    executor: Executor, m: ModelInfo, messages: list[dict]
) -> tuple[str, float, float]:
    t = time.monotonic()
    r = await executor.run([m], {"messages": messages, "stream": False})
    text, tin, tout = _usage(r.body)
    return text, _cost(m, tin, tout), time.monotonic() - t


def _parse_judge(text: str) -> dict[str, Any]:
    start, end = text.find("{"), text.rfind("}")
    try:
        return json.loads(text[start : end + 1])
    except ValueError:
        return {}


async def evaluate(
    tasks: list[dict[str, str]],
    registry: Registry,
    executor: Executor,
    config: Config,
    health: Health,
    strong: str | None = None,
    judge: str | None = None,
    seed: int = 0,
) -> list[TaskResult]:
    rng = random.Random(seed)
    strong_m, judge_m = _pick(registry, strong), _pick(registry, judge or strong)
    orch = Orchestrator(registry, executor, config, health)
    out = []
    for t in tasks:
        try:
            base_text, base_cost, base_s = await _single(
                executor, strong_m, [{"role": "user", "content": t["task"]}]
            )
            run = await orch.run(t["task"])
            if run.status != "done":
                raise RuntimeError(run.error or "orchestration failed")
            parts = [run.planner, run.merger, *run.steps]
            hosted_calls = sum(1 for p in parts if p.model and not p.local)

            flip = rng.random() < 0.5  # blind: which answer is shown first is random
            first, second = (run.final, base_text) if flip else (base_text, run.final)
            verdict_text, _, _ = await _single(executor, judge_m, [
                {"role": "system", "content": JUDGE_PROMPT},
                {"role": "user", "content": f"Task: {t['task']}\nRubric: {t.get('rubric', '')}"
                                            f"\n\nAnswer 1:\n{first}\n\nAnswer 2:\n{second}"},
            ])
            v = _parse_judge(verdict_text)
            s1, s2 = v.get("score_1"), v.get("score_2")
            orch_score, base_score = (s1, s2) if flip else (s2, s1)
            better = str(v.get("better", "")).strip()
            if better == "tie":
                verdict = "tie"
            elif better in ("1", "2"):
                orch_won = (better == "1") == flip
                verdict = "orchestrated" if orch_won else "baseline"
            else:
                verdict = "error"
            out.append(TaskResult(
                id=t["id"], baseline_model=strong_m.id,
                baseline_score=base_score, baseline_cost=base_cost, baseline_seconds=base_s,
                baseline_hosted_calls=0 if strong_m.local else 1,
                orch_score=orch_score, orch_cost=run.total_cost(),
                orch_seconds=(run.finished or time.time()) - run.created,
                orch_hosted_calls=hosted_calls, orch_local_share=run.local_share(),
                orch_steps=len(run.steps), verdict=verdict, why=str(v.get("why", ""))[:300],
                orch_steps_seconds=run.steps_seconds,
                orch_steps_one_by_one_seconds=run.steps_one_by_one_seconds(),
                orch_providers=", ".join(run.providers()),
            ))
        except Exception as e:  # one bad task should not sink the whole evaluation
            out.append(TaskResult(
                id=t["id"], baseline_model=strong_m.id, baseline_score=None, baseline_cost=0,
                baseline_seconds=0, baseline_hosted_calls=0, orch_score=None, orch_cost=0,
                orch_seconds=0, orch_hosted_calls=0, orch_local_share=None, orch_steps=0,
                verdict="error", why=f"{type(e).__name__}: {e}"[:300],
            ))
    return out


def _delta(before: float | None, after: float | None) -> str:
    """'3.2 s faster' / '1.1 s slower' going from before to after."""
    if before is None or after is None:
        return "–"
    d = before - after
    return f"{abs(d):.1f} s {'faster' if d >= 0 else 'slower'}"


def summarize(results: list[TaskResult], demo: bool = False) -> str:
    ok = [r for r in results if r.verdict != "error"]

    def mean(xs: list[float]) -> float | None:
        xs = [x for x in xs if isinstance(x, int | float)]
        return sum(xs) / len(xs) if xs else None

    def f(x: float | None, fmt: str) -> str:
        return "–" if x is None else format(x, fmt)

    wins = sum(r.verdict == "orchestrated" for r in ok)
    ties = sum(r.verdict == "tie" for r in ok)
    losses = sum(r.verdict == "baseline" for r in ok)
    bq, oq = mean([r.baseline_score for r in ok]), mean([r.orch_score for r in ok])
    bc, oc = sum(r.baseline_cost for r in ok), sum(r.orch_cost for r in ok)
    bs, os_ = mean([r.baseline_seconds for r in ok]), mean([r.orch_seconds for r in ok])
    par = mean([r.orch_steps_seconds for r in ok])
    seq = mean([r.orch_steps_one_by_one_seconds for r in ok])
    providers = sorted({p for r in ok for p in r.orch_providers.split(", ") if p})
    lines = ["# Orchestration vs one strong model", ""]
    if demo:
        lines += ["> **Demo run with stand-in models.** These numbers only check that the "
                  "pipeline works; they say nothing about real quality.", ""]
    lines += [
        f"Tasks: {len(results)} ({len(results) - len(ok)} errors). "
        f"Baseline model: {results[0].baseline_model if results else '–'}.",
        "",
        "| | One strong model | Split + route |",
        "| --- | --- | --- |",
        f"| Mean judge score (1-10) | {f(bq, '.2f')} | {f(oq, '.2f')} |",
        f"| Total cost (USD, at configured prices) | {bc:.5f} | {oc:.5f} |",
        f"| Mean time per task (s) | {f(bs, '.1f')} | {f(os_, '.1f')} |",
        f"| Hosted model calls | {sum(r.baseline_hosted_calls for r in ok)} "
        f"| {sum(r.orch_hosted_calls for r in ok)} |",
        f"| Share of tokens on local models | 0% or 100% "
        f"| {f(mean([r.orch_local_share for r in ok]), '.0%')} |",
        "",
        f"Head to head (blind judge): split + route won {wins}, tied {ties}, lost {losses}.",
        "",
        "## Time",
        "",
        f"- Split + route vs one model: {_delta(bs, os_)} per task on average.",
        f"- Running the steps in parallel took {f(par, '.1f')} s per task; one after another "
        f"they would have taken about {f(seq, '.1f')} s ({_delta(seq, par)} by parallel steps).",
        f"- Providers used by split + route: {', '.join(providers) or '–'}.",
        "- Split + route also pays for a planner call and a merger call, which run before "
        "and after the steps and cannot overlap with them.",
        "",
        "| Task | Verdict | Score (one model / split) | Cost (one / split) | Steps "
        "| Judge's reason |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for r in results:
        lines.append(
            f"| {r.id} | {r.verdict} | {f(r.baseline_score, 'g')} / {f(r.orch_score, 'g')} "
            f"| {r.baseline_cost:.5f} / {r.orch_cost:.5f} | {r.orch_steps} | {r.why} |"
        )
    lines += ["", "Judging with an LLM is imperfect. Answer order is shuffled to remove "
              "position bias, but judges can still favour length or their own style."]
    return "\n".join(lines)


def write(results: list[TaskResult], out_dir: Path, demo: bool = False) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps([asdict(r) for r in results], indent=2))
    path = out_dir / "summary.md"
    path.write_text(summarize(results, demo=demo), encoding="utf-8")
    return path


__all__ = ["Decision", "evaluate", "load_tasks", "summarize", "write"]
