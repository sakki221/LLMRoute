"""Task orchestration: split a task into steps, route each step, run them, merge the results.

    task --> planner model --> steps (a small dependency graph)
                                 |  each step is routed on its own, so easy steps can go to a
                                 |  free local model and hard ones to a stronger model
                                 v
                    steps run in parallel where their dependencies allow
                                 v
                    merger model --> one final answer

Every change is published as an event, so the dashboard can draw the work as it happens.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any

from .config import Config
from .executor import AllFailedError, Executor, UpstreamError
from .features import inspect_request, private_matches
from .health import Health
from .models import Decision, ModelInfo, NoRouteError, Prefs
from .registry import Registry
from .router import route

log = logging.getLogger("llmroute.orchestrator")

MAX_STEPS = 6

PLANNER_PROMPT = """You are the planner in a team of AI models of different sizes.
Split the user's task into 2 to 5 steps that separate models can do on their own.
Rules:
- Each step needs a short title and a complete instruction ("prompt") that makes sense
  without seeing the other steps.
- Use "depends_on" only when a step truly needs another step's result. Steps without
  dependencies run at the same time.
- Keep easy steps small and plain, so a small model can do them. Put careful reasoning only
  where it is needed.
- If the task is tiny, return a single step.
Reply with JSON only, no prose, in exactly this shape:
{"steps": [{"id": "s1", "title": "...", "prompt": "...", "depends_on": []}]}"""

STEP_PROMPT = """You are doing one step of a larger task. Do only this step, well and concisely.

Overall task: {task}

Your step: {prompt}"""

MERGER_PROMPT = """You are combining the work of several AI models into one final answer.
Write the best complete answer to the user's task, using the step results below. Fix any
mistakes or contradictions between them. Do not mention the steps or the models."""


@dataclass
class Step:
    id: str
    title: str
    prompt: str
    depends_on: list[str] = field(default_factory=list)
    status: str = "pending"  # pending | running | done | failed
    private: bool = False  # this step, or a result it uses, must stay on this computer
    model: str | None = None
    local: bool | None = None
    tier: str | None = None
    summary: str = ""
    output: str = ""
    error: str | None = None
    fallbacks: int = 0
    latency_ms: int | None = None
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0


@dataclass
class Stage:
    """The planner or the merger: a single model call around the steps."""

    status: str = "pending"
    model: str | None = None
    local: bool | None = None
    summary: str = ""
    latency_ms: int | None = None
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0


@dataclass
class TaskRun:
    id: str
    task: str
    created: float
    status: str = "planning"  # planning | running | merging | done | failed
    private: bool = False
    planner: Stage = field(default_factory=Stage)
    merger: Stage = field(default_factory=Stage)
    steps: list[Step] = field(default_factory=list)
    final: str = ""
    error: str | None = None
    finished: float | None = None
    steps_seconds: float | None = None  # wall-clock time of the steps phase
    events: list[dict[str, Any]] = field(default_factory=list)
    listeners: list[asyncio.Queue] = field(default_factory=list, repr=False)

    def snapshot(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("events")
        d.pop("listeners")
        d["cost_usd"] = round(self.total_cost(), 6)
        d["tokens"] = self.total_tokens()
        d["local_share"] = self.local_share()
        d["steps_one_by_one_seconds"] = self.steps_one_by_one_seconds()
        d["providers"] = self.providers()
        return d

    def steps_one_by_one_seconds(self) -> float | None:
        """How long the steps would have taken run one after another (sum of their times)."""
        done = [s.latency_ms for s in self.steps if s.latency_ms is not None]
        return round(sum(done) / 1000, 3) if done else None

    def providers(self) -> list[str]:
        parts = (self.planner, *self.steps, self.merger)
        return sorted({p.model.split("/", 1)[0] for p in parts if p.model})

    def total_cost(self) -> float:
        return self.planner.cost_usd + self.merger.cost_usd + sum(s.cost_usd for s in self.steps)

    def total_tokens(self) -> int:
        parts = [self.planner, self.merger, *self.steps]
        return sum(p.tokens_in + p.tokens_out for p in parts)

    def local_share(self) -> float | None:
        """Share of all tokens that were handled by local models."""
        parts = [p for p in (self.planner, self.merger, *self.steps) if p.model]
        total = sum(p.tokens_in + p.tokens_out for p in parts)
        if not total:
            return None
        return round(sum(p.tokens_in + p.tokens_out for p in parts if p.local) / total, 3)


def parse_plan(text: str, task: str) -> list[Step]:
    """Read the planner's JSON. Falls back to one step (the whole task) if it is unusable."""
    steps: list[Step] = []
    blob = text
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fence:
        blob = fence.group(1)
    start, end = blob.find("{"), blob.rfind("}")
    try:
        data = json.loads(blob[start : end + 1]) if start >= 0 else {}
        raw = data.get("steps") if isinstance(data, dict) else None
    except ValueError:
        raw = None
    if not isinstance(raw, list):
        raw = []
    seen: set[str] = set()
    for i, item in enumerate(raw):
        if not isinstance(item, dict) or not str(item.get("prompt", "")).strip():
            continue
        sid = str(item.get("id") or f"s{i + 1}")
        n = i + 1
        while sid in seen:
            sid, n = f"s{n}", n + 1
        wanted = item.get("depends_on")
        wanted = wanted if isinstance(wanted, list) else [wanted]
        deps = [str(d) for d in wanted if str(d) in seen]  # earlier steps only: no cycles
        steps.append(
            Step(
                id=sid,
                title=str(item.get("title") or f"Step {i + 1}")[:80],
                prompt=str(item["prompt"]).strip(),
                depends_on=deps,
            )
        )
        seen.add(sid)
        if len(steps) >= MAX_STEPS:
            break
    return steps or [Step(id="s1", title="Do the task", prompt=task)]


def _usage(body: dict[str, Any] | None) -> tuple[str, int, int]:
    body = body or {}
    try:
        text = body["choices"][0]["message"]["content"] or ""
    except (KeyError, IndexError, TypeError):
        text = ""
    usage = body.get("usage") or {}
    return text, int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0)


def _cost(m: ModelInfo, tin: int, tout: int) -> float:
    return (tin * m.cost_in + tout * m.cost_out) / 1_000_000


class ProviderPool:
    """Shares out request slots per provider, so parallel steps spread across providers.

    Free tiers limit requests and tokens per minute for each provider, and a laptop GPU can
    only run one local model at a time. So when several steps are ready at once, each goes
    to the acceptable model whose provider has the most room, instead of all queueing on
    the first choice. "Acceptable" keeps quality and privacy: a model only stands in if it
    is local or free, and at least about as strong as the first choice.
    """

    SPREAD_WITHIN = 5  # look this far down the candidate list
    MIN_STRENGTH = 0.75  # a stand-in must be at least this strong relative to first choice

    def __init__(self, config: Config, health: Health) -> None:
        self.config = config
        self.health = health
        self.busy: dict[str, int] = {}
        self._cond = asyncio.Condition()

    def _free(self, m: ModelInfo) -> bool:
        return self.busy.get(m.provider, 0) < self.config.max_concurrent(m.provider, m.local)

    def options(self, candidates: list[ModelInfo]) -> list[ModelInfo]:
        first = candidates[0]
        out = [first]
        for m in candidates[1 : self.SPREAD_WITHIN]:
            no_cost = m.local or (m.cost_known and m.cost_in == 0 and m.cost_out == 0)
            if no_cost and m.capability >= self.MIN_STRENGTH * first.capability:
                out.append(m)
        return out

    def pick(self, candidates: list[ModelInfo]) -> ModelInfo | None:
        opts = [m for m in self.options(candidates) if self.health.is_available(m.id)]
        if not opts:  # everything acceptable is resting: take any model that can go now
            opts = [m for m in candidates if self.health.is_available(m.id)] or candidates[:1]
        ready = [m for m in opts if self._free(m)]
        if not ready:
            return None
        # least busy provider first; ties keep the router's order
        return min(ready, key=lambda m: (self.busy.get(m.provider, 0), opts.index(m)))

    async def acquire(self, candidates: list[ModelInfo]) -> ModelInfo:
        async with self._cond:
            while True:
                m = self.pick(candidates)
                if m is not None:
                    self.busy[m.provider] = self.busy.get(m.provider, 0) + 1
                    return m
                try:  # wake on a release, or re-check soon in case a rest period ended
                    await asyncio.wait_for(self._cond.wait(), timeout=1.0)
                except asyncio.TimeoutError:
                    pass

    async def release(self, m: ModelInfo) -> None:
        async with self._cond:
            self.busy[m.provider] = max(0, self.busy.get(m.provider, 0) - 1)
            self._cond.notify_all()


def _short(model_id: str) -> str:
    return model_id.split("/", 1)[-1]


def spread_note(first: ModelInfo, chosen: ModelInfo, health: Health) -> str:
    if chosen.id == first.id:
        return ""
    if not health.is_available(first.id):
        return (f" {_short(first.id)} hit its rate limit, so this went to {_short(chosen.id)}"
                " instead.")
    return f" To run at the same time as other steps, this went to {_short(chosen.id)}."


class Orchestrator:
    def __init__(
        self, registry: Registry, executor: Executor, config: Config, health: Health
    ) -> None:
        self.registry = registry
        self.executor = executor
        self.config = config
        self.health = health
        self.runs: dict[str, TaskRun] = {}
        self._tasks: set[asyncio.Task] = set()
        self.pool = ProviderPool(config, health)

    # ----- public API -----
    def start(self, task: str, prefs: Prefs | None = None) -> TaskRun:
        """Create a run and start it in the background. Returns at once."""
        run = TaskRun(id=uuid.uuid4().hex[:10], task=task, created=time.time())
        self.runs[run.id] = run
        while len(self.runs) > 50:  # keep memory bounded
            self.runs.pop(next(iter(self.runs)))
        t = asyncio.create_task(self._execute(run, prefs or self._default_prefs()))
        self._tasks.add(t)
        t.add_done_callback(self._tasks.discard)
        return run

    async def run(self, task: str, prefs: Prefs | None = None) -> TaskRun:
        """Run a task to the end and return it (for the CLI and the evaluation)."""
        run = TaskRun(id=uuid.uuid4().hex[:10], task=task, created=time.time())
        self.runs[run.id] = run
        await self._execute(run, prefs or self._default_prefs())
        return run

    def subscribe(self, run: TaskRun) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue()
        for e in run.events:
            q.put_nowait(e)
        run.listeners.append(q)
        return q

    # ----- internals -----
    def _default_prefs(self) -> Prefs:
        return Prefs(
            prefer=self.config.prefer,
            local_only=self.config.privacy.default == "local-only",
            max_cost_usd=self.config.budget.max_cost_per_request_usd,
        )

    def _emit(self, run: TaskRun, kind: str, **data: Any) -> None:
        event = {"type": kind, "ts": time.time(), "run": run.id, **data}
        run.events.append(event)
        for q in run.listeners:
            q.put_nowait(event)

    def _holds_private(self, text: str) -> bool:
        return bool(private_matches(text, set(self.config.privacy.local_only_if)))

    def _route(
        self, text: str, prefs: Prefs, run: TaskRun, tier: str | None = None,
        private: bool = False,
    ) -> Decision:
        f = inspect_request(
            {"messages": [{"role": "user", "content": text}]},
            self.config.privacy.local_only_if,
        )
        if run.private or private:
            f.private = True
            f.private_reasons = f.private_reasons or [
                "the task is private" if run.private else "it uses a private result"
            ]
        if tier:  # planner and merger need a capable model whatever the text looks like
            f.tier = tier
        return route(f, prefs, self.registry, self.config, self.health)

    async def _call(
        self, decision: Decision, chosen: ModelInfo, messages: list[dict[str, str]]
    ) -> tuple[ModelInfo, int, str, int, int, int]:
        """Call the chosen model; on failure the router's other candidates are tried."""
        body = {"messages": messages, "stream": False}
        order = [chosen] + [m for m in decision.candidates if m.id != chosen.id]
        t = time.monotonic()
        try:
            result = await self.executor.run(order, body)
        finally:
            await self.pool.release(chosen)
        text, tin, tout = _usage(result.body)
        return result.model, result.fallbacks, text, tin, tout, int((time.monotonic() - t) * 1000)

    async def _stage(
        self, run: TaskRun, stage: Stage, name: str, decision: Decision, messages: list
    ) -> str:
        chosen = await self.pool.acquire(decision.candidates)
        stage.status = "running"
        stage.model, stage.local = chosen.id, chosen.local
        stage.summary = decision.summary + spread_note(decision.candidates[0], chosen, self.health)
        self._emit(run, f"{name}_started", model=stage.model, local=stage.local,
                   summary=stage.summary)
        m, _fb, text, tin, tout, ms = await self._call(decision, chosen, messages)
        stage.model, stage.local = m.id, m.local
        stage.tokens_in, stage.tokens_out, stage.latency_ms = tin, tout, ms
        stage.cost_usd = _cost(m, tin, tout)
        stage.status = "done"
        self._emit(run, f"{name}_done", model=m.id, local=m.local, latency_ms=ms,
                   tokens=tin + tout, cost_usd=stage.cost_usd)
        return text

    async def _execute(self, run: TaskRun, prefs: Prefs) -> None:
        try:
            task_f = inspect_request(
                {"messages": [{"role": "user", "content": run.task}]},
                self.config.privacy.local_only_if,
            )
            run.private = task_f.private or prefs.local_only
            self._emit(run, "created", task=run.task, private=run.private)

            # 1) plan
            planner = self._route(run.task, prefs, run, tier="complex")
            plan_text = await self._stage(
                run, run.planner, "planner", planner,
                [{"role": "system", "content": PLANNER_PROMPT},
                 {"role": "user", "content": run.task}],
            )
            run.steps = parse_plan(plan_text, run.task)

            # 2) assign every step with the router
            decisions: dict[str, Decision] = {}
            for s in run.steps:
                d = self._route(s.prompt, prefs, run)
                decisions[s.id] = d
                s.private = d.private
                s.model, s.local = d.candidates[0].id, d.candidates[0].local
                s.tier, s.summary = d.tier, d.summary
            run.status = "running"
            self._emit(run, "plan", steps=[asdict(s) for s in run.steps])

            # 3) run steps, each as soon as its dependencies are done
            done: dict[str, asyncio.Event] = {s.id: asyncio.Event() for s in run.steps}
            by_id = {s.id: s for s in run.steps}

            async def work(s: Step) -> None:
                for dep in s.depends_on:
                    await done[dep].wait()
                context = "\n\n".join(
                    f"Result of '{by_id[d].title}':\n{by_id[d].output or '(no result)'}"
                    for d in s.depends_on
                )
                content = STEP_PROMPT.format(task=run.task, prompt=s.prompt)
                if context:
                    content += f"\n\nResults from earlier steps:\n{context}"
                d = decisions[s.id]
                if not s.private and any(by_id[x].private for x in s.depends_on):
                    s.private = True  # privacy follows the result into every later step
                    try:
                        d = self._route(s.prompt, prefs, run, private=True)
                    except NoRouteError as e:
                        s.status, s.error = "failed", str(e)
                        self._emit(run, "step_failed", step=s.id, error=str(e))
                        done[s.id].set()
                        return
                    s.tier = d.tier
                chosen = await self.pool.acquire(d.candidates)
                s.model, s.local = chosen.id, chosen.local
                s.summary = d.summary + spread_note(d.candidates[0], chosen, self.health)
                s.status = "running"
                self._emit(run, "step_started", step=s.id, model=s.model, local=s.local,
                           summary=s.summary)
                try:
                    m, fb, text, tin, tout, ms = await self._call(
                        d, chosen, [{"role": "user", "content": content}]
                    )
                    s.model, s.local, s.fallbacks = m.id, m.local, fb
                    s.output, s.tokens_in, s.tokens_out, s.latency_ms = text, tin, tout, ms
                    s.cost_usd = _cost(m, tin, tout)
                    # A local model's result may hold private details its instructions did
                    # not. (A hosted model's result has already been off this computer.)
                    s.private = s.private or (m.local and self._holds_private(text))
                    s.status = "done"
                    self._emit(run, "step_done", step=s.id, model=m.id, local=m.local,
                               latency_ms=ms, tokens=tin + tout, cost_usd=s.cost_usd,
                               fallbacks=fb, preview=text[:280])
                except (AllFailedError, UpstreamError, NoRouteError) as e:
                    s.status, s.error = "failed", str(e)
                    self._emit(run, "step_failed", step=s.id, error=str(e))
                finally:
                    done[s.id].set()

            t0 = time.monotonic()
            await asyncio.gather(*(work(s) for s in run.steps))
            run.steps_seconds = round(time.monotonic() - t0, 3)

            # 4) merge (one step needs no merge)
            ok = [s for s in run.steps if s.status == "done"]
            if not ok:
                raise RuntimeError("every step failed")
            if len(run.steps) == 1:
                run.final = ok[0].output
            else:
                run.status = "merging"
                results = "\n\n".join(f"## {s.title}\n{s.output}" for s in ok)
                failed = [s.title for s in run.steps if s.status == "failed"]
                if failed:
                    results += f"\n\n(These steps failed and have no result: {', '.join(failed)})"
                merger = self._route(run.task, prefs, run, tier="complex",
                                     private=any(s.private for s in ok))
                run.final = await self._stage(
                    run, run.merger, "merger", merger,
                    [{"role": "system", "content": MERGER_PROMPT},
                     {"role": "user", "content": f"Task: {run.task}\n\nStep results:\n{results}"}],
                )
            run.status = "done"
        except (AllFailedError, UpstreamError, NoRouteError, RuntimeError) as e:
            run.status, run.error = "failed", str(e)
        except Exception as e:  # a bug must show up as a failed task, never as a stuck one
            log.exception("Task %s failed unexpectedly", run.id)
            run.status, run.error = "failed", f"Unexpected error ({type(e).__name__}): {e}"
        finally:
            for stage in (run.planner, run.merger):
                if stage.status == "running":
                    stage.status = "failed"
            run.finished = time.time()
            self._emit(run, "finished", status=run.status, error=run.error, final=run.final,
                       cost_usd=round(run.total_cost(), 6), tokens=run.total_tokens(),
                       local_share=run.local_share(),
                       seconds=round(run.finished - run.created, 2),
                       steps_seconds=run.steps_seconds,
                       steps_one_by_one_seconds=run.steps_one_by_one_seconds(),
                       providers=run.providers())
