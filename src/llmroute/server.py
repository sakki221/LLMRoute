"""OpenAI-compatible HTTP API."""

from __future__ import annotations

import asyncio
import contextlib
import ipaddress
import os
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from . import __version__
from .config import Config
from .executor import AllFailedError, Executor, UpstreamError
from .features import inspect_request
from .health import Health
from .models import Decision, NoRouteError, Prefs
from .orchestrator import Orchestrator
from .registry import Registry
from .router import VIRTUAL_MODELS, budget_problem, route
from .storage import DecisionLog
from .support.agent import SupportAgent
from .support.api import support_router
from .support.store import SupportStore


def _error(status: int, message: str, code: str = "router_error") -> JSONResponse:
    return JSONResponse(
        {"error": {"message": message, "type": code, "code": code}}, status_code=status
    )


def trusted_host(host: str, allowed: list[str]) -> bool:
    """Accept IP addresses, one-word names (localhost, a container) and configured names.

    Any other name could be a website that points its own domain at 127.0.0.1.
    """
    name = host if host.startswith("[") else host.rsplit(":", 1)[0]
    name = name.split("]")[0].lstrip("[").lower()
    if name in {a.lower() for a in allowed} or (name and "." not in name and ":" not in name):
        return True
    try:
        ipaddress.ip_address(name)
    except ValueError:
        return False
    return True


def create_app(
    config: Config | None = None,
    client: httpx.AsyncClient | None = None,
    config_path: str | None = None,
) -> FastAPI:
    config = config or Config()
    state: dict[str, Any] = {}

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        http = client or httpx.AsyncClient(timeout=config.request_timeout_seconds)
        health = Health()
        registry = Registry(config, http)
        await registry.refresh()
        executor = Executor(
            http,
            health,
            config.request_timeout_seconds,
            config.first_token_timeout_seconds,
            config.rate_limit_max_wait_seconds,
        )
        state.update(
            http=http,
            health=health,
            registry=registry,
            executor=executor,
            log=DecisionLog(config.log.path),
            orchestrator=Orchestrator(registry, executor, config, health),
        )
        state["support"] = SupportAgent(
            registry, executor, config, health, SupportStore(config.support_path()), state["log"]
        )

        async def refresher() -> None:
            while True:
                await asyncio.sleep(max(5, config.discovery.refresh_seconds))
                await registry.refresh()

        task = asyncio.create_task(refresher())
        try:
            yield
        finally:
            task.cancel()
            state["log"].close()
            state["support"].store.close()
            if client is None:
                await http.aclose()

    app = FastAPI(title="llmroute", version=__version__, lifespan=lifespan)

    def authorized(request: Request) -> bool:
        env = config.server.api_key_env
        if not env:
            return True
        want = os.environ.get(env)
        got = request.headers.get("authorization", "").removeprefix("Bearer ").strip()
        return bool(want) and got == want

    @app.middleware("http")
    async def same_site_only(request: Request, call_next: Any) -> Any:
        """Without an API key, only this computer's own pages and programs may call us.

        Browsers let any website send requests to localhost, so a page you happen to visit
        could otherwise spend your credits. Programs such as curl send no Origin header.
        """
        if not config.server.api_key_env:
            host = request.headers.get("host", "")
            if not trusted_host(host, config.server.allowed_hosts):
                return _error(403, f"Host '{host}' is not allowed. Add it to "
                                   "server.allowed_hosts in router.yaml.", "forbidden_host")
            origin = request.headers.get("origin")
            own = f"{request.url.scheme}://{host}"
            if origin and origin != own and origin not in config.server.allowed_origins:
                return _error(403, f"Requests from '{origin}' are not allowed. Add it to "
                                   "server.allowed_origins in router.yaml.", "forbidden_origin")
        return await call_next(request)

    @app.get("/health")
    async def health() -> dict[str, Any]:
        reg: Registry = state["registry"]
        return {
            "status": "ok",
            "version": __version__,
            "models": len(reg.models),
            "local_models": sum(m.local for m in reg.models.values()),
        }

    @app.get("/v1/models")
    async def list_models(request: Request) -> Any:
        if not authorized(request):
            return _error(401, "Invalid API key.", "unauthorized")
        reg: Registry = state["registry"]
        now = int(time.time())
        data = [
            {"id": v, "object": "model", "created": now, "owned_by": "llmroute"}
            for v in VIRTUAL_MODELS
        ] + [
            {"id": m.id, "object": "model", "created": now, "owned_by": m.provider}
            for m in reg.all()
        ]
        return {"object": "list", "data": data}

    @app.get("/router/models")
    async def router_models(request: Request) -> Any:
        if not authorized(request):
            return _error(401, "Invalid API key.", "unauthorized")
        reg: Registry = state["registry"]
        health_: Health = state["health"]
        snap = health_.snapshot()
        return [
            {
                "id": m.id,
                "provider": m.provider,
                "local": m.local,
                "context": m.context,
                "vision": m.vision,
                "tools": m.tools,
                "capability": m.capability,
                "cost_in": m.cost_in,
                "cost_out": m.cost_out,
                "cost_known": m.local or m.cost_known,
                "health": snap.get(m.id),
            }
            for m in reg.all()
        ]

    @app.get("/router/decisions")
    async def decisions(request: Request, limit: int = 50) -> Any:
        if not authorized(request):
            return _error(401, "Invalid API key.", "unauthorized")
        return state["log"].recent(min(max(limit, 1), 500))

    @app.get("/router/stats")
    async def stats(request: Request) -> Any:
        if not authorized(request):
            return _error(401, "Invalid API key.", "unauthorized")
        reg: Registry = state["registry"]
        st = state["log"].stats()
        local_answered = sum(
            n for mid, n in st["by_model"].items() if mid in reg.models and reg.models[mid].local
        )
        st["by_model"] = dict(list(st["by_model"].items())[:8])
        return {
            **st,
            "local_answered": local_answered,
            "models": len(reg.models),
            "local_models": sum(m.local for m in reg.models.values()),
            "hosted_models": sum(not m.local for m in reg.models.values()),
        }

    @app.get("/router/config")
    async def show_config(request: Request) -> Any:
        """Settings the dashboard displays. Never includes key values."""
        if not authorized(request):
            return _error(401, "Invalid API key.", "unauthorized")
        keys = sorted(
            {m.api_key_env for m in state["registry"].models.values() if m.api_key_env}
        )
        return {
            "version": __version__,
            "config_file": config_path,
            "prefer": config.prefer,
            "privacy": config.privacy.model_dump(),
            "budget": config.budget.model_dump(),
            "tiers": config.tiers,
            "fallback": config.fallback,
            "rules": [r.model_dump() for r in config.rules],
            "discovery": config.discovery.model_dump(),
            "server": {"host": config.server.host, "port": config.server.port},
            "keys": [{"env": k, "set": bool(os.environ.get(k))} for k in keys],
        }

    @app.post("/router/explain")
    async def explain(request: Request) -> Any:
        """Dry run: show where a prompt would go, without calling any model."""
        if not authorized(request):
            return _error(401, "Invalid API key.", "unauthorized")
        try:
            data = await request.json()
            prompt = str(data["prompt"])
        except (ValueError, KeyError, TypeError):
            return _error(400, "Send JSON like {\"prompt\": \"...\"}.", "invalid_request")
        prefs = Prefs(
            prefer=data.get("prefer") or config.prefer,
            local_only=bool(data.get("local_only")) or config.privacy.default == "local-only",
            max_cost_usd=config.budget.max_cost_per_request_usd,
        )
        f = inspect_request(
            {"messages": [{"role": "user", "content": prompt}]}, config.privacy.local_only_if
        )
        out: dict[str, Any] = {
            "tier": f.tier,
            "score": round(f.score, 2),
            "tokens": f.tokens,
            "private": f.private,
            "private_reasons": sorted(set(f.private_reasons)),
        }
        try:
            d = route(f, prefs, state["registry"], config, state["health"])
        except NoRouteError as e:
            return {**out, "error": str(e), "candidates": []}
        return {
            **out,
            "reason": d.reason,
            "summary": d.summary,
            "candidates": [m.id for m in d.candidates[:5]],
        }

    @app.post("/v1/chat/completions")
    async def chat(request: Request) -> Any:
        if not authorized(request):
            return _error(401, "Invalid API key.", "unauthorized")
        try:
            body = await request.json()
            if not isinstance(body, dict) or not isinstance(body.get("messages"), list):
                raise ValueError
        except ValueError:
            return _error(400, "Body must be JSON with a 'messages' list.", "invalid_request")

        reg: Registry = state["registry"]
        executor: Executor = state["executor"]
        log: DecisionLog = state["log"]

        prefs = Prefs(
            prefer=config.prefer,
            local_only=config.privacy.default == "local-only",
            max_cost_usd=config.budget.max_cost_per_request_usd,
        )
        requested = str(body.get("model") or "auto")
        prefs_override = VIRTUAL_MODELS.get(requested, {})
        for k, v in prefs_override.items():
            setattr(prefs, k, v)
        # per-request controls: headers, then the optional body field "route"
        hdr = request.headers
        extra = body.get("route") if isinstance(body.get("route"), dict) else {}
        if (hdr.get("x-route-privacy") or extra.get("privacy")) == "local-only":
            prefs.local_only = True
        pref = hdr.get("x-route-prefer") or extra.get("prefer")
        if pref in {"local", "cheapest", "fastest", "best"}:
            prefs.prefer = pref
        cost = hdr.get("x-route-max-cost") or extra.get("max_cost")
        if cost is not None:
            try:
                prefs.max_cost_usd = float(cost)
            except ValueError:
                return _error(400, "X-Route-Max-Cost must be a number.", "invalid_request")

        f = inspect_request(body, config.privacy.local_only_if)
        max_tokens = body.get("max_tokens") or body.get("max_completion_tokens")

        try:
            if requested in VIRTUAL_MODELS:
                decision = route(f, prefs, reg, config, state["health"], max_tokens)
            else:
                m = reg.get(requested)
                if m is None:
                    msg = f"Model '{requested}' not found. See GET /v1/models."
                    return _error(404, msg, "model_not_found")
                if (f.private or prefs.local_only) and not m.local:
                    raise NoRouteError(
                        f"'{requested}' is hosted, but this request must stay on your machine."
                    )
                if why := budget_problem(m, f, prefs, max_tokens):
                    raise NoRouteError(f"'{requested}' was not used: {why}.")
                decision = Decision(
                    [m], f.tier, f"explicit model {m.id}", f.private,
                    summary=f"You asked for {m.name} directly.",
                )
        except NoRouteError as e:
            log.add(requested=requested, chosen=None, tier=f.tier, reason=str(e),
                    private=int(f.private), tokens_est=f.tokens, fallbacks=0,
                    latency_ms=0, status="no_route", summary=str(e))
            return _error(422, str(e), "no_route")

        try:
            result = await executor.run(decision.candidates, body)
        except UpstreamError as e:
            log.add(requested=requested, chosen=None, tier=decision.tier, reason=decision.reason,
                    private=int(decision.private), tokens_est=f.tokens, fallbacks=0,
                    latency_ms=0, status=f"upstream_{e.status}")
            return JSONResponse(
                content=_safe_json(e.body), status_code=e.status
            )
        except AllFailedError as e:
            log.add(requested=requested, chosen=None, tier=decision.tier, reason=decision.reason,
                    private=int(decision.private), tokens_est=f.tokens,
                    fallbacks=len(e.attempts), latency_ms=0, status="all_failed")
            return _error(502, f"Every candidate failed: {e}", "all_failed")

        log.add(requested=requested, chosen=result.model.id, tier=decision.tier,
                reason=decision.reason, private=int(decision.private), tokens_est=f.tokens,
                fallbacks=result.fallbacks, latency_ms=int(result.latency_s * 1000), status="ok",
                summary=decision.summary + (
                    f" The first choice failed, so {result.model.name} answered."
                    if result.fallbacks else ""
                ))
        route_headers = {
            "X-Route-Model": result.model.id,
            "X-Route-Tier": decision.tier,
            "X-Route-Reason": decision.reason.encode("ascii", "replace").decode()[:400],
            "X-Route-Fallbacks": str(result.fallbacks),
            "X-Route-Summary": decision.summary.encode("ascii", "replace").decode()[:400],
        }
        if result.stream is not None:
            return StreamingResponse(
                result.stream, media_type="text/event-stream", headers=route_headers
            )
        return JSONResponse(result.body, headers=route_headers)

    def require_key(request: Request) -> None:
        if not authorized(request):
            raise HTTPException(401, "Invalid API key.")

    app.include_router(support_router(lambda: state["support"], require_key))

    # ----- tasks: split, route, run, merge -----
    @app.post("/router/tasks")
    async def start_task(request: Request) -> Any:
        if not authorized(request):
            return _error(401, "Invalid API key.", "unauthorized")
        try:
            data = await request.json()
            task = str(data["task"]).strip()
            if not task:
                raise ValueError
        except (ValueError, KeyError, TypeError):
            return _error(400, "Send JSON like {\"task\": \"...\"}.", "invalid_request")
        prefs = Prefs(
            prefer=data.get("prefer") or config.prefer,
            local_only=bool(data.get("local_only")) or config.privacy.default == "local-only",
            max_cost_usd=config.budget.max_cost_per_request_usd,
        )
        run = state["orchestrator"].start(task, prefs)
        return run.snapshot()

    @app.get("/router/tasks")
    async def list_tasks(request: Request) -> Any:
        if not authorized(request):
            return _error(401, "Invalid API key.", "unauthorized")
        runs = list(state["orchestrator"].runs.values())[::-1]
        return [
            {"id": r.id, "task": r.task[:200], "status": r.status, "created": r.created,
             "steps": len(r.steps), "cost_usd": round(r.total_cost(), 6),
             "local_share": r.local_share()}
            for r in runs
        ]

    @app.get("/router/tasks/{run_id}")
    async def get_task(run_id: str, request: Request) -> Any:
        if not authorized(request):
            return _error(401, "Invalid API key.", "unauthorized")
        run = state["orchestrator"].runs.get(run_id)
        if run is None:
            return _error(404, "No such task.", "not_found")
        return run.snapshot()

    @app.get("/router/tasks/{run_id}/events")
    async def task_events(run_id: str, request: Request) -> Any:
        """Server-sent events: every past event first, then live ones until the task ends."""
        if not authorized(request):
            return _error(401, "Invalid API key.", "unauthorized")
        orch: Orchestrator = state["orchestrator"]
        run = orch.runs.get(run_id)
        if run is None:
            return _error(404, "No such task.", "not_found")
        queue = orch.subscribe(run)

        async def stream() -> AsyncIterator[bytes]:
            import json

            try:
                while True:
                    try:
                        event = await asyncio.wait_for(queue.get(), timeout=15)
                    except asyncio.TimeoutError:
                        yield b": keep-alive\n\n"
                        continue
                    yield f"data: {json.dumps(event)}\n\n".encode()
                    if event["type"] == "finished":
                        break
            finally:
                if queue in run.listeners:
                    run.listeners.remove(queue)

        return StreamingResponse(stream(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache"})

    ui_dir = Path(__file__).parent / "ui"
    if ui_dir.is_dir():
        app.mount("/ui", StaticFiles(directory=ui_dir), name="ui")

        @app.get("/", include_in_schema=False)
        async def index() -> FileResponse:
            return FileResponse(ui_dir / "index.html")

    return app


def _safe_json(raw: bytes) -> Any:
    import json

    try:
        return json.loads(raw)
    except ValueError:
        return {"error": {"message": raw.decode("utf-8", "replace")[:500], "type": "upstream"}}
