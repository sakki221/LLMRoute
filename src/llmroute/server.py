"""OpenAI-compatible HTTP API."""

from __future__ import annotations

import asyncio
import contextlib
import os
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from . import __version__
from .config import Config
from .executor import AllFailedError, Executor, UpstreamError
from .features import inspect_request
from .health import Health
from .models import Decision, NoRouteError, Prefs
from .registry import Registry
from .router import VIRTUAL_MODELS, route
from .storage import DecisionLog


def _error(status: int, message: str, code: str = "router_error") -> JSONResponse:
    return JSONResponse(
        {"error": {"message": message, "type": code, "code": code}}, status_code=status
    )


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
        state.update(
            http=http,
            health=health,
            registry=registry,
            executor=Executor(
                http,
                health,
                config.request_timeout_seconds,
                config.first_token_timeout_seconds,
            ),
            log=DecisionLog(config.log.path),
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
                decision = Decision([m], f.tier, f"explicit model {m.id}", f.private)
        except NoRouteError as e:
            log.add(requested=requested, chosen=None, tier=f.tier, reason=str(e),
                    private=int(f.private), tokens_est=f.tokens, fallbacks=0,
                    latency_ms=0, status="no_route")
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
                fallbacks=result.fallbacks, latency_ms=int(result.latency_s * 1000), status="ok")
        route_headers = {
            "X-Route-Model": result.model.id,
            "X-Route-Tier": decision.tier,
            "X-Route-Reason": decision.reason.encode("ascii", "replace").decode()[:400],
            "X-Route-Fallbacks": str(result.fallbacks),
        }
        if result.stream is not None:
            return StreamingResponse(
                result.stream, media_type="text/event-stream", headers=route_headers
            )
        return JSONResponse(result.body, headers=route_headers)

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
