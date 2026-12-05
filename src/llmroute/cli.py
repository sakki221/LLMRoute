"""Command line: serve, models, explain."""

from __future__ import annotations

import argparse
import asyncio
import sys

import httpx

from . import __version__
from .config import load_config
from .features import inspect_request
from .health import Health
from .models import NoRouteError, Prefs
from .registry import Registry
from .router import route


def _cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from .server import create_app

    cfg = load_config(args.config)
    host = args.host or cfg.server.host
    port = args.port or cfg.server.port
    print(f"llmroute {__version__} listening on http://{host}:{port}/v1")
    uvicorn.run(create_app(cfg), host=host, port=port, log_level="info")
    return 0


def _cmd_app(args: argparse.Namespace) -> int:
    from .desktop import main as desktop_main

    return desktop_main()


async def _registry(args: argparse.Namespace) -> tuple[Registry, httpx.AsyncClient]:
    cfg = load_config(args.config)
    client = httpx.AsyncClient()
    reg = Registry(cfg, client)
    await reg.refresh()
    return reg, client


def _cmd_models(args: argparse.Namespace) -> int:
    async def go() -> int:
        reg, client = await _registry(args)
        await client.aclose()
        if not reg.models:
            print("No models found. Start Ollama or declare hosted models in router.yaml.")
            return 1
        print(f"{'MODEL':44} {'WHERE':7} {'CTX':>8} {'VISION':6} {'TOOLS':5} {'~B':>5}")
        for m in reg.all():
            print(
                f"{m.id:44} {'local' if m.local else 'hosted':7} {m.context:>8} "
                f"{'yes' if m.vision else '-':6} {'yes' if m.tools else '-':5} {m.capability:>5g}"
            )
        return 0

    return asyncio.run(go())


def _cmd_explain(args: argparse.Namespace) -> int:
    async def go() -> int:
        reg, client = await _registry(args)
        await client.aclose()
        cfg = reg.config
        body = {"messages": [{"role": "user", "content": args.prompt}]}
        f = inspect_request(body, cfg.privacy.local_only_if)
        prefs = Prefs(prefer=args.prefer or cfg.prefer, local_only=args.local_only)
        print(f"difficulty: tier={f.tier} score={f.score:.2f} tokens~{f.tokens}")
        if f.private:
            print(f"private content detected: {', '.join(sorted(set(f.private_reasons)))}")
        try:
            d = route(f, prefs, reg, cfg, Health())
        except NoRouteError as e:
            print(f"no route: {e}")
            return 2
        print(f"chosen: {d.candidates[0].id}")
        print(f"why: {d.reason}")
        print("fallbacks: " + (", ".join(m.id for m in d.candidates[1:4]) or "none"))
        return 0

    return asyncio.run(go())


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="llmroute", description=__doc__)
    p.add_argument("--version", action="version", version=__version__)
    p.add_argument("-c", "--config", help="path to router.yaml")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("serve", help="run the OpenAI-compatible server")
    s.add_argument("--host")
    s.add_argument("--port", type=int)
    s.set_defaults(fn=_cmd_serve)

    a = sub.add_parser("app", help="run as a desktop app with the dashboard window")
    a.set_defaults(fn=_cmd_app)

    m = sub.add_parser("models", help="list models the router can see")
    m.set_defaults(fn=_cmd_models)

    e = sub.add_parser("explain", help="show which model a prompt would go to, and why")
    e.add_argument("prompt")
    e.add_argument("--prefer", choices=["local", "cheapest", "fastest", "best"])
    e.add_argument("--local-only", action="store_true")
    e.set_defaults(fn=_cmd_explain)

    args = p.parse_args(argv)
    try:
        return args.fn(args)
    except FileNotFoundError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
