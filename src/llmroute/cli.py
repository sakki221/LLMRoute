"""Command line: serve, run, models, explain, keys, support-eval, lab and more."""

from __future__ import annotations

import argparse
import asyncio
import sys

import httpx

from . import __version__
from .config import load_config
from .executor import Executor
from .features import inspect_request
from .health import Health
from .models import NoRouteError, Prefs
from .registry import Registry
from .router import route


def _cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from .config import resolve_config_path
    from .server import create_app

    cfg = load_config(args.config)
    host = args.host or cfg.server.host
    port = args.port or cfg.server.port
    print(f"llmroute {__version__} listening on http://{host}:{port}/v1")
    app = create_app(cfg, config_path=resolve_config_path(args.config))
    uvicorn.run(app, host=host, port=port, log_level="info")
    return 0


def make_executor(client: httpx.AsyncClient, health: Health, cfg) -> Executor:
    return Executor(client, health, cfg.request_timeout_seconds,
                    cfg.first_token_timeout_seconds, cfg.rate_limit_max_wait_seconds)


def _cmd_demo(args: argparse.Namespace) -> int:
    import uvicorn

    from .demo import demo_client, demo_config
    from .server import create_app

    cfg = demo_config()
    cfg.server.host, cfg.server.port = args.host, args.port
    url = f"http://{args.host}:{args.port}"
    print(f"llmroute {__version__} DEMO MODE (stand-in models, no keys needed)")
    print(f"Dashboard: {url}/   API: {url}/v1")
    app = create_app(cfg, client=demo_client(), config_path="(demo mode: built-in settings)")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    """Split a task into steps, route each one, run them and merge the answer."""

    from .orchestrator import Orchestrator

    async def go() -> int:
        if args.demo:
            from .demo import demo_client, demo_config

            cfg, client = demo_config(), demo_client()
        else:
            cfg, client = load_config(args.config), httpx.AsyncClient(timeout=120)
        reg = Registry(cfg, client)
        await reg.refresh()
        health = Health()
        orch = Orchestrator(reg, make_executor(client, health, cfg), cfg, health)
        run = orch.start(args.task)
        queue = orch.subscribe(run)
        while True:
            e = await queue.get()
            t = e["type"]
            if t == "planner_started":
                print(f"planning with {e['model']}...")
            elif t == "plan":
                for s in e["steps"]:
                    deps = f" (after {', '.join(s['depends_on'])})" if s["depends_on"] else ""
                    print(f"  {s['id']} {s['title']}{deps} -> {s['model']}")
            elif t == "step_done":
                print(f"  done {e['step']} on {e['model']} in {e['latency_ms']} ms")
            elif t == "step_failed":
                print(f"  FAILED {e['step']}: {e['error']}")
            elif t == "merger_started":
                print(f"merging with {e['model']}...")
            elif t == "finished":
                break
        await client.aclose()
        if run.status != "done":
            print(f"failed: {run.error}")
            return 1
        share = run.local_share()
        print(f"\n{run.final}\n")
        print(f"cost ${run.total_cost():.5f}, {run.total_tokens()} tokens, "
              f"{'' if share is None else f'{share:.0%} on this computer, '}"
              f"{run.finished - run.created:.1f} s")
        return 0

    return asyncio.run(go())


def _cmd_orch_eval(args: argparse.Namespace) -> int:
    from pathlib import Path

    from .lab import orch_eval

    async def go() -> int:
        if args.demo:
            from .demo import demo_client, demo_config

            cfg, client = demo_config(), demo_client()
        else:
            cfg, client = load_config(args.config), httpx.AsyncClient(timeout=180)
        reg = Registry(cfg, client)
        await reg.refresh()
        health = Health()
        tasks = orch_eval.load_tasks(Path(args.tasks))[: args.limit or None]
        print(f"Evaluating {len(tasks)} tasks (two answers and one judgement each)...")
        results = await orch_eval.evaluate(
            tasks, reg, make_executor(client, health, cfg), cfg, health,
            strong=args.strong, judge=args.judge, seed=args.seed,
        )
        await client.aclose()
        path = orch_eval.write(results, Path(args.out), demo=args.demo)
        print(path.read_text(encoding="utf-8"))
        return 0

    return asyncio.run(go())


def _cmd_support_eval(args: argparse.Namespace) -> int:
    from pathlib import Path

    from .support import evaluate as ev

    async def go() -> int:
        if args.demo:
            from . import demo

            demo.SPEED = dict.fromkeys(demo.SPEED, 0.0)  # nothing to wait for
            demo.RATE_LIMIT_PER_10S = 0
            cfg, client = demo.demo_config(), demo.demo_client()
        else:
            cfg, client = load_config(args.config), httpx.AsyncClient(timeout=180)
        reg = Registry(cfg, client)
        await reg.refresh()
        questions = ev.load_questions(Path(args.questions))[: args.limit or None]
        print(f"Asking {len(questions)} questions two ways...")
        health = Health()
        results = {
            name: await ev.run(questions, reg, make_executor(client, health, cfg), cfg, health,
                               strong_only=strong, parallel=args.parallel)
            for name, strong in (("Small model first", False), ("Strong model only", True))
        }
        await client.aclose()
        print(ev.write(results, Path(args.out), demo=args.demo).read_text(encoding="utf-8"))
        return 0

    return asyncio.run(go())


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
        print(f"why: {d.summary}")
        print(f"details: {d.reason}")
        print("fallbacks: " + (", ".join(m.id for m in d.candidates[1:4]) or "none"))
        return 0

    return asyncio.run(go())


def _cmd_keys(args: argparse.Namespace) -> int:
    """Show which providers have an API key set. Never prints a key."""
    import os

    from .config import BUILTIN_PROVIDERS

    cfg = load_config(args.config)
    extra = [p.name for p in cfg.providers if p.name not in BUILTIN_PROVIDERS]
    names = list(BUILTIN_PROVIDERS) + extra
    print(f"{'PROVIDER':12} {'KEY VARIABLE':22} STATUS")
    for name in names:
        p = cfg.provider(name)
        env = p.api_key_env if p else None
        status = "no key needed" if not env else ("set" if os.environ.get(env) else "missing")
        print(f"{name:12} {env or '-':22} {status}")
    used = sorted({m.id.partition("/")[0] for m in cfg.models})
    if used:
        print(f"\nProviders used by models in your config: {', '.join(used)}")
    from .config import env_txt_hint

    hint = env_txt_hint(args.config)
    if hint:
        print(f"\nNote: {hint}")
    return 0


def _explain_failure(attempts: list[tuple[str, str]], status: int | None) -> str:
    if status == 401 or status == 403:
        return "key rejected: check it in .env (no spaces, no quotes needed)"
    if status == 404:
        return "model id not found: run `llmroute remote-models <provider>` and update it"
    if status == 429:
        return "rate limited right now (free tier); it works again after a short wait"
    if status in (500, 502, 503, 504, 529):
        return ("provider busy or down right now (not your setup); LLMRoute uses your other "
                "models meanwhile")
    return "; ".join(e for _, e in attempts) or "failed"


async def check_models(cfg, client: httpx.AsyncClient) -> list[dict]:
    """Send every model one tiny request, all at the same time. Returns one row per model."""
    import os
    import time

    from .executor import AllFailedError, UpstreamError

    reg = Registry(cfg, client)
    await reg.refresh()
    ex = Executor(client, Health(), 60, 30, rate_limit_max_wait_s=0)
    body = {"messages": [{"role": "user", "content": "Reply with the single word OK."}],
            "max_tokens": 5, "stream": False}

    async def one(m) -> dict:
        row = {"model": m.id, "local": m.local, "ok": False, "seconds": None, "note": ""}
        if m.api_key_env and not os.environ.get(m.api_key_env):
            row["note"] = f"no key: set {m.api_key_env} in .env"
            return row
        t = time.monotonic()
        try:
            await ex.run([m], body, max_attempts=1)
            row.update(ok=True, seconds=round(time.monotonic() - t, 2), note="works")
        except AllFailedError as e:
            st = None
            for _, msg in e.attempts:
                for code in (401, 403, 404, 429, 500, 502, 503, 504, 529):
                    if str(code) in msg:
                        st = code
            row["note"] = _explain_failure(e.attempts, st)
        except UpstreamError as e:
            row["note"] = f"HTTP {e.status}: the provider refused the request"
        return row

    return list(await asyncio.gather(*(one(m) for m in reg.all())))


def _cmd_check(args: argparse.Namespace) -> int:
    """Test every configured model with one tiny real request (costs nothing on free tiers)."""
    async def go() -> list[dict]:
        if args.demo:
            from .demo import demo_client, demo_config

            cfg, client = demo_config(), demo_client()
        else:
            cfg, client = load_config(args.config), httpx.AsyncClient(timeout=60)
        try:
            return await check_models(cfg, client)
        finally:
            await client.aclose()

    from .config import env_txt_hint

    rows = asyncio.run(go())
    hint = env_txt_hint(args.config)
    if hint and any(r["note"].startswith("no key") for r in rows):
        print(f"Note: {hint}\n")
    if not rows:
        print("No models found. Start Ollama, or add hosted models to router.yaml.")
        return 1
    print(f"{'MODEL':42} {'WHERE':7} {'RESULT':6} {'TIME':>6}  NOTE")
    for r in sorted(rows, key=lambda r: (not r["ok"], r["model"])):
        t = f"{r['seconds']:.1f}s" if r["seconds"] is not None else "-"
        print(f"{r['model']:42} {'local' if r['local'] else 'hosted':7} "
              f"{'OK' if r['ok'] else 'FAIL':6} {t:>6}  {r['note']}")
    ok = sum(r["ok"] for r in rows)
    print(f"\n{ok} of {len(rows)} models answered.")
    return 0 if ok else 1


def _cmd_remote_models(args: argparse.Namespace) -> int:
    """List the model ids a hosted provider offers, so they can be copied into router.yaml."""
    import os

    cfg = load_config(args.config)
    p = cfg.provider(args.provider)
    if p is None or not p.base_url:
        print(f"error: unknown provider {args.provider!r}. Add it under providers: in router.yaml.")
        return 2
    headers = {}
    if p.api_key_env:
        key = os.environ.get(p.api_key_env)
        if not key:
            print(f"error: {p.api_key_env} is not set. See docs/FREE_SETUP.md.")
            return 2
        headers["Authorization"] = f"Bearer {key}"
    try:
        r = httpx.get(f"{p.base_url.rstrip('/')}/models", headers=headers, timeout=20.0)
        r.raise_for_status()
    except httpx.HTTPError as e:
        print(f"error: could not list models from {args.provider}: {e}")
        return 1
    ids = sorted(m.get("id", "") for m in r.json().get("data", []) if m.get("id"))
    if args.free:
        ids = [i for i in ids if i.endswith(":free")]
    for i in ids:
        # Gemini returns "models/<name>"; the chat endpoint wants just the name.
        print(f"{args.provider}/{i.removeprefix('models/')}")
    if not ids:
        print("(no models returned)")
    return 0


def _cmd_lab(args: argparse.Namespace) -> int:
    from pathlib import Path

    try:
        from .lab.data import load_routerbench
        from .lab.embed import attach_embeddings
        from .lab.report import run_all
    except ImportError as e:
        print(f"error: the lab needs extra packages: pip install -e '.[lab]' ({e})")
        return 2
    print("Loading RouterBench (downloads about 100 MB the first time)...")
    bench = load_routerbench(Path(args.data) if args.data else None)
    if not args.no_embeddings:
        print("Embedding prompts (about 10 minutes the first time, then cached)...")
        attach_embeddings(bench)
    seeds = list(range(args.seeds))
    print(f"{len(bench)} prompts, {len(bench.models)} models, {len(seeds)} seeds. Running...")
    run_all(bench, Path(args.out), seeds=seeds)
    print(f"Done. See {Path(args.out) / 'summary.md'} and the pareto_*.png charts.")
    return 0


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

    dm = sub.add_parser("demo", help="run the dashboard with stand-in models (no keys needed)")
    dm.add_argument("--host", default="127.0.0.1")
    dm.add_argument("--port", type=int, default=4000)
    dm.set_defaults(fn=_cmd_demo)

    rn = sub.add_parser("run", help="split a task into steps, route each, and merge the answer")
    rn.add_argument("task")
    rn.add_argument("--demo", action="store_true", help="use stand-in models")
    rn.set_defaults(fn=_cmd_run)

    oe = sub.add_parser("orch-eval", help="compare split-and-route against one strong model")
    oe.add_argument("--tasks", default="examples/orch_tasks.jsonl")
    oe.add_argument("--baseline", "--strong", dest="strong",
                    help="the one model to compare against, e.g. groq/openai/gpt-oss-120b "
                         "(default: the strongest configured; others stand in if it is down)")
    oe.add_argument("--judge", help="judge model id (default: same as --strong)")
    oe.add_argument("--limit", type=int, default=0, help="only the first N tasks")
    oe.add_argument("--out", default="results/orchestration")
    oe.add_argument("--seed", type=int, default=0)
    oe.add_argument("--demo", action="store_true", help="use stand-in models")
    oe.set_defaults(fn=_cmd_orch_eval)

    se = sub.add_parser("support-eval", help="measure the support agent on a question set")
    se.add_argument("--questions", default="examples/support_questions.jsonl")
    se.add_argument("--out", default="results/support")
    se.add_argument("--limit", type=int, default=0, help="only the first N questions")
    se.add_argument("--parallel", type=int, default=2, help="questions at the same time")
    se.add_argument("--demo", action="store_true", help="use stand-in models")
    se.set_defaults(fn=_cmd_support_eval)

    ck = sub.add_parser("check", help="send every model one tiny request to see what works")
    ck.add_argument("--demo", action="store_true", help="use stand-in models")
    ck.set_defaults(fn=_cmd_check)

    k = sub.add_parser("keys", help="show which providers have an API key set")
    k.set_defaults(fn=_cmd_keys)

    rm = sub.add_parser(
        "remote-models", help="list model ids a hosted provider offers (to copy into router.yaml)"
    )
    rm.add_argument("provider", help="openai, anthropic, openrouter, groq, gemini, or your own")
    rm.add_argument("--free", action="store_true", help="only OpenRouter's :free models")
    rm.set_defaults(fn=_cmd_remote_models)

    lab = sub.add_parser("lab", help="evaluate routing strategies offline on RouterBench")
    lab.add_argument("--data", help="local routerbench .pkl or .parquet (default: download)")
    lab.add_argument("--out", default="results", help="output folder (default: results)")
    lab.add_argument("--seeds", type=int, default=5, help="number of seeds (default: 5)")
    lab.add_argument(
        "--no-embeddings", action="store_true", help="skip the embedding-based routers"
    )
    lab.set_defaults(fn=_cmd_lab)

    args = p.parse_args(argv)
    try:
        return args.fn(args)
    except FileNotFoundError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
