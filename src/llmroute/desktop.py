"""Desktop app: starts the router and opens the dashboard in its own window.

Built into a double-click Windows program with PyInstaller (see packaging/). It also runs
anywhere Python does with `llmroute app`.
"""

from __future__ import annotations

import contextlib
import logging
import os
import socket
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

from . import __version__
from .config import Config, load_config

STARTER_CONFIG = """\
# LLMRoute settings. Everything here is optional; remove the leading # to use a line.
# After editing, quit and reopen LLMRoute. Local models (Ollama, LM Studio, llama.cpp)
# are found automatically.

# prefer: local            # local | cheapest | fastest | best

# privacy:
#   default: allow-hosted  # or local-only
#   local_only_if: [secrets, pii]

# budget:
#   max_cost_per_request_usd: 0.05

# Hosted models you are willing to use (costs are USD per million tokens).
# API keys are read from environment variables such as OPENAI_API_KEY,
# ANTHROPIC_API_KEY or OPENROUTER_API_KEY.
# models:
#   - id: openai/PUT-A-MODEL-NAME-HERE
#     cost_in: 0.15
#     cost_out: 0.60
#     capability: 40
"""


def data_dir() -> Path:
    base = os.environ.get("APPDATA") if sys.platform == "win32" else None
    root = Path(base) if base else Path.home()
    d = root / ("LLMRoute" if base else ".llmroute")
    d.mkdir(parents=True, exist_ok=True)
    return d


def _setup_logging(d: Path) -> None:
    """A windowed program has no console, so write logs to a file."""
    log_file = d / "llmroute.log"
    handler = logging.FileHandler(log_file, encoding="utf-8")
    logging.basicConfig(
        level=logging.INFO,
        handlers=[handler],
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    if sys.stdout is None or sys.stderr is None:  # PyInstaller --windowed
        stream = open(log_file, "a", encoding="utf-8", buffering=1)  # noqa: SIM115
        sys.stdout = sys.stdout or stream
        sys.stderr = sys.stderr or stream


def _port_free(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex((host, port)) != 0


def _is_llmroute(url: str) -> bool:
    try:
        with urllib.request.urlopen(f"{url}/health", timeout=1) as r:
            return b'"status"' in r.read()
    except Exception:
        return False


def _free_port(host: str) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return s.getsockname()[1]


def _load(d: Path) -> tuple[Config, Path]:
    path = d / "router.yaml"
    if not path.exists():
        path.write_text(STARTER_CONFIG, encoding="utf-8")
    cfg = load_config(path)
    if cfg.log.path == Config().log.path:  # not customised: keep data with the app
        cfg.log.path = str(d / "decisions.db")
    return cfg, path


def _wait_ready(url: str, seconds: float = 20.0) -> bool:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if _is_llmroute(url):
            return True
        time.sleep(0.15)
    return False


def _open_window(url: str) -> bool:
    """Show the dashboard in a native window. Returns False if that is not possible."""
    try:
        import webview
    except ImportError:
        return False
    try:
        webview.create_window("LLMRoute", url, width=1240, height=820, min_size=(900, 600))
        webview.start()
        return True
    except Exception:
        logging.getLogger("llmroute.desktop").exception("Native window failed")
        return False


def _fallback_window(url: str, stop: threading.Event) -> None:
    """No native window available: open the browser and show a tiny control window."""
    webbrowser.open(url)
    try:
        import tkinter as tk
    except ImportError:
        stop.wait()
        return
    root = tk.Tk()
    root.title("LLMRoute")
    root.geometry("360x150")
    tk.Label(root, text="LLMRoute is running", font=("Segoe UI", 12, "bold")).pack(pady=(18, 4))
    tk.Label(root, text=url).pack()
    row = tk.Frame(root)
    row.pack(pady=14)
    tk.Button(row, text="Open dashboard", command=lambda: webbrowser.open(url)).pack(
        side="left", padx=6
    )
    tk.Button(row, text="Quit", command=root.destroy).pack(side="left", padx=6)
    root.mainloop()


def main() -> int:
    d = data_dir()
    _setup_logging(d)
    log = logging.getLogger("llmroute.desktop")
    log.info("Starting LLMRoute %s", __version__)

    try:
        cfg, cfg_path = _load(d)
    except Exception as e:  # bad YAML etc.: tell the user where the file is
        log.exception("Could not read settings")
        _show_error(f"LLMRoute could not read its settings file:\n\n{d / 'router.yaml'}\n\n{e}")
        return 2

    host = "127.0.0.1"  # the desktop app is always local-only
    url = f"http://{host}:{cfg.server.port}"
    if not _port_free(host, cfg.server.port):
        if _is_llmroute(url):  # already running: just show it
            log.info("Already running at %s", url)
            if not _open_window(url):
                webbrowser.open(url)
            return 0
        cfg.server.port = _free_port(host)
        url = f"http://{host}:{cfg.server.port}"

    import uvicorn

    from .server import create_app

    app = create_app(cfg, config_path=str(cfg_path))
    server = uvicorn.Server(
        uvicorn.Config(app, host=host, port=cfg.server.port, log_config=None, access_log=False)
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    if not _wait_ready(url):
        log.error("Server did not start")
        _show_error(f"LLMRoute could not start. See the log file:\n\n{d / 'llmroute.log'}")
        return 1
    log.info("Dashboard at %s", url)

    stop = threading.Event()
    if not _open_window(url):
        _fallback_window(url, stop)
    server.should_exit = True
    thread.join(timeout=5)
    return 0


def _show_error(message: str) -> None:
    with contextlib.suppress(Exception):
        import tkinter as tk
        from tkinter import messagebox

        root = tk.Tk()
        root.withdraw()
        messagebox.showerror("LLMRoute", message)
        root.destroy()


if __name__ == "__main__":
    sys.exit(main())
