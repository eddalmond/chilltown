"""Entrypoint wiring: config -> store -> backend -> worker thread + API server."""

from __future__ import annotations

import argparse
import sys
import threading

from . import config as config_mod
from .api import serve
from .backends import make_backend
from .store import Store
from .worker import Worker


def run(cfg: dict) -> None:
    store = Store(cfg["db"])
    backend = make_backend(
        cfg.get("backend", "llama"),
        cfg.get("url", "http://127.0.0.1:8086"),
        cfg.get("model", ""),
        timeout=float(cfg.get("timeout_s", 600)),
    )

    # The agent's create_ticket tool posts back to this same API. Empty means
    # off — set ticket_creation: true in config to enable it.
    ticket_api = ""
    if cfg.get("ticket_creation", True):
        host = cfg.get("bind", "0.0.0.0")
        if host in ("0.0.0.0", "::"):
            host = "127.0.0.1"
        ticket_api = f"http://{host}:{cfg.get('port', 8095)}"

    worker = Worker(
        store,
        backend,
        first_token_timeout_s=float(cfg.get("first_token_timeout_s", 120)),
        slow_min_tok_per_sec=float(cfg.get("slow_min_tok_per_sec", 0.6)),
        stall_timeout_s=float(cfg.get("stall_timeout_s", 90)),
        reaper_timeout_s=int(cfg.get("reaper_timeout_s", 3600)),
        ticket_api=ticket_api,
        ticket_max_depth=int(cfg.get("ticket_max_depth", 1)),
        ticket_budget=int(cfg.get("ticket_budget", 3)),
        context_tokens=int(cfg.get("context_tokens", 12288)),
    )

    t = threading.Thread(target=worker.run_forever, name="worker", daemon=True)
    t.start()
    print(f"[worker] started, backend={backend.name} url={backend.url}")

    try:
        serve(cfg)
    finally:
        worker.stop()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="chilltown", description="ChillTown queue server")
    ap.add_argument("--config", help="path to config.yaml")
    ap.add_argument("--host", help="bind address")
    ap.add_argument("--port", type=int, help="bind port")
    args = ap.parse_args(argv)

    cfg = config_mod.load(args.config)
    if args.host:
        cfg["bind"] = args.host
    if args.port:
        cfg["port"] = args.port
    run(cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
