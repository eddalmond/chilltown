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

    worker = Worker(
        store,
        backend,
        first_token_timeout_s=float(cfg.get("first_token_timeout_s", 120)),
        slow_min_tok_per_sec=float(cfg.get("slow_min_tok_per_sec", 0.6)),
        stall_timeout_s=float(cfg.get("stall_timeout_s", 90)),
        reaper_timeout_s=int(cfg.get("reaper_timeout_s", 3600)),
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
