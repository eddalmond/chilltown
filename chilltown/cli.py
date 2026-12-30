"""ChillTown CLI.

    chilltown run          start the worker + board
    chilltown probe        detect hardware, load-test the model, write config.yaml
    chilltown jobs         list jobs (text table)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request

from . import __version__, config as config_mod
from .backends import make_backend
from .store import Store
from .worker import Worker


def cmd_run(args: argparse.Namespace) -> int:
    from .app import run as app_run

    cfg = config_mod.load(args.config)
    if args.host:
        cfg["bind"] = args.host
    if args.port:
        cfg["port"] = args.port
    app_run(cfg)
    return 0


def cmd_jobs(args: argparse.Namespace) -> int:
    cfg = config_mod.load(args.config)
    store = Store(cfg["db"])
    jobs = store.list_jobs(state=args.state, limit=args.limit)
    if not jobs:
        print("(no jobs)")
        return 0
    for j in jobs:
        tps = f"{j['tok_per_sec']:.2f} tok/s" if j["tok_per_sec"] else ""
        print(f"#{j['id']:<5} {j['state']:<11} {tps:<14} {j['title'][:60]}")
        if j["error"]:
            print(f"        ! {j['error'][:100]}")
    return 0


def _detect_hardware() -> dict:
    """Best-effort hardware detection, no third-party deps."""
    info: dict = {"ram_gb": None, "gpu": None, "cpus": os.cpu_count()}
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    info["ram_gb"] = round(int(line.split()[1]) / 1024 / 1024, 1)
                    break
    except OSError:
        pass
    try:
        import glob

        gpus = []
        for p in glob.glob("/sys/class/drm/card*/device/vendor"):
            with open(p) as f:
                vendor = f.read().strip()
            gpus.append(
                {
                    "vendor": {"0x1002": "amd", "0x10de": "nvidia", "0x8086": "intel"}.get(
                        vendor, vendor
                    )
                }
            )
        info["gpu"] = gpus[0] if gpus else None
    except OSError:
        pass
    return info


def cmd_probe(args: argparse.Namespace) -> int:
    """Detect hardware, load-test the model, write config.yaml.

    The point of the probe is honesty: rather than reading spec sheets and
    guessing, it loads the model and measures what actually happens.
    """
    cfg = config_mod.load(args.config)
    hw = _detect_hardware()
    print("ChillTown probe")
    print(f"  CPUs:  {hw.get('cpus')}")
    print(f"  RAM:   {hw.get('ram_gb')} GB")
    print(f"  GPU:   {hw.get('gpu') or 'none detected'}")

    backend = make_backend(
        cfg.get("backend", "llama"),
        cfg.get("url", "http://127.0.0.1:8086"),
        cfg.get("model", ""),
    )
    print(f"\n  backend: {backend.name} @ {backend.url}")

    if not backend.probe_ready():
        print("  ✗ server is not answering /health — start your model server first")
        return 1
    print("  ✓ server is up")

    # Load test: short prompt, small budget.
    print("\n  load test (may take a minute)...")
    import time

    prompt = "Count from 1 to 30, separated by spaces. Output only the numbers."
    t0 = time.time()
    first = None
    last = None
    tokens = 0
    text = ""
    try:
        for ev in backend.stream_events(prompt=prompt, max_tokens=16, temperature=0.0):
            if ev.text:
                now = time.time()
                if first is None:
                    first = now
                last = now
                tokens += 1
                text += ev.text
            if ev.done:
                break
    except Exception as e:
        print(f"  ✗ load test failed: {e}")
        return 1

    # Throughput spans first token -> last token. Using only the tail gives a
    # meaningless number (one token over 0.1s reads as "9 tok/s").
    if first and last and last > first and tokens > 1:
        elapsed = last - first
        tps = (tokens - 1) / elapsed
    else:
        elapsed = max(time.time() - (first or t0), 1e-6)
        tps = tokens / elapsed if tokens else 0.0
    print(f"  response: {text.strip()[:80]!r}")
    print(f"  throughput: {tps:.2f} tok/s ({tokens} tokens in {elapsed:.1f}s)")

    if tps < 0.6:
        print(
            "\n  ⚠ this looks like the thrash cliff (below 0.6 tok/s).\n"
            "    The model config probably doesn't fit this machine.\n"
            "    Try a smaller quant, fewer GPU layers, or a smaller context."
        )
        return 2

    if tps < 3.0:
        print("\n  ~ slow but workable for batch use. This is what ChillTown is for.")
    else:
        print("\n  ✓ healthy throughput.")

    # Write config if asked.
    if args.write:
        out = args.config or "config.yaml"
        data = dict(cfg)
        data["ram_gb"] = hw.get("ram_gb")
        lines = ["# ChillTown config — written by `chilltown probe`"]
        lines.append(f"# measured {tps:.2f} tok/s on {hw.get('cpus')} CPUs / {hw.get('ram_gb')} GB RAM")
        for k, v in data.items():
            if isinstance(v, (str, int, float, bool)):
                lines.append(f"{k}: {v}")
        with open(out, "w") as f:
            f.write("\n".join(lines) + "\n")
        print(f"\n  wrote {out}")
    return 0


def cmd_agent(args: argparse.Namespace) -> int:
    """Run a tool-calling loop against a working directory."""
    from . import agent as agent_mod

    cfg = config_mod.load(args.config)
    backend = make_backend(
        cfg.get("backend", "llama"),
        cfg.get("url", "http://127.0.0.1:8086"),
        cfg.get("model", ""),
        timeout=float(cfg.get("timeout_s", 600)),
        extra=cfg.get("extra") or {},
    )

    prompt = args.prompt
    if prompt == "-":
        prompt = sys.stdin.read()

    print(f"chilltown agent — working dir {args.dir}")
    print(f"  model: {backend.name} @ {backend.url}")
    print(f"  budget: {args.max_steps} steps, {args.max_tokens} tokens/turn")
    print()

    def on_step(step: int, name: str, tool_args: dict, result: str) -> None:
        shown = tool_args.get("path") or tool_args.get("command") or ""
        first = (result or "").splitlines()[0][:70] if result else ""
        print(f"  [{step}] {name}({str(shown)[:50]}) -> {first}")

    try:
        res = agent_mod.run_agent(
            backend.chat,
            prompt,
            working_dir=args.dir,
            system=args.system or "",
            max_steps=args.max_steps,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            on_step=on_step,
            ticket_api=args.ticket_api or "",
        )
    except agent_mod.AgentError as e:
        print(f"agent failed: {e}", file=sys.stderr)
        return 1

    print()
    print("--- diff ---")
    print(res["diff"] or "(no changes)")
    print()
    print(f"--- summary ({res['steps']} steps) ---")
    print(res["output"] or "(no summary)")
    print()
    print(f"scratch tree kept at: {res['scratch']}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="chilltown", description="ChillTown queue server")
    ap.add_argument("--version", action="version", version=f"chilltown {__version__}")
    sub = ap.add_subparsers(dest="cmd")

    run_p = sub.add_parser("run", help="start the worker and board")
    run_p.add_argument("--config")
    run_p.add_argument("--host")
    run_p.add_argument("--port", type=int)
    run_p.set_defaults(func=cmd_run)

    probe_p = sub.add_parser("probe", help="detect hardware and load-test the model")
    probe_p.add_argument("--config")
    probe_p.add_argument("--write", action="store_true", help="write config.yaml")
    probe_p.set_defaults(func=cmd_probe)

    jobs_p = sub.add_parser("jobs", help="list jobs")
    jobs_p.add_argument("--config")
    jobs_p.add_argument("--state")
    jobs_p.add_argument("--limit", type=int, default=20)
    jobs_p.set_defaults(func=cmd_jobs)

    agent_p = sub.add_parser(
        "agent",
        help="run a tool-calling agent loop against a scratch copy of a directory",
    )
    agent_p.add_argument("prompt", help="task for the model, or '-' to read stdin")
    agent_p.add_argument("--dir", default=".", help="working directory to copy and edit")
    agent_p.add_argument("--config")
    agent_p.add_argument("--system", help="override the system prompt")
    agent_p.add_argument("--max-steps", type=int, default=12)
    agent_p.add_argument("--max-tokens", type=int, default=2048)
    agent_p.add_argument("--temperature", type=float, default=0.2)
    agent_p.add_argument(
        "--ticket-api",
        help="base URL of a running ChillTown API; enables the create_ticket tool",
    )
    agent_p.set_defaults(func=cmd_agent)

    args = ap.parse_args(argv)
    if not getattr(args, "func", None):
        ap.print_help()
        return 1
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
