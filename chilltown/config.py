"""Configuration: a small YAML file with sensible defaults.

We only need a handful of keys, so a minimal reader is used rather than adding
PyYAML as a dependency. Supported syntax: `key: value`, `key: {a: 1}` (JSON),
comments, and nested sections one level deep.

Search order:
  1. $CHILLTOWN_CONFIG
  2. ./config.yaml
  3. ~/.config/chilltown/config.yaml
  4. built-in defaults
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

DEFAULTS: dict[str, Any] = {
    "backend": "llama",
    "url": "http://127.0.0.1:8086",
    "model": "",
    "max_tokens": 8192,
    "temperature": 0.7,
    "bind": "0.0.0.0",
    "port": 8095,
    "db": "chilltown.db",
    "agent_token": "",
    "first_token_timeout_s": 120.0,
    "slow_min_tok_per_sec": 0.6,
    "stall_timeout_s": 90.0,
    "reaper_timeout_s": 3600,
}


def _parse_scalar(v: str) -> Any:
    v = v.strip()
    if v in ("", "null", "~"):
        return None
    if v in ("true", "True"):
        return True
    if v in ("false", "False"):
        return False
    if v.startswith(("{", "[")):
        try:
            return json.loads(v)
        except json.JSONDecodeError:
            return v
    # strip inline comment for unquoted values
    try:
        return int(v)
    except ValueError:
        pass
    try:
        return float(v)
    except ValueError:
        pass
    return v.strip(chr(34)).strip(chr(39))


def load_yaml(path: Path) -> dict[str, Any]:
    """Read the tiny subset of YAML we use. Unknown lines are ignored."""
    out: dict[str, Any] = {}
    if not path.exists():
        return out
    depth_key: str | None = None
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.rstrip()
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if not line.startswith(" "):
            depth_key = None
            if ":" not in line:
                continue
            key, _, rest = line.partition(":")
            key = key.strip()
            rest = rest.split(" #")[0].strip() if " #" in rest else rest.strip()
            if rest == "":
                depth_key = key
                out.setdefault(key, {})
            else:
                out[key] = _parse_scalar(rest)
        elif depth_key is not None and ":" in line:
            key, _, rest = line.partition(":")
            out[depth_key][key.strip()] = _parse_scalar(rest)
    return out


def find_config() -> Path | None:
    env = os.environ.get("CHILLTOWN_CONFIG")
    if env and Path(env).exists():
        return Path(env)
    local = Path("config.yaml")
    if local.exists():
        return local
    user = Path.home() / ".config" / "chilltown" / "config.yaml"
    if user.exists():
        return user
    return None


def load(path: str | None = None) -> dict[str, Any]:
    cfg = dict(DEFAULTS)
    p = Path(path) if path else find_config()
    if p:
        cfg.update(load_yaml(p))
    # env overrides
    for key, env in (
        ("url", "LLAMA_URL"),
        ("db", "CHILLTOWN_DB"),
        ("agent_token", "AGENT_TOKEN"),
        ("port", "CHILLTOWN_PORT"),
    ):
        if os.environ.get(env):
            cfg[key] = _parse_scalar(os.environ[env])
    # resolve relative db path against the config dir
    if p and not os.path.isabs(str(cfg["db"])):
        cfg["db"] = str((p.parent / str(cfg["db"])).resolve())
    return cfg
