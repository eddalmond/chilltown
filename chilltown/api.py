"""JSON HTTP API + static board server.

Uses only the standard library (http.server + ThreadingHTTPServer), so there is
nothing to install.

Auth rules (decided with the user):
  * Requests from private/LAN addresses are trusted for everything — this matches
    the rest of the homelab and keeps the board usable.
  * Job creation from a non-LAN address requires `Authorization: Bearer <token>`.
  * The agent token is separate from the board and scoped to create/read only:
    no delete, no config, no cancel. It can be set in config (`agent_token`).
"""

from __future__ import annotations

import json
import ipaddress
import os
import re
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from . import config as config_mod
from .store import Store

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"

JOB_RE = re.compile(r"^/api/jobs/(\d+)$")
JOB_ACTION_RE = re.compile(r"^/api/jobs/(\d+)/(retry|cancel)$")


def is_lan(addr: str) -> bool:
    """Private/LAN address check. Also trusts loopback."""
    try:
        ip = ipaddress.ip_address(addr)
    except ValueError:
        return False
    return ip.is_private or ip.is_loopback


class App:
    def __init__(self, cfg: dict[str, Any]):
        self.cfg = cfg
        self.store = Store(cfg["db"])
        self.agent_token = (cfg.get("agent_token") or "").strip()
        self.started_at = int(time.time())

    # -- authorisation helpers ------------------------------------------

    def _may_read(self, addr: str, bearer: str | None) -> bool:
        """Reads are open on the LAN, and to the agent token from anywhere."""
        if is_lan(addr):
            return True
        return bool(self.agent_token) and bearer == self.agent_token

    def _may_write(self, addr: str, bearer: str | None) -> bool:
        """Writes require a LAN address. The agent token is read-only."""
        return is_lan(addr)

    # -- job serialisation ----------------------------------------------

    @staticmethod
    def job_public(j: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": j["id"],
            "title": j["title"],
            "prompt": j["prompt"],
            "system": j["system"],
            "max_tokens": j["max_tokens"],
            "temperature": j["temperature"],
            "state": j["state"],
            "attempt": j["attempt"],
            "created_at": j["created_at"],
            "started_at": j["started_at"],
            "finished_at": j["finished_at"],
            "output": j["output"],
            "partial": j["partial"],
            "error": j["error"],
            "prompt_tokens": j["prompt_tokens"],
            "gen_tokens": j["gen_tokens"],
            "tok_per_sec": j["tok_per_sec"],
            "backend": j["backend"],
            "model": j["model"],
            # Agent jobs: kind tells the board which card shape to render.
            "kind": j.get("kind") or "prompt",
            "workdir": j.get("workdir") or "",
            "max_steps": j.get("max_steps") or 0,
            "steps": j.get("steps"),
            "diff": j.get("diff") or "",
            "scratch": j.get("scratch") or "",
            "depth": j.get("depth") or 0,
        }


class Handler(BaseHTTPRequestHandler):
    server_version = "ChillTown/0.1"
    app: App  # set by serve()

    # -- plumbing --------------------------------------------------------

    def log_message(self, format: str, *args: Any) -> None:
        # keep stdout quiet-ish but useful
        print(f"[api] {self.address_string()} {format % args}")

    def _send(
        self,
        status: int,
        body: Any = None,
        *,
        content_type: str = "application/json",
        raw: bytes | None = None,
    ) -> None:
        if raw is not None:
            data = raw
        elif body is None:
            data = b""
        else:
            data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if data:
            self.wfile.write(data)

    def _json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        try:
            obj = json.loads(raw)
            return obj if isinstance(obj, dict) else {}
        except json.JSONDecodeError:
            return {}

    def _bearer(self) -> str | None:
        h = self.headers.get("Authorization") or ""
        if h.lower().startswith("bearer "):
            return h[7:].strip()
        return None

    # -- routing ---------------------------------------------------------

    def do_GET(self) -> None:
        url = urlparse(self.path)
        path = url.path
        qs = parse_qs(url.query)

        if not path.startswith("/api/"):
            return self._serve_static(path)

        # reads: LAN always ok, agent token ok from anywhere
        if not self.app._may_read(self.address_string(), self._bearer()):
            return self._send(HTTPStatus.UNAUTHORIZED, {"error": "unauthorised"})

        if path == "/api/jobs":
            state = (qs.get("state") or [None])[0]
            since = qs.get("since")
            limit = int((qs.get("limit") or ["200"])[0])
            jobs = self.app.store.list_jobs(
                state=state,
                since=int(since[0]) if since and since[0].isdigit() else None,
                limit=min(limit, 1000),
            )
            return self._send(200, {"jobs": [self.app.job_public(j) for j in jobs]})

        if path == "/api/status":
            backend = self.app.cfg.get("backend", "llama")
            return self._send(
                200,
                {
                    "ok": True,
                    "counts": self.app.store.counts(),
                    "backend": backend,
                    "url": self.app.cfg.get("url"),
                    "model": self.app.cfg.get("model") or "(server default)",
                    "uptime_s": int(time.time()) - self.app.started_at,
                },
            )

        m = JOB_RE.match(path)
        if m:
            job = self.app.store.get_job(int(m.group(1)))
            if not job:
                return self._send(404, {"error": "not found"})
            return self._send(200, self.app.job_public(job))

        return self._send(404, {"error": "not found"})

    def do_POST(self) -> None:
        url = urlparse(self.path)
        path = url.path
        addr = self.address_string()
        bearer = self._bearer()

        if path == "/api/jobs":
            body = self._json_body()
            if not body.get("prompt"):
                return self._send(400, {"error": "prompt is required"})

            agent = bool(self.app.agent_token) and bearer == self.app.agent_token
            # LAN may create; the agent token may also create (that's the
            # "second opinion" path). Anything else needs a LAN address.
            if not (is_lan(addr) or agent):
                return self._send(
                    403, {"error": "job creation requires a LAN address or the agent token"}
                )

            max_tokens = int(body.get("max_tokens") or self.app.cfg.get("max_tokens", 8192))
            temperature = float(body.get("temperature", self.app.cfg.get("temperature", 0.7)))

            kind = str(body.get("kind") or "prompt").strip().lower()
            if kind not in ("prompt", "agent"):
                return self._send(400, {"error": "kind must be 'prompt' or 'agent'"})

            workdir = str(body.get("workdir") or "").strip()
            if kind == "agent":
                # An agent job with no directory has nowhere to work. Refuse at
                # the door rather than failing a minute later in the worker.
                if not workdir:
                    return self._send(400, {"error": "agent jobs require a workdir"})
                root = os.path.realpath(os.path.expanduser(workdir))
                if not os.path.isdir(root):
                    return self._send(400, {"error": f"workdir does not exist: {workdir}"})
                workdir = root

            job = self.app.store.create_job(
                prompt=str(body["prompt"]),
                title=str(body.get("title") or ""),
                system=str(body.get("system") or ""),
                max_tokens=max_tokens,
                temperature=temperature,
                kind=kind,
                workdir=workdir,
                max_steps=int(body.get("max_steps") or 12),
                depth=int(body.get("depth") or 0),
            )
            return self._send(201, self.app.job_public(job))

        m = JOB_ACTION_RE.match(path)
        if m:
            job_id, action = int(m.group(1)), m.group(2)
            if not self.app._may_write(addr, bearer):
                return self._send(403, {"error": "requires a LAN address"})
            if action == "retry":
                job = self.app.store.retry_job(job_id)
                if not job:
                    return self._send(409, {"error": "job is not retryable"})
                return self._send(200, self.app.job_public(job))
            if action == "cancel":
                ok = self.app.store.cancel_job(job_id)
                if not ok:
                    return self._send(409, {"error": "job is not cancellable"})
                return self._send(200, {"ok": True})
            return self._send(404, {"error": "unknown action"})

        return self._send(404, {"error": "not found"})

    def do_DELETE(self) -> None:
        m = JOB_RE.match(urlparse(self.path).path)
        if not m:
            return self._send(404, {"error": "not found"})
        if not self.app._may_write(self.address_string(), self._bearer()):
            return self._send(403, {"error": "requires a LAN address"})
        ok = self.app.store.delete_job(int(m.group(1)))
        if not ok:
            return self._send(404, {"error": "not found"})
        return self._send(200, {"ok": True})

    # -- static ----------------------------------------------------------

    def _serve_static(self, path: str) -> None:
        if path in ("/", ""):
            path = "/index.html"
        rel = path.lstrip("/")
        candidate = (STATIC_DIR / rel).resolve()
        if not str(candidate).startswith(str(STATIC_DIR.resolve())):
            return self._send(403, {"error": "forbidden"})
        if not candidate.is_file():
            return self._send(404, {"error": "not found"})
        ctype = {
            ".html": "text/html; charset=utf-8",
            ".js": "application/javascript; charset=utf-8",
            ".css": "text/css; charset=utf-8",
            ".svg": "image/svg+xml",
            ".ico": "image/x-icon",
            ".json": "application/json",
        }.get(candidate.suffix, "application/octet-stream")
        return self._send(200, raw=candidate.read_bytes(), content_type=ctype)


def serve(cfg: dict[str, Any], *, host: str | None = None, port: int | None = None) -> None:
    app = App(cfg)
    handler = type("BoundHandler", (Handler,), {"app": app})
    srv = ThreadingHTTPServer((host or cfg["bind"], port or int(cfg["port"])), handler)
    srv.daemon_threads = True
    print(f"[api] listening on http://{host or cfg['bind']}:{port or cfg['port']}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        app.store.close()
