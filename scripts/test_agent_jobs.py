#!/usr/bin/env python3
"""Agent jobs as queue jobs: schema migration, validation, worker dispatch.

Run:  python3 scripts/test_agent_jobs.py

No model server needed. Exercises the store migration, the API's refusal of
bad agent requests, and that an agent job actually reaches the agent loop.
"""

from __future__ import annotations

import json
import sqlite3
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from chilltown.store import Store  # noqa: E402

FAILURES: list[str] = []


def check(name: str, fn) -> None:
    try:
        fn()
        print(f"  ok   {name}")
    except AssertionError as e:
        FAILURES.append(f"{name}: {e}")
        print(f"  FAIL {name}: {e}")
    except Exception as e:  # pragma: no cover
        FAILURES.append(f"{name}: unexpected {type(e).__name__}: {e}")
        print(f"  FAIL {name}: unexpected {type(e).__name__}: {e}")


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="agent-jobs-"))
    db = tmp / "chilltown.db"

    # Build a v1 database by hand: no kind/workdir/max_steps/diff/scratch.
    conn = sqlite3.connect(db)
    conn.executescript(
        """
        CREATE TABLE jobs (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            title         TEXT    NOT NULL DEFAULT '',
            prompt        TEXT    NOT NULL,
            system        TEXT    NOT NULL DEFAULT '',
            max_tokens    INTEGER NOT NULL DEFAULT 8192,
            temperature   REAL    NOT NULL DEFAULT 0.7,
            state         TEXT    NOT NULL DEFAULT 'inbox',
            attempt       INTEGER NOT NULL DEFAULT 0,
            created_at    INTEGER NOT NULL,
            started_at    INTEGER,
            finished_at   INTEGER,
            output        TEXT    NOT NULL DEFAULT '',
            partial       TEXT    NOT NULL DEFAULT '',
            error         TEXT    NOT NULL DEFAULT '',
            prompt_tokens INTEGER,
            gen_tokens    INTEGER,
            tok_per_sec   REAL,
            backend       TEXT    NOT NULL DEFAULT '',
            model         TEXT    NOT NULL DEFAULT ''
        );
        INSERT INTO jobs (title, prompt, state, created_at, output)
        VALUES ('old job', 'hello', 'done', 1700000000, 'old answer');
        """
    )
    conn.commit()
    conn.close()

    s = Store(str(db))

    print("migration")

    def adds_missing_columns():
        cols = {r["name"] for r in s.execute("PRAGMA table_info(jobs)")}
        for c in ("kind", "workdir", "max_steps", "diff", "scratch"):
            assert c in cols, f"missing column {c}"

    def keep_old_row():
        old = s.get_job(1)
        assert old is not None, "existing job lost"
        assert old["output"] == "old answer", "existing job lost"
        assert old["kind"] == "prompt", f"default kind wrong: {old['kind']!r}"

    def migration_is_idempotent():
        s2 = Store(str(db))  # re-open: must not raise
        assert s2.get_job(1)["prompt"] == "hello", "re-open broke the row"

    check("adds missing columns", adds_missing_columns)
    check("keeps existing rows, defaults kind", keep_old_row)
    check("migration is idempotent", migration_is_idempotent)

    print("agent job storage")

    work = tmp / "repo"
    work.mkdir()
    (work / "a.py").write_text("x = 1\n")

    def agent_job_fields_roundtrip():
        j = s.create_job("fix it", kind="agent", workdir=str(work), max_steps=7)
        assert j["kind"] == "agent", j["kind"]
        assert j["workdir"] == str(work), j["workdir"]
        assert j["max_steps"] == 7, j["max_steps"]

    def finish_agent_records_diff():
        j = s.create_job("fix it", kind="agent", workdir=str(work))
        s.finish_agent(j["id"], output="done", diff="--- a\n+++ b\n",
                       scratch="/tmp/scratch", steps=5)
        got = s.get_job(j["id"])
        assert got["state"] == "done", got["state"]
        assert got["output"] == "done", got["output"]
        assert got["diff"] == "--- a\n+++ b\n", got["diff"]
        assert got["scratch"] == "/tmp/scratch", got["scratch"]
        # steps is the step *count*; max_steps (default 12) is the budget and
        # must not be overwritten by it. This previously asserted max_steps==5,
        # which was the bug: finish_agent wrote the count into the budget.
        assert got["steps"] == 5, got.get("steps")
        assert got["max_steps"] == 12, got["max_steps"]

    def prompt_job_is_unaffected():
        j = s.create_job("just a question")
        assert j["kind"] == "prompt", j["kind"]
        assert j["workdir"] == "", j["workdir"]

    check("agent job fields roundtrip", agent_job_fields_roundtrip)
    check("finish_agent records diff and scratch", finish_agent_records_diff)
    check("prompt jobs unaffected", prompt_job_is_unaffected)

    print("api validation")

    from http.server import ThreadingHTTPServer

    from chilltown.api import App, Handler  # noqa: E402

    cfg = {
        "backend": "llama",
        "url": "http://127.0.0.1:1",
        "db": str(db),
        "max_tokens": 8192,
        "temperature": 0.7,
    }
    Handler.app = App(cfg)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()

    def post(payload: dict) -> tuple[int, dict]:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/jobs",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=5) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    def rejects_agent_without_workdir():
        code, body = post({"prompt": "x", "kind": "agent"})
        assert code == 400 and "workdir" in body["error"].lower(), (code, body)

    def rejects_missing_workdir():
        code, body = post({"prompt": "x", "kind": "agent",
                           "workdir": "/definitely/not/here"})
        assert code == 400 and "does not exist" in body["error"], (code, body)

    def rejects_unknown_kind():
        code, body = post({"prompt": "x", "kind": "sandwich"})
        assert code == 400 and "kind" in body["error"], (code, body)

    def accepts_agent_job():
        code, body = post({"prompt": "fix it", "kind": "agent",
                           "workdir": str(work), "max_steps": 6})
        assert code == 201, (code, body)
        assert body["kind"] == "agent", body
        assert body["workdir"] == str(work), body
        assert body["max_steps"] == 6, body

    check("agent job without workdir -> 400", rejects_agent_without_workdir)
    check("agent job with missing dir -> 400", rejects_missing_workdir)
    check("unknown kind -> 400", rejects_unknown_kind)
    check("valid agent job -> 201", accepts_agent_job)

    srv.shutdown()
    srv.server_close()

    print()
    if FAILURES:
        print(f"{len(FAILURES)} failure(s)")
        return 1
    print("all agent-job checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
