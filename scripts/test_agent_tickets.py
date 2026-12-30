#!/usr/bin/env python3
"""create_ticket: the agent can queue jobs, but not generate them forever.

Run:  python3 scripts/test_agent_tickets.py

Spins up a real ChillTown API on a temp DB and has a fake agent call the tool.
Covers: ticket lands in the queue, kind/workdir propagate, budget enforced,
agent-spawning depth enforced, and the tool is absent when no API is set.
"""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from chilltown.agent import AgentError, Workspace, run_agent  # noqa: E402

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
    from http.server import ThreadingHTTPServer

    from chilltown.api import App, Handler  # noqa: E402
    from chilltown.store import Store  # noqa: E402

    tmp = Path(tempfile.mkdtemp(prefix="agent-tickets-"))
    db = tmp / "chilltown.db"
    work = tmp / "repo"
    work.mkdir()
    (work / "a.py").write_text("x = 1\n")

    Handler.app = App({"backend": "llama", "url": "http://127.0.0.1:1",
                       "db": str(db), "max_tokens": 8192, "temperature": 0.7})
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    api = f"http://127.0.0.1:{port}"
    store = Store(str(db))

    def fetch_jobs():
        with urllib.request.urlopen(api + "/api/jobs?limit=200", timeout=5) as r:
            return json.loads(r.read())["jobs"]

    print("create_ticket")

    # A scripted "model": first turn emits a tool call, second turn answers.
    def scripted_chat_factory(calls):
        state = {"i": 0}

        def chat(messages, tools=None, max_tokens=2048, temperature=0.2):
            i = state["i"]
            state["i"] += 1
            if i < len(calls):
                tool_name, args = calls[i]
                return {
                    "content": "",
                    "tool_calls": [{
                        "id": f"call_{i}",
                        "function": {"name": tool_name,
                                     "arguments": json.dumps(args)},
                    }],
                }
            return {"content": "all done", "tool_calls": []}

        return chat

    def ticket_lands_in_queue():
        before = len(fetch_jobs())
        res = run_agent(
            scripted_chat_factory([
                ("create_ticket", {"prompt": "Investigate the flaky test",
                                   "title": "Flaky test"}),
            ]),
            "look at this repo",
            working_dir=work,
            ticket_api=api,
        )
        jobs = fetch_jobs()
        assert len(jobs) == before + 1, f"expected +1 job, got {len(jobs)-before}"
        new = jobs[0]  # list_jobs is newest-first
        assert new["title"] == "Flaky test", new["title"]
        assert new["kind"] == "prompt", new["kind"]
        assert "create_ticket" in [c["tool"] for c in res["tool_calls"]]

    def agent_ticket_carries_workdir_and_depth():
        run_agent(
            scripted_chat_factory([
                ("create_ticket", {"prompt": "fix it", "title": "Child",
                                   "kind": "agent"}),
            ]),
            "spawn work",
            working_dir=work,
            ticket_api=api,
        )
        new = fetch_jobs()[0]  # newest-first
        assert new["kind"] == "agent", new["kind"]
        assert new["workdir"] == str(work.resolve()), new["workdir"]
        assert new["depth"] == 1, new["depth"]

    def budget_enforced():
        calls = [("create_ticket", {"prompt": f"t{i}", "title": f"T{i}"})
                 for i in range(5)]
        run_agent(
            scripted_chat_factory(calls),
            "spam tickets",
            working_dir=work,
            ticket_api=api,
            ticket_budget=2,
        )
        made = [j for j in fetch_jobs() if j["title"].startswith("T")]
        assert len(made) == 2, f"budget 2 but {len(made)} tickets created"

    def depth_enforced():
        # depth 1 already at the max -> no agent tickets allowed
        calls = [("create_ticket", {"prompt": "deep", "title": "Deep",
                                    "kind": "agent"})]
        run_agent(
            scripted_chat_factory(calls),
            "go deeper",
            working_dir=work,
            ticket_api=api,
            depth=1,
            max_depth=1,
        )
        assert not [j for j in fetch_jobs() if j["title"] == "Deep"], \
            "depth limit did not stop an agent spawn"

    def tool_absent_without_api():
        seen = {}

        def chat(messages, tools=None, max_tokens=2048, temperature=0.2):
            seen["names"] = [t["function"]["name"] for t in (tools or [])]
            return {"content": "done", "tool_calls": []}

        run_agent(chat, "hi", working_dir=work, ticket_api="")
        assert "create_ticket" not in seen["names"], seen["names"]
        assert "list_dir" in seen["names"], seen["names"]

    def rejects_empty_prompt():
        ws = Workspace(work, work, ticket_api=api)
        try:
            ws.create_ticket("")
        except AgentError as e:
            assert "empty" in str(e).lower(), str(e)
            return
        raise AssertionError("empty ticket prompt was accepted")

    def rejects_bad_kind():
        ws = Workspace(work, work, ticket_api=api)
        try:
            ws.create_ticket("x", kind="sandwich")
        except AgentError as e:
            assert "kind" in str(e).lower(), str(e)
            return
        raise AssertionError("bad kind accepted")

    check("ticket lands in the queue", ticket_lands_in_queue)
    check("agent ticket carries workdir and depth", agent_ticket_carries_workdir_and_depth)
    check("ticket budget enforced", budget_enforced)
    check("agent-spawn depth enforced", depth_enforced)
    check("tool absent when no API configured", tool_absent_without_api)
    check("empty prompt refused", rejects_empty_prompt)
    check("bad kind refused", rejects_bad_kind)

    srv.shutdown()
    srv.server_close()
    store.close()

    print()
    if FAILURES:
        print(f"{len(FAILURES)} failure(s)")
        return 1
    print("all ticket-tool checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
