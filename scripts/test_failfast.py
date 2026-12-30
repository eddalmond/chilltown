#!/usr/bin/env python3
"""Verify the fail-fast guards trip at the measured cliff, without a slow model.

Feeds the worker a fake stream that dribbles ~0.4 tok/s (what we measured at
ncmoe=1) and asserts the job lands in `failed` with a thrash message rather
than sitting in processing for five minutes.
"""
import sys, tempfile, time
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from chilltown.backends import Backend, StreamEvent
from chilltown.store import Store
from chilltown.worker import Worker

THRASH = 0.4  # tok/s, the measured cliff


class DribbleBackend(Backend):
    name = "fake"

    def stream_events(self, prompt, system="", max_tokens=8192, temperature=0.7):
        # 12 tokens at THRASH tok/s => ~30s; worker should cut it off early.
        for i in range(12):
            time.sleep(1.0 / THRASH)
            yield StreamEvent(text="x")
        yield StreamEvent(done=True)


class StallingBackend(Backend):
    name = "fake"

    def stream_events(self, prompt, system="", max_tokens=8192, temperature=0.7):
        for i in range(3):
            yield StreamEvent(text="y")
        # Simulate the socket going silent mid-stream: urllib raises
        # TimeoutError when a read exceeds read_timeout.
        raise TimeoutError("read timed out")


def run_case(name, backend, expect_msg, stall_timeout=2.0):
    db = tempfile.mktemp(suffix=".db")
    store = Store(db)
    job = store.create_job("test", title=name)
    w = Worker(
        store, backend,
        slow_min_tok_per_sec=0.6,
        slow_grace_tokens=4,
        stall_timeout_s=stall_timeout,
        first_token_timeout_s=99,
    )
    claimed = store.claim_next()
    w._run_job(claimed)
    j = store.get_job(job["id"])
    ok = j["state"] == "failed" and expect_msg in j["error"].lower()
    print(f"{'PASS' if ok else 'FAIL'} {name}: state={j['state']} error={j['error'][:110]}")
    store.close()
    return 0 if ok else 1


rc = 0
# Thrash case: tokens arrive every 2.5s at 0.4 tok/s, so the stall window must
# be wider than that or the stall guard trips first.
rc |= run_case("thrash guard", DribbleBackend(url="http://x"), "thrashing", stall_timeout=10.0)
rc |= run_case("stall guard", StallingBackend(url="http://x"), "stalled")
sys.exit(rc)
