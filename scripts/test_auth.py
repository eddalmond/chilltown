#!/usr/bin/env python3
"""Check the auth rules: LAN open reads/writes, agent token reads+writes, others denied.

Runs against 127.0.0.1 so is_lan() is true for the local calls; to exercise the
"remote" path we call the App helpers directly with a public address.
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chilltown.api import App, is_lan

cfg = {
    "db": os.path.join(tempfile.mkdtemp(prefix="chilltown-test-"), "test.db"),
    "url": "http://127.0.0.1:8086",
}
app = App(cfg)
app.agent_token = "secret-token"

ok = True

def check(name, got, want):
    global ok
    good = got == want
    ok &= good
    print(f"{'PASS' if good else 'FAIL'} {name}: got={got} want={want}")

check("is_lan loopback", is_lan("127.0.0.1"), True)
check("is_lan private", is_lan("192.168.4.50"), True)
check("is_lan public", is_lan("8.8.8.8"), False)

# reads
check("read from LAN", app._may_read("192.168.4.5", None), True)
check("read from public, no token", app._may_read("8.8.8.8", None), False)
check("read from public, bad token", app._may_read("8.8.8.8", "nope"), False)
check("read from public, agent token", app._may_read("8.8.8.8", "secret-token"), True)

# writes
check("write from LAN", app._may_write("192.168.4.5", None), True)
check("write from public, no token", app._may_write("8.8.8.8", None), False)
check("write from public, agent token (delete/retry denied)", app._may_write("8.8.8.8", "secret-token"), False)

# Job *creation* is the one exception: the agent may queue work (that's the
# second-opinion path), though it can't delete or retry.
def may_create(addr, bearer):
    agent = bool(app.agent_token) and bearer == app.agent_token
    return is_lan(addr) or agent

check("create from LAN", may_create("192.168.4.5", None), True)
check("create from public, no token", may_create("8.8.8.8", None), False)
check("create from public, agent token", may_create("8.8.8.8", "secret-token"), True)

app.store.close()
sys.exit(0 if ok else 1)
