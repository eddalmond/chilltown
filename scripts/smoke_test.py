#!/usr/bin/env python3
"""Smoke test for ChillTown: create a job, poll until done, print the result."""
import json, sys, time, urllib.request

BASE = "http://127.0.0.1:8095/api"


def call(path, method="GET", body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(
        BASE + path, data=data, method=method,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.loads(r.read() or b"{}")


job = call("/jobs", "POST", {
    "title": "smoke test",
    "prompt": "In one sentence, what is a crochet increase?",
    "max_tokens": 60,
})
print("created job", job["id"], "state", job["state"])

seen_partial = 0
for i in range(90):
    j = call(f"/jobs/{job['id']}")
    if j["state"] == "processing" and j.get("partial"):
        seen_partial = max(seen_partial, len(j["partial"]))
    if j["state"] in ("done", "failed"):
        print("state:", j["state"])
        print("tokens:", j.get("gen_tokens"), "tok/s:", j.get("tok_per_sec"))
        print("output:", (j.get("output") or j.get("error") or "")[:400])
        print("partial bytes observed during run:", seen_partial)
        sys.exit(0 if j["state"] == "done" else 1)
    time.sleep(2)

print("TIMEOUT waiting for job")
sys.exit(2)
