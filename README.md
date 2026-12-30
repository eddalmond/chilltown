# ChillTown

**A batch question queue for slow local LLMs.**

You've got a model running locally that's good but not fast. Five minutes per answer.
That's useless in a chat box and completely fine in a queue.

ChillTown gives you a kanban board — Inbox, Processing, Done, Failed. Drop questions on
it, walk away, come back to answers. One worker, one model, one at a time.

The name is a nod to "Gas Town" — it's the slow, chilled-out cousin. The slowness is
the premise, not an apology.

## Why this exists

People without expensive GPUs can still run genuinely useful local models. They just
can't run them *conversationally*. A 35B MoE on an 8-CU integrated GPU gives a good
answer in five minutes. In a chat box that's a broken experience; as a batch job it's
exactly right.

Measured on a Ryzen 7 5825U (8c/16t) with the integrated RDNA2 iGPU and 30 GB RAM,
running Qwen4-35B-A3B at IQ3_XXS:

| config | generation |
|---|---|
| all expert layers on Vulkan | 0.98 tok/s |
| all expert layers on CPU | 2.92 tok/s |
| partial offload (`--n-cpu-moe 4`) | 8.82 tok/s |
| **partial offload (`--n-cpu-moe 2`)** | **8.99 tok/s** |
| `--n-cpu-moe 1` | 0.45 tok/s ← cliff |

Two cliffs, both silent — the server reports `/health` ok, 100% CPU, and 0.5 tok/s with
no error at all:

1. **Expert offload cliff.** Push too many MoE expert layers onto a small GPU and the
   allocation overshoots; everything degrades to host memory.
2. **Context cliff.** Doubling the server's context from `-c 8192` to `-c 16384` doubles
   the KV cache and hits the same wall.

A naive setup walks into cliff 2 on day one. That's what `chilltown probe` is for.

## Install

No dependencies beyond Python 3.9+ standard library. No pip install, no container.

```bash
git clone https://github.com/eddalmond/chilltown
cd chilltown
python3 -m chilltown.cli probe --write   # detect hardware, load-test, write config.yaml
python3 -m chilltown.cli run             # start the board on :8095
```

You need a model server already running. ChillTown talks to:

- **llama.cpp** (or anything OpenAI-compatible) — set `backend: llama`
- **Ollama** — set `backend: ollama`

```bash
# llama.cpp, with the settings that worked for us on the iGPU box
llama-server -m model.gguf -c 8192 --parallel 1 --n-cpu-moe 2 --gpu-layers 999 --jinja
```

> **`--parallel 1` is not optional.** llama.cpp defaults to 4 slots and `-c` applies
> **per slot**, so `-c 8192` silently reserves 4 x 8192 of KV cache. On a shared-memory
> iGPU that is enough to push the model off the cliff: our box dropped to 0.45 tok/s
> and eventually wedged mid-prompt (stuck at 64 of 393 tokens with a core pinned),
> with the next request — even three words — timing out. ChillTown runs one job at a
> time, so one slot is all it can ever use. If you set `-c`, set `--parallel 1` too.

## The probe

We can't tell you whether your machine is fast. `probe` loads the model and tells you
in about 30 seconds:

```
$ python3 -m chilltown.cli probe
ChillTown probe
  CPUs:  16
  RAM:   30.7 GB
  GPU:   {'vendor': 'amd'}

  backend: llama @ http://127.0.0.1:8086
  ✓ server is up

  load test (may take a minute)...
  response: '1 2 3 4 5 6 7 8'
  throughput: 8.93 tok/s (16 tokens in 1.7s)

  ✓ healthy throughput.
```

Under 0.6 tok/s and it tells you you've hit the thrash cliff, rather than pretending
everything is fine.

## Fail fast

ChillTown never auto-retries a job. A thrashing job just thrashes again.

Three guards trip and fail the job with a plain-English reason:

- **Slow start** — under `slow_min_tok_per_sec` (default 0.6) once a few tokens are in
- **Stall** — the stream goes quiet for `stall_timeout_s` (default 90s)
- **Read timeout** — the socket goes silent mid-stream

The error text says what to do:

> *model is thrashing (0.53 tok/s) — this usually means the model config doesn't fit
> your hardware. Re-run `chilltown probe` and use the suggested settings.*

That makes the worker a cliff detector: a job failing fast at 0.5 tok/s is reporting a
hardware problem, not a prompt problem.

Retry is always manual — the button on a failed card.

## The board

Static HTML/CSS/JS, no build step, no npm.

- Four columns: Inbox, Processing, Done, Failed
- The processing card **streams** its partial output live, so a five-minute wait
  doesn't look like a dead card
- Click a card for the full prompt and answer
- Drop a new question in the form at the bottom

Polls `/api/jobs` every 2 seconds.

## API

Plain JSON. Everything the board uses, plus an agent route.

```
GET    /api/jobs?state=&limit=
POST   /api/jobs            {title, prompt, system?, max_tokens?, temperature?}
GET    /api/jobs/<id>
POST   /api/jobs/<id>/retry
POST   /api/jobs/<id>/cancel
DELETE /api/jobs/<id>
GET    /api/status
```

### Auth

- **From your LAN/LAN-private addresses: no auth.** Matches how most homelabs work.
- **From anywhere else:** requires `Authorization: Bearer <agent_token>`.
  The agent token is scoped to **read** and **create** — it cannot delete, retry,
  or change config.
- That's the "second opinion" path: an agent can read a prompt and answer, then queue
  a follow-up question of its own. It can't wipe the board.

Set `agent_token` in `config.yaml` to enable remote access at all. Leave it empty and
only your LAN can reach the board.

## Config

`config.yaml`, in `~/.config/chilltown/`, `./config.yaml`, or via `$CHILLTOWN_CONFIG`:

```yaml
backend: llama
url: http://127.0.0.1:8086
model: ""
max_tokens: 8192
temperature: 0.7
bind: 0.0.0.0
port: 8095
db: ~/.local/share/chilltown/chilltown.db
agent_token: ""

first_token_timeout_s: 600
slow_min_tok_per_sec: 0.6
stall_timeout_s: 90
reaper_timeout_s: 3600
```

## Design notes

- **One Python process, one SQLite file, one static page.** No Redis, no Celery, no
  framework, no container.
- **Serial by construction.** A single worker claims jobs with an atomic UPDATE. The
  model server can only generate one thing at a time anyway; a queue is just a lock
  plus ordering.
- **The reaper** returns jobs stuck in Processing (worker died mid-job) back to Inbox
  after `reaper_timeout_s`, so a crash can't strand a card forever.
- **Thinking is off by default.** Qwen4 defaults to thinking-on which puts the whole
  answer in `reasoning_content` and leaves `content` empty. The backend sets
  `chat_template_kwargs.enable_thinking: false` unless asked otherwise.

## Agent mode

A queue job is one prompt in, one answer out. `chilltown agent` is the other
thing: the model gets tools and iterates until the task is done.

```bash
chilltown agent "the tests are failing — find out why and fix it" --dir ~/code/project
```

It is also a first-class job kind on the board. Pick **Agent — edit files** in
the form, give it a working directory, and it runs through the same queue, the
same worker and the same fail-fast guards as a question:

```bash
curl -X POST http://localhost:8095/api/jobs \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"fix the failing test","kind":"agent","workdir":"/path/to/repo"}'
```

While it works, the card shows the tool trace live (`list_dir` → `read_file` →
`run_shell` …), so you can see what it is doing rather than watching a spinner.
When it finishes the detail dialog carries a **Diff** block next to the summary.

The loop exposes six tools — `list_dir`, `read_file`, `search_files`,
`edit_file`, `write_file`, `run_shell` — and is bounded by `max_steps`
(default 12) and `max_tokens` per turn.

**It edits your directory in place.** There is no scratch copy and no undo:
what the model changes is what you get. Paths are still resolved and checked, so
`../../etc/passwd` is refused, and the tree is snapshotted before the first tool
call so the board can still show a unified diff — but that diff is a report, not
a gate. The safety net is git.

```
  [1] list_dir(.) -> maths.py test_maths.py
  [2] read_file(maths.py) -> 1|def average(nums):
  [5] run_shell(python -m unittest test_maths -v 2>&1) -> exit 1
  [6] write_file(maths.py) -> overwrote maths.py (85 bytes)
  [7] run_shell(python -m unittest test_maths -v 2>&1) -> exit 0

--- diff ---
--- a/maths.py
+++ b/maths.py
@@ -1,2 +1,4 @@
 def average(nums):
-    return sum(nums) / len(nums)
+    if not nums:
+        return 0
+    return sum(nums) / len(nums)
```

That was a real run on the 30 GB box: 8 steps, ~68 s, tests genuinely failed
before and genuinely passed after.

Two honest caveats:

- **`run_shell` is not a sandbox.** It runs with the working directory as cwd and
  a timeout, but it can reach the network and the wider filesystem. Treat a job's
  shell access as "the model may run commands as this user".
- **Writes are real and irreversible.** There is no scratch copy any more, so a
  bad edit is on your disk. Commit before you run an agent job.
- **Context is the wall.** The loop carries file contents and tool output in the
  prompt, so one or two medium files is the realistic ceiling. That is a property
  of the hardware below, not of the loop.

### Context size and why it is the wall

On this box the limit is the shared GPU aperture (GTT), not free RAM. Measured at
41 layers, 23 KV heads, 256 head dim:

**~943 KB of KV cache per token** (f16, K + V).

Weights in GTT measure **8.00 GB at `--n-cpu-moe 2`** and **3.78 GB at
`--n-cpu-moe 4`** — moving two MoE layers to CPU buys 4.22 GB of aperture:

| context | KV | ncmoe=2 (8.00 GB weights) | ncmoe=4 (3.78 GB weights) |
|---------|----|---------------------------|---------------------------|
| 8192    | 7.37 GB | fits (margin +8.6 GB) | fits |
| 12288   | 11.05 GB | fits (margin +4.9 GB) | **fits (margin +9.2 GB)** |
| 16384   | 14.73 GB | fits (margin +1.3 GB) | fits (margin +5.5 GB) |

So the ceiling is higher than the thrash we hit. The crash we saw at `-c 16384`
was with the 4-default-slots bug still in place — that was 4 × 16384, not 16384.
With `--parallel 1`, **12288 at ncmoe=4 is measured working**:

- **9.20 tok/s** generation (vs 8.99 at the old 8192 / ncmoe=2)
- a **6035-token prompt** processed in 54 s at 112 tok/s — no wedge
- GTT 14.83 of 24 GB, **12.3 GB RAM still available**
- agent mode, 8 steps, same correct fix

Free RAM is not the constraint. KV cache lives in the aperture alongside the
weights, so having 12 GB RAM free buys no context unless a MoE layer is moved off
the GPU to make room for it.

## Roadmap

- [ ] Per-card priority ordering
- [ ] Multiple backends / models side by side
- [ ] Export a batch as JSON
- [ ] systemd user unit in `install.sh`
- [x] Agent mode (tool-calling loop, edits in place + diff)

## Tests

```bash
python3 scripts/test_failfast.py   # thrash + stall guards
python3 scripts/test_auth.py       # LAN vs agent-token rules
python3 scripts/smoke_test.py      # end-to-end against a live server
```

## Licence

MIT
