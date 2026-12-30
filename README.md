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

## Roadmap

- [ ] Per-card priority ordering
- [ ] Multiple backends / models side by side
- [ ] Export a batch as JSON
- [ ] systemd user unit in `install.sh`

## Tests

```bash
python3 scripts/test_failfast.py   # thrash + stall guards
python3 scripts/test_auth.py       # LAN vs agent-token rules
python3 scripts/smoke_test.py      # end-to-end against a live server
```

## Licence

MIT
