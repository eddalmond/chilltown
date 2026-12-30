"""Serial worker loop.

One job at a time, streaming partial output to the DB, with fail-fast guards
for the thrash signature we measured on slow hardware:

  * no first token within `first_token_timeout_s`
  * observed throughput below `slow_min_tok_per_sec`
  * stream goes quiet for `stall_timeout_s` after tokens have started

A thrashing job doesn't get retried — the problem is the config, not the prompt,
so it fails with a plain-English explanation and the user re-runs `probe`.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

from .backends import Backend, BackendError
from .store import Store

# Defaults chosen from measurements on a 30 GB / RDNA2 8-CU box: healthy configs
# ran 5-9 tok/s, the thrash cliff measured 0.45-0.98 tok/s.
DEFAULTS = {
    "first_token_timeout_s": 120.0,
    "slow_min_tok_per_sec": 0.6,
    "slow_grace_tokens": 8,      # let a short sample settle before judging
    "stall_timeout_s": 90.0,
    "reaper_timeout_s": 3600,    # requeue a job stuck in processing this long
    "poll_interval_s": 1.0,
}


class Worker:
    def __init__(
        self,
        store: Store,
        backend: Backend,
        *,
        first_token_timeout_s: float = DEFAULTS["first_token_timeout_s"],
        slow_min_tok_per_sec: float = DEFAULTS["slow_min_tok_per_sec"],
        slow_grace_tokens: int = DEFAULTS["slow_grace_tokens"],
        stall_timeout_s: float = DEFAULTS["stall_timeout_s"],
        reaper_timeout_s: int = DEFAULTS["reaper_timeout_s"],
        poll_interval_s: float = DEFAULTS["poll_interval_s"],
        ticket_api: str = "",
        ticket_max_depth: int = 1,
        ticket_budget: int = 3,
        context_tokens: int = 0,
    ):
        self.store = store
        self.backend = backend
        self.first_token_timeout_s = first_token_timeout_s
        self.slow_min_tok_per_sec = slow_min_tok_per_sec
        self.slow_grace_tokens = slow_grace_tokens
        self.stall_timeout_s = stall_timeout_s
        self.reaper_timeout_s = reaper_timeout_s
        self.poll_interval_s = poll_interval_s
        # Empty ticket_api disables the create_ticket tool entirely.
        self.ticket_api = ticket_api
        self.ticket_max_depth = ticket_max_depth
        self.ticket_budget = ticket_budget
        # Server context window; the agent warns the model before hitting it.
        self.context_tokens = context_tokens

        self._stop = threading.Event()
        self.current_job_id: int | None = None

    # -- lifecycle -------------------------------------------------------

    def stop(self) -> None:
        self._stop.set()

    def run_forever(self) -> None:
        """Block, dispatching jobs until stop() is called."""
        last_reap = 0.0
        while not self._stop.is_set():
            now = time.time()
            if now - last_reap > 30:
                try:
                    self.store.reap_stuck(self.reaper_timeout_s)
                except Exception:
                    pass
                last_reap = now

            job = self.store.claim_next()
            if not job:
                self._stop.wait(self.poll_interval_s)
                continue

            self.current_job_id = job["id"]
            try:
                self._run_job(job)
            finally:
                self.current_job_id = None

    # -- job execution ---------------------------------------------------

    def _run_agent_job(self, job: dict) -> None:
        """Run an agent job: tool-calling loop against a scratch copy of workdir.

        The same fail-fast philosophy applies, but the thresholds differ from a
        single streaming completion: an agent job makes several turns, each of
        which pays a prompt-processing cost, so a slow turn is not by itself a
        stall. We still, however, bound the whole job and surface failures with
        the same plain-English messages.

        Partial output is the tool trace, so the board shows what the model is
        doing while it works.
        """
        from . import agent as agent_mod

        job_id = job["id"]
        started = time.time()
        workdir = (job.get("workdir") or "").strip()
        trace: list[str] = []

        if not workdir:
            self.store.fail_job(job_id, "agent job has no workdir set")
            return
        if not Path(workdir).is_dir():
            self.store.fail_job(job_id, f"workdir does not exist: {workdir}")
            return

        def on_step(step: int, name: str, tool_args: dict, result: str) -> None:
            shown = tool_args.get("path") or tool_args.get("command") or ""
            head = "; ".join(
                f"{k}={v!r}" for k, v in (tool_args or {}).items() if k in ("path", "command")
            )
            trace.append(f"[{step}] {name}({head or shown})")

            # A tool error is useful to the model but must be visible to a human
            # too: it's the difference between "looking for a file" and "stuck".
            if isinstance(result, str) and result.startswith("error:"):
                trace.append(f"      {result[:160]}")
            elif isinstance(result, str):
                first = result.splitlines()[0][:120] if result else ""
                if first:
                    trace.append(f"      {first}")
            self.store.set_partial(job_id, "\n".join(trace[-40:]), step)

        try:
            res = agent_mod.run_agent(
                self.backend.chat,
                job["prompt"],
                working_dir=workdir,
                system=job.get("system") or "",
                max_steps=int(job.get("max_steps") or 12),
                max_tokens=int(job.get("max_tokens") or 2048),
                temperature=float(job.get("temperature") or 0.2),
                on_step=on_step,
                ticket_api=self.ticket_api,
                depth=int(job.get("depth") or 0),
                max_depth=self.ticket_max_depth,
                ticket_budget=self.ticket_budget,
                context_tokens=self.context_tokens,
            )
        except agent_mod.AgentError as e:
            self.store.fail_job(job_id, f"agent failed: {e}")
            return
        except BackendError as e:
            self.store.fail_job(job_id, str(e))
            return
        except TimeoutError:
            self.store.fail_job(
                job_id,
                f"agent turn timed out (no data for {self.backend.read_timeout:.0f}s)",
            )
            return
        except Exception as e:  # pragma: no cover - defensive
            self.store.fail_job(job_id, f"unexpected error: {type(e).__name__}: {e}")
            return

        if self._stop.is_set():
            # Leave it done: the scratch tree and diff are still valid work.
            pass

        # A run that never edited anything is not a success. It used to be
        # recorded as 'done' with an empty diff and a summary that read like
        # advice ("shall I proceed?"), which looks like work landed when none
        # did. Say so plainly instead.
        if not res["diff"].strip() and not (
            {"write_file", "edit_file"}
            & {c.get("tool") for c in (res.get("tool_calls") or [])}
        ):
            self.store.fail_agent(
                job_id,
                "no files were changed: the agent never called write_file "
                f"(output: {(res['output'] or '').strip()[:160]!r})",
                scratch=res["scratch"],
                steps=res["steps"],
                prompt_tokens=res.get("prompt_tokens") or None,
            )
            return

        self.store.finish_agent(
            job_id,
            output=res["output"] or "(no summary)",
            diff=res["diff"],
            scratch=res["scratch"],
            steps=res["steps"],
            prompt_tokens=res.get("prompt_tokens") or None,
            tok_per_sec=None,
            backend=self.backend.name,
            model=self.backend.model,
        )

    def _run_job(self, job: dict) -> None:
        if (job.get("kind") or "prompt") == "agent":
            self._run_agent_job(job)
            return
        job_id = job["id"]
        started = time.time()
        first_token_at: float | None = None
        last_token_at = started
        gen_tokens = 0
        parts: list[str] = []
        prompt_tokens: int | None = None
        gen_reported: int | None = None

        try:
            stream = self.backend.stream_events(
                prompt=job["prompt"],
                system=job["system"],
                max_tokens=job["max_tokens"],
                temperature=job["temperature"],
            )

            for ev in stream:
                if self._stop.is_set():
                    self.store.fail_job(job_id, "cancelled by user")
                    return

                if ev.error:
                    raise BackendError(ev.error)

                now = time.time()

                # Fail-fast: no first token in time. Checked on every event
                # (including empty keep-alives) so a silent stream still trips.
                if first_token_at is None and now - started > self.first_token_timeout_s:
                    raise SlowJob(
                        f"no token after {self.first_token_timeout_s:.0f}s — "
                        f"the model is not responding"
                    )

                # Fail-fast: stream went quiet after tokens started.
                if first_token_at is not None and now - last_token_at > self.stall_timeout_s:
                    raise SlowJob(f"stream stalled for {self.stall_timeout_s:.0f}s")

                if ev.text:
                    if first_token_at is None:
                        first_token_at = now
                    last_token_at = now
                    gen_tokens += 1
                    parts.append(ev.text)

                    # Fail-fast: throughput below the floor once we have a sample.
                    if gen_tokens >= self.slow_grace_tokens and first_token_at:
                        elapsed = max(now - first_token_at, 1e-6)
                        tps = gen_tokens / elapsed
                        if tps < self.slow_min_tok_per_sec:
                            raise SlowJob(
                                f"model is thrashing ({tps:.2f} tok/s) — this usually "
                                f"means the model config doesn't fit your hardware. "
                                f"Re-run `chilltown probe` and use the suggested settings."
                            )

                    # Persist partial output for the board (throttled to ~2/sec).
                    if gen_tokens <= 3 or gen_tokens % 5 == 0:
                        self.store.set_partial(job_id, "".join(parts), gen_tokens)

                if ev.prompt_tokens is not None:
                    prompt_tokens = ev.prompt_tokens
                if ev.gen_tokens is not None:
                    gen_reported = ev.gen_tokens

                if ev.done:
                    break

            output = "".join(parts)
            elapsed = max(time.time() - (first_token_at or started), 1e-6)
            tps = (gen_reported or gen_tokens) / elapsed if gen_tokens else None

            if not output.strip():
                self.store.fail_job(
                    job_id, "model returned an empty response", keep_partial=False
                )
                return

            self.store.finish_job(
                job_id,
                output=output,
                prompt_tokens=prompt_tokens,
                gen_tokens=gen_reported or gen_tokens,
                tok_per_sec=round(tps, 2) if tps else None,
                backend=self.backend.name,
                model=self.backend.model,
            )

        except SlowJob as e:
            self.store.fail_job(job_id, str(e))
        except BackendError as e:
            self.store.fail_job(job_id, str(e))
        except TimeoutError:
            # The socket went quiet for `read_timeout` seconds mid-stream.
            self.store.fail_job(
                job_id,
                f"stream stalled (no data for {self.backend.read_timeout:.0f}s) — "
                f"the model may be thrashing. Re-run `chilltown probe`.",
            )
        except Exception as e:  # pragma: no cover - defensive
            self.store.fail_job(job_id, f"unexpected error: {type(e).__name__}: {e}")


class SlowJob(Exception):
    """Raised internally when the fail-fast guards trip."""
