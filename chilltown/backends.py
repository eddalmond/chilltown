"""Backends for ChillTown.

v1 speaks two protocols:

* ``llama``   — llama.cpp's OpenAI-compatible /v1/chat/completions (also works for
                vLLM, LM Studio, and most local servers).
* ``ollama``  — Ollama's own /api/chat, used when the OpenAI route isn't available.

Both backends stream so the worker can show partial output on the board.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Iterator


class BackendError(RuntimeError):
    """Any backend-side failure: connection, HTTP status, malformed stream."""


@dataclass
class StreamEvent:
    """One streamed token (or the final usage/timing block)."""

    text: str = ""
    prompt_tokens: int | None = None
    gen_tokens: int | None = None
    done: bool = False
    error: str = ""


class Backend:
    """Base class. Subclasses implement `stream_events`."""

    name = "base"

    def __init__(self, url: str, model: str = "", timeout: float = 600.0,
                 extra: dict | None = None, read_timeout: float = 90.0):
        self.url = url.rstrip("/")
        self.model = model
        self.timeout = timeout
        # Per-read socket timeout. The worker's stall guard can only fire when
        # an event arrives, so a connection that goes silent mid-stream must
        # raise here instead of blocking forever.
        self.read_timeout = read_timeout
        self.extra = extra or {}

    # -- helpers ---------------------------------------------------------

    @staticmethod
    def _request(url: str, payload: dict, timeout: float) -> urllib.request.Request:
        body = json.dumps(payload).encode()
        return urllib.request.Request(
            url,
            data=body,
            headers={
                "Content-Type": "application/json",
                "Accept": "text/event-stream",
            },
            method="POST",
        )

    ready = False

    def probe_ready(self) -> bool:
        """Return True if the server answers a health check."""
        try:
            with urllib.request.urlopen(
                self.url + "/health", timeout=5
            ) as resp:
                self.ready = resp.status == 200
                return self.ready
        except urllib.error.URLError:
            return False
        except Exception:
            return False

    # -- interface -------------------------------------------------------

    def stream_events(
        self,
        prompt: str,
        system: str = "",
        max_tokens: int = 8192,
        temperature: float = 0.7,
    ) -> Iterator[StreamEvent]:
        raise NotImplementedError

    def chat(self, messages: list[dict], tools: list[dict] | None = None,
             max_tokens: int = 2048, temperature: float = 0.2) -> dict:
        """One non-streaming turn, for agent mode.

        Returns an OpenAI-shaped assistant message dict, with `_prompt_tokens`
        set so the caller can track context growth.
        """
        raise NotImplementedError


class LlamaBackend(Backend):
    """llama.cpp / any OpenAI-compatible server."""

    name = "llama"

    def stream_events(self, prompt: str, system: str = "", max_tokens: int = 8192,
                      temperature: float = 0.7) -> Iterator[StreamEvent]:

        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        payload = {
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if self.model:
            payload["model"] = self.model
        # Qwen4 defaults to thinking-on, which puts the whole answer in
        # `reasoning_content` and leaves `content` empty. Disable it unless the
        # job explicitly asks for reasoning.
        if not self.extra.get("reasoning"):
            payload.setdefault("chat_template_kwargs", {})["enable_thinking"] = False
        payload.update(self.extra)

        req = self._request(self.url + "/v1/chat/completions", payload, self.timeout)

        try:
            resp = urllib.request.urlopen(req, timeout=self.read_timeout)
        except urllib.error.HTTPError as e:
            detail = ""
            try:
                detail = e.read().decode("utf-8", "replace")[:500]
            except Exception:
                pass
            raise BackendError(f"HTTP {e.code} from {self.name}: {detail}") from e
        except urllib.error.URLError as e:
            raise BackendError(f"cannot reach {self.name} at {self.url}: {e}") from e

        with resp:
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line:
                    continue
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    yield StreamEvent(done=True)
                    return
                try:
                    obj = json.loads(data)
                except json.JSONDecodeError:
                    continue

                # llama.cpp emits a usage block on the last chunk (with
                # stream_options.include_usage), and timings on the last chunk.
                usage = obj.get("usage")
                choices = obj.get("choices") or []
                text = ""
                if choices:
                    delta = choices[0].get("delta") or {}
                    text = delta.get("content") or ""
                    # Reasoning arrives in `reasoning_content`; we only want the
                    # visible answer, so nothing extra to collect here.
                ev = StreamEvent(text=text)
                if usage:
                    ev.prompt_tokens = usage.get("prompt_tokens")
                    ev.gen_tokens = usage.get("completion_tokens")
                if text or usage:
                    yield ev
            # Some servers just close the stream.
            yield StreamEvent(done=True)

    def chat(self, messages: list[dict], tools: list[dict] | None = None,
             max_tokens: int = 2048, temperature: float = 0.2) -> dict:
        payload: dict = {
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": False,
        }
        if tools:
            payload["tools"] = tools
        if self.model:
            payload["model"] = self.model
        if not self.extra.get("reasoning"):
            payload.setdefault("chat_template_kwargs", {})["enable_thinking"] = False
        payload.update(self.extra)

        body = json.dumps(payload).encode()
        req = urllib.request.Request(
            self.url + "/v1/chat/completions",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                obj = json.loads(resp.read().decode("utf-8", "replace"))
        except urllib.error.HTTPError as e:
            detail = ""
            try:
                detail = e.read().decode("utf-8", "replace")[:500]
            except Exception:
                pass
            raise BackendError(f"HTTP {e.code} from {self.name}: {detail}") from e
        except urllib.error.URLError as e:
            raise BackendError(f"cannot reach {self.name} at {self.url}: {e}") from e

        choices = obj.get("choices") or []
        if not choices:
            raise BackendError(f"{self.name} returned no choices: {json.dumps(obj)[:300]}")
        msg = choices[0].get("message") or {}
        usage = obj.get("usage") or {}
        msg["_prompt_tokens"] = usage.get("prompt_tokens")
        msg.setdefault("content", "")
        return msg


class OllamaBackend(Backend):
    """Ollama's native /api/chat streaming endpoint."""

    name = "ollama"

    def stream_events(self, prompt: str, system: str = "", max_tokens: int = 8192,
                      temperature: float = 0.7) -> Iterator[StreamEvent]:

        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        payload = {
            "model": self.model or "gemma4:e4b-it-q4_K_M",
            "messages": messages,
            "stream": True,
            "options": {
                "num_predict": max_tokens,
                "temperature": temperature,
            },
        }
        payload.update(self.extra)

        req = self._request(self.url + "/api/chat", payload, self.timeout)

        try:
            resp = urllib.request.urlopen(req, timeout=self.read_timeout)
        except urllib.error.HTTPError as e:
            detail = ""
            try:
                detail = e.read().decode("utf-8", "replace")[:500]
            except Exception:
                pass
            raise BackendError(f"HTTP {e.code} from {self.name}: {detail}") from e
        except urllib.error.URLError as e:
            raise BackendError(f"cannot reach {self.name} at {self.url}: {e}") from e

        with resp:
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if obj.get("error"):
                    raise BackendError(f"ollama: {obj['error']}")
                msg = obj.get("message") or {}
                text = msg.get("content") or ""
                ev = StreamEvent(text=text)
                if obj.get("done"):
                    ev.done = True
                    ev.prompt_tokens = obj.get("prompt_eval_count")
                    ev.gen_tokens = obj.get("eval_count")
                if text or ev.done:
                    yield ev
                if obj.get("done"):
                    return
            yield StreamEvent(done=True)

    def chat(self, messages: list[dict], tools: list[dict] | None = None,
             max_tokens: int = 2048, temperature: float = 0.2) -> dict:
        # Ollama's native API accepts OpenAI-shaped `messages` and `tools`, but
        # omits tool_call ids; synthesise one so the agent loop stays uniform.
        payload: dict = {
            "model": self.model or "gemma4:e4b-it-q4_K_M",
            "messages": messages,
            "stream": False,
            "options": {"num_predict": max_tokens, "temperature": temperature},
        }
        if tools:
            payload["tools"] = tools
        payload.update(self.extra)

        body = json.dumps(payload).encode()
        req = urllib.request.Request(
            self.url + "/api/chat",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                obj = json.loads(resp.read().decode("utf-8", "replace"))
        except urllib.error.HTTPError as e:
            detail = ""
            try:
                detail = e.read().decode("utf-8", "replace")[:500]
            except Exception:
                pass
            raise BackendError(f"HTTP {e.code} from {self.name}: {detail}") from e
        except urllib.error.URLError as e:
            raise BackendError(f"cannot reach {self.name} at {self.url}: {e}") from e

        if obj.get("error"):
            raise BackendError(f"ollama: {obj['error']}")

        msg = obj.get("message") or {}
        for i, call in enumerate(msg.get("tool_calls") or []):
            call.setdefault("id", f"ollama_{i}")
        msg["_prompt_tokens"] = obj.get("prompt_eval_count")
        msg.setdefault("content", "")
        return msg


def make_backend(kind: str, url: str, model: str = "", timeout: float = 600.0,
                 extra: dict | None = None) -> Backend:
    k = (kind or "llama").lower()
    if k in ("llama", "llama.cpp", "llamacpp", "openai"):
        return LlamaBackend(url, model, timeout, extra)
    if k == "ollama":
        return OllamaBackend(url, model, timeout, extra)
    raise ValueError(f"unknown backend kind: {kind!r}")
