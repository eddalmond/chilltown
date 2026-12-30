"""Agent mode: a tool-calling loop over a working directory.

M1 ChillTown is a *question* queue: one prompt in, one text answer out, no side
effects. Agent mode is the other thing: the model reads and edits files, runs
commands, and iterates until the task is done.

The loop is deliberately boring and deliberately bounded:

  * Tools are restricted to a single working directory. Paths are resolved and
    checked, so ``../../etc/passwd`` is refused rather than clamped.
  * Writes go straight into the working directory -- what the model changes is
    what you get. There is no scratch copy and no undo. The tree is
    snapshotted before the first tool call so the board can still show a
    unified diff, but that diff is a report, not a gate: the files really did
    change. Use git (or your own backup) as the safety net.
  * ``run_shell`` runs with the working directory as cwd and a hard timeout. It
    is not a sandbox -- it can reach the network and the wider filesystem. Treat
    a job's shell access as "the model may run commands as this user".
  * Step and token budgets are hard stops, not guidelines. The failure mode we
    actually measured on a 30 GB box was context exhaustion at 4-6k tokens, so
    the loop also watches prompt size and stops before the wall.

The tool-call protocol is the OpenAI one (llama.cpp and Ollama both speak it),
which means this works against anything ChillTown already supports.
"""

from __future__ import annotations

import difflib
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

# --- tool definitions -------------------------------------------------------
# Kept in OpenAI function-calling shape. Descriptions matter more than they look:
# the model's tool choice is driven by these strings, and "path" being described
# as relative-to-the-working-directory is what stops it inventing absolute paths.

TOOL_SPECS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "create_ticket",
            "description": "Queue a new job for the user to look at later: a question to answer, or further work to do. Use this when you find something outside the task that needs attention, rather than doing it yourself.",
            "parameters": {
                "type": "object",
                "properties": {
                    "prompt": {
                        "type": "string",
                        "description": "What the ticket should ask for, written as an instruction.",
                    },
                    "title": {
                        "type": "string",
                        "description": "Short label for the board card. Optional.",
                    },
                    "kind": {
                        "type": "string",
                        "description": "'prompt' (a question, default) or 'agent' (work to do on a directory).",
                    },
                    "workdir": {
                        "type": "string",
                        "description": "For kind='agent' only: directory the work applies to. Defaults to this job's directory.",
                    },
                },
                "required": ["prompt"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_dir",
            "description": "List files and directories in a directory, relative to the working directory. Use this first to see what exists.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Directory path relative to the working directory. Use '.' for the root.",
                    }
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_files",
            "description": "Search file contents with a regex and return matching lines with numbers. Cheaper than reading whole files — use this first when looking for a specific thing.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {
                        "type": "string",
                        "description": "Regular expression to search for.",
                    },
                    "path": {
                        "type": "string",
                        "description": "Optional file or directory to search in, relative to the working directory. Defaults to the whole directory.",
                    },
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a text file, relative to the working directory. Returns numbered lines. Read in slices (start/limit) for large files — a whole 12KB file eats a big chunk of the context window.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "File path relative to the working directory.",
                    },
                    "max_lines": {
                        "type": "integer",
                        "description": "Maximum lines to return. Default 120. Pass a bigger number only if you really need more.",
                    },
                    "start_line": {
                        "type": "integer",
                        "description": "First line to return (1-based). Default 1.",
                    },
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or overwrite a file, relative to the working directory. Provide the complete file content, not a patch.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "File path relative to the working directory.",
                    },
                    "content": {
                        "type": "string",
                        "description": "Complete file content.",
                    },
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace one exact piece of text in a file. PREFER THIS over write_file for small changes: you only supply the old and new text, not the whole file. The old text must appear exactly once in the file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "File path relative to the working directory.",
                    },
                    "old": {
                        "type": "string",
                        "description": "The exact text to find. Must match once, including indentation.",
                    },
                    "new": {
                        "type": "string",
                        "description": "The text to replace it with.",
                    },
                },
                "required": ["path", "old", "new"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_shell",
            "description": "Run a shell command in the working directory and return its output. Use this to run tests and verify your work.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "Shell command to run.",
                    },
                    "timeout_s": {
                        "type": "integer",
                        "description": "Timeout in seconds. Default 120.",
                    },
                },
                "required": ["command"],
            },
        },
    },
]

DEFAULT_SYSTEM = (
    "You are a careful software engineer working in a repository. "
    "You have tools to list directories, read files, search contents, edit "
    "files, write files and run shell commands. "
    "All paths are relative to the working directory. "
    "Work step by step: inspect before editing, then verify your change by running "
    "tests or the code. "
    "To change a file, use edit_file with the exact text to replace -- do NOT "
    "retype a whole file with write_file unless you are creating a new file. "
    "Nobody is watching this run, so NOBODY CAN ANSWER A QUESTION: never ask for "
    "permission, never ask 'shall I proceed?', and never end your turn with a "
    "question. If the task asks you to fix something, make the edit before you "
    "finish. Do not spend your whole budget reading: once you know the fix, "
    "apply it. "
    "Only reply without a tool call when the change is already written and you "
    "have verified it. Then reply with a short summary and call no more tools. "
    "Never claim something works without having run it."
)


class AgentError(RuntimeError):
    """The loop could not continue (budget exhausted, bad tool call, etc.)."""


class Workspace:
    """A working directory the agent may edit in place, with confined paths.

    Edits land in the real directory -- not a scratch copy -- so the change is
    there to review and commit. git is the diff; `Workspace.diff()` is still
    available and still prints a unified diff, but it now has nothing to
    compare against unless a snapshot was taken. See `run_agent` for how the
    pre-run state is captured for the board.
    """

    # Default slice for read_file. The model commonly batches several reads in
    # one turn (4 x read_file was enough to hit 11.7k tokens and kill the run),
    # so the per-call slice has to be small enough that a normal batch fits.
    READ_FILE_DEFAULT_LINES = 120

    # Hard cap on the characters any single tool result may add to the
    # conversation. A 12 KB CSS read is a quarter of the whole window; better
    # to truncate with a pointer than to lose the run to a context overflow.
    MAX_TOOL_RESULT_CHARS = 8000

    def __init__(self, source: Path, scratch: Path | None = None, *,
                 ticket_api: str = "", depth: int = 0, max_depth: int = 1,
                 ticket_budget: int = 3):
        self.source = source.resolve()
        # Edits land in the real tree. `scratch` is kept as an optional second
        # root for the legacy snapshot-diff path; in normal use root == source.
        self.root = (scratch or source).resolve()
        self.tool_calls: list[dict[str, Any]] = []
        # Ticket creation: empty api_url means the tool is unavailable. Depth
        # limits how many agent-jobs-deep a job may spawn more agent jobs.
        self.ticket_api = ticket_api
        self.depth = depth
        self.max_depth = max_depth
        self.ticket_budget = ticket_budget
        self.tickets_created = 0

    # -- path handling ---------------------------------------------------

    def _cap(self, text: str) -> str:
        """Truncate an oversized tool result with a pointer to the rest.

        Returning 12 KB of CSS costs a quarter of a 12k window. Truncating
        with an explicit 'pass start_line=N' hint keeps the run alive and
        still tells the model how to see the rest.
        """
        if len(text) <= self.MAX_TOOL_RESULT_CHARS:
            return text
        cut = text[:self.MAX_TOOL_RESULT_CHARS]
        nl = cut.rfind("\n")
        if nl > self.MAX_TOOL_RESULT_CHARS // 2:
            cut = cut[:nl]
        dropped = text[len(cut):]
        return (cut + f"\n... (result truncated: {len(dropped)} more "
                       f"characters not shown; narrow the read with start_line/"
                       f"max_lines or use search_files)")

    def resolve(self, rel: str) -> Path:
        """Resolve a relative path inside the workspace, refusing escapes."""
        if not rel or not isinstance(rel, str):
            raise AgentError("path must be a non-empty string")
        rel = rel.strip()

        # Models commonly emit a leading slash or a tilde. Neither is meaningful
        # here, and both previously produced a literal '~' directory on this box.
        if rel.startswith("~"):
            raise AgentError(
                f"path {rel!r} starts with '~'; use a path relative to the working directory"
            )
        rel = rel.lstrip("/")

        target = (self.root / rel).resolve()
        if target != self.root and self.root not in target.parents:
            raise AgentError(f"path {rel!r} escapes the working directory")
        return target

    # -- tools -----------------------------------------------------------

    def list_dir(self, path: str = ".") -> str:
        d = self.resolve(path)
        if not d.exists():
            raise AgentError(f"no such directory: {path}")
        if not d.is_dir():
            raise AgentError(f"not a directory: {path}")
        entries = []
        for p in sorted(d.iterdir(), key=lambda x: (x.is_file(), x.name)):
            if p.name in (".git", "__pycache__", "node_modules", ".venv"):
                continue
            entries.append(p.name + ("/" if p.is_dir() else ""))
        if not entries:
            return "(empty)"
        return "\n".join(entries)

    def read_file(self, path: str, max_lines: int = 120, start_line: int = 1) -> str:
        p = self.resolve(path)
        if not p.exists():
            raise AgentError(f"no such file: {path}")
        if p.is_dir():
            raise AgentError(f"{path} is a directory, not a file")
        try:
            text = p.read_text(encoding="utf-8", errors="replace")
        except OSError as e:
            raise AgentError(f"cannot read {path}: {e}")
        lines = text.splitlines()
        start = max(1, int(start_line))
        shown = lines[start - 1:start - 1 + max_lines]
        out = "\n".join(f"{i + start}|{l}" for i, l in enumerate(shown))
        if len(lines) > start - 1 + max_lines:
            out += f"\n... ({len(lines) - (start - 1 + max_lines)} more lines; " \
                   f"pass start_line={start + max_lines} to continue)"
        return out or "(empty file)"

    def search_files(self, pattern: str, path: str = ".") -> str:
        """Regex search over file contents, returning numbered matching lines."""
        if not pattern:
            raise AgentError("pattern must not be empty")
        try:
            rx = re.compile(pattern)
        except re.error as e:
            raise AgentError(f"bad regex: {e}")

        target = self.resolve(path or ".")
        candidates = [target] if target.is_file() else []
        if target.is_dir():
            for dirpath, dirnames, filenames in os.walk(target):
                dirnames[:] = [d for d in dirnames if d not in (
                    ".git", "__pycache__", "node_modules", ".venv", "venv",
                    ".pytest_cache", ".mypy_cache", ".ruff_cache")]
                for fn in filenames:
                    candidates.append(Path(dirpath) / fn)

        hits: list[str] = []
        for f in sorted(candidates):
            try:
                text = f.read_text(encoding="utf-8", errors="replace")
            except (OSError, UnicodeError):
                continue
            rel = f.relative_to(self.root) if self.root in f.resolve().parents else f.name
            for i, line in enumerate(text.splitlines(), 1):
                if rx.search(line):
                    hits.append(f"{rel}:{i}: {line.strip()[:200]}")
                    if len(hits) >= 80:
                        hits.append("... (more matches; narrow the pattern)")
                        return "\n".join(hits)
        return "\n".join(hits) or "(no matches)"

    def write_file(self, path: str, content: str) -> str:
        p = self.resolve(path)
        existed = p.exists()
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")
        except OSError as e:
            raise AgentError(f"cannot write {path}: {e}")
        verb = "overwrote" if existed else "created"
        return f"{verb} {path} ({len(content)} bytes)"

    def edit_file(self, path: str, old: str, new: str) -> str:
        """Replace exactly one occurrence of `old` with `new`.

        Small surgical edits are the common case, and write_file forces the
        model to retype a whole 12 KB file to change three lines -- which it
        will not do before running out of context. One exact match only: an
        ambiguous match is refused rather than guessed at.
        """
        if not old:
            raise AgentError("old text must not be empty")
        p = self.resolve(path)
        if not p.exists():
            raise AgentError(f"no such file: {path}")
        try:
            text = p.read_text(encoding="utf-8")
        except OSError as e:
            raise AgentError(f"cannot read {path}: {e}")
        n = text.count(old)
        if n == 0:
            raise AgentError(
                f"the old text was not found in {path}. Whitespace and "
                f"indentation must match exactly -- read the file first."
            )
        if n > 1:
            raise AgentError(
                f"the old text appears {n} times in {path}; include more "
                f"surrounding lines so it matches exactly once."
            )
        try:
            p.write_text(text.replace(old, new, 1), encoding="utf-8")
        except OSError as e:
            raise AgentError(f"cannot write {path}: {e}")
        return f"edited {path} (replaced {len(old)} chars with {len(new)})"

    def run_shell(self, command: str, timeout_s: int = 120) -> str:
        timeout_s = max(1, min(int(timeout_s), 600))
        try:
            r = subprocess.run(
                command,
                shell=True,
                cwd=str(self.root),
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
        except subprocess.TimeoutExpired:
            raise AgentError(f"command timed out after {timeout_s}s")
        out = (r.stdout or "") + (("\n" + r.stderr) if r.stderr else "")
        out = out.strip()
        if len(out) > 4000:
            out = out[:4000] + "\n... (truncated)"
        return f"exit {r.returncode}\n{out}" if out else f"exit {r.returncode}"

    def create_ticket(self, prompt: str, title: str = "", kind: str = "prompt",
                      workdir: str = "") -> str:
        """Queue a ticket on the ChillTown API.

        The agent runs inside a worker, and the API it talks to is the same one
        that feeds that worker — so this is a self-feeding loop by design. The
        guard is a retry budget: `ticket_budget` tickets per job at most, and
        agent-kind tickets can only be created one level deep. Without that a
        model that decides "queue more work" is an infinite job generator.
        """
        if not self.ticket_api:
            raise AgentError(
                "ticket creation is not enabled for this job (no api_url configured)"
            )
        prompt = (prompt or "").strip()
        if not prompt:
            raise AgentError("ticket prompt must not be empty")
        kind = (kind or "prompt").strip().lower()
        if kind not in ("prompt", "agent"):
            raise AgentError("ticket kind must be 'prompt' or 'agent'")
        if kind == "prompt":
            # A question that triggers no work is harmless; don't spend budget.
            pass
        else:
            if self.depth >= self.max_depth:
                raise AgentError(
                    "ticket depth limit reached: an agent job can't spawn more agent jobs"
                )
        if self.tickets_created >= self.ticket_budget:
            raise AgentError(
                f"ticket budget exhausted ({self.ticket_budget} per job)"
            )

        payload: dict[str, Any] = {"prompt": prompt, "title": title or "", "kind": kind}
        if kind == "agent":
            payload["workdir"] = workdir or str(self.source)
            payload["depth"] = self.depth + 1
        data = json.dumps(payload).encode()
        req = urllib.request.Request(
            self.ticket_api.rstrip("/") + "/api/jobs",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                obj = json.loads(resp.read().decode("utf-8", "replace"))
        except urllib.error.HTTPError as e:
            detail = ""
            try:
                detail = e.read().decode("utf-8", "replace")[:200]
            except Exception:
                pass
            raise AgentError(f"ticket rejected (HTTP {e.code}): {detail}")
        except Exception as e:
            raise AgentError(f"could not reach the ticket API: {e}")

        self.tickets_created += 1
        return f"queued ticket #{obj.get('id')}: {obj.get('title', '')}"

    def dispatch(self, name: str, args: dict[str, Any]) -> str:
        if name == "create_ticket":
            return self.create_ticket(
                args.get("prompt", ""),
                args.get("title", ""),
                args.get("kind", "prompt"),
                args.get("workdir", ""),
            )
        if name == "list_dir":
            return self._cap(self.list_dir(args.get("path", ".")))
        if name == "search_files":
            return self._cap(self.search_files(args.get("pattern", ""),
                                               args.get("path", ".")))
        if name == "read_file":
            return self._cap(self.read_file(
                args.get("path", ""),
                int(args.get("max_lines") or self.READ_FILE_DEFAULT_LINES),
                int(args.get("start_line") or 1),
            ))
        if name == "write_file":
            return self.write_file(args.get("path", ""), args.get("content", ""))
        if name == "edit_file":
            return self.edit_file(args.get("path", ""), args.get("old", ""),
                                  args.get("new", ""))
        if name == "run_shell":
            return self.run_shell(args.get("command", ""), int(args.get("timeout_s") or 120))
        raise AgentError(f"unknown tool: {name}")

    # -- diff ------------------------------------------------------------

    def snapshot(self) -> dict[str, bytes]:
        """Remember file contents so a diff can be produced after editing.

        Edits now land in the real directory, so there is nothing on disk to
        compare against afterwards. Snapshot the tree first; only the files
        the agent can reach (same ignore list as `_files`) are kept, and the
        bytes are held in memory for one run, not written anywhere.
        """
        snap: dict[str, bytes] = {}
        for rel in self._files(self.root):
            p = self.root / rel
            try:
                if p.stat().st_size <= 2_000_000:
                    snap[rel] = p.read_bytes()
            except OSError:
                continue
        return snap

    def diff(self, before: dict[str, bytes] | None = None) -> str:
        """Unified diff of the working tree against a pre-run snapshot.

        With no snapshot (the legacy scratch path) falls back to comparing
        source against root, which is what this always did.
        """
        if before is None:
            before = self._snapshot_from(self.source)
        out: list[str] = []
        after = self.snapshot()
        for rel in sorted(set(before) | set(after)):
            a = (before.get(rel) or b"").decode("utf-8", "replace").splitlines(keepends=True)
            b = (after.get(rel) or b"").decode("utf-8", "replace").splitlines(keepends=True)
            if a == b:
                continue
            out.extend(
                difflib.unified_diff(
                    a, b,
                    fromfile=f"a/{rel}" if before.get(rel) is not None else "/dev/null",
                    tofile=f"b/{rel}" if after.get(rel) is not None else "/dev/null",
                )
            )
        return "".join(out)

    def _snapshot_from(self, root: Path) -> dict[str, bytes]:
        snap: dict[str, bytes] = {}
        for rel in self._files(root):
            p = root / rel
            try:
                if p.stat().st_size <= 2_000_000:
                    snap[rel] = p.read_bytes()
            except OSError:
                continue
        return snap

    @staticmethod
    def _files(root: Path) -> set[str]:
        """Files the agent might reasonably have edited.

        Shell calls leave droppings (pytest's .pytest_cache, __pycache__, venvs);
        showing those in the diff buries the change the human is reviewing.
        """
        ignore_dirs = {
            ".git", "__pycache__", "node_modules", ".venv", "venv",
            ".pytest_cache", ".mypy_cache", ".ruff_cache", ".tox",
        }
        ignore_files = {".DS_Store"}
        found: set[str] = set()
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d not in ignore_dirs]
            for fn in filenames:
                if fn in ignore_files:
                    continue
                found.add(str(Path(dirpath, fn).relative_to(root)))
        return found


def make_scratch(source: Path) -> Path:
    """Copy `source` to a temp dir. Returns the scratch root.

    DEPRECATED: agent jobs now edit their working directory in place, so this
    is no longer called by `run_agent`. Kept for callers that still want an
    isolated copy (and for the safety tests), but the scratch guarantee is
    gone -- a job's writes are real writes.
    """
    source = source.resolve()
    tmp = Path(tempfile.mkdtemp(prefix="chilltown-agent-"))
    scratch = tmp / "work"

    # If the source contains the scratch tree (workdir is /tmp, or any ancestor
    # of it) copytree would copy itself and recurse until the filesystem gives
    # up. Refuse rather than hang.
    if source == scratch or source in scratch.parents:
        shutil.rmtree(tmp, ignore_errors=True)
        raise AgentError(
            f"working directory {source} contains the scratch area; "
            f"use a subdirectory rather than /tmp or /"
        )

    shutil.copytree(
        source,
        scratch,
        ignore=shutil.ignore_patterns(
            ".git", "__pycache__", "node_modules", ".venv", "venv",
            ".pytest_cache", ".mypy_cache", ".ruff_cache",
            "chilltown-agent-*",
        ),
    )
    return scratch


def run_agent(
    chat,
    prompt: str,
    *,
    working_dir: str | Path,
    system: str = "",
    max_steps: int = 12,
    max_prompt_tokens: int = 4096,
    max_tokens: int = 2048,
    temperature: float = 0.2,
    on_step=None,
    ticket_api: str = "",
    depth: int = 0,
    max_depth: int = 1,
    ticket_budget: int = 3,
    context_tokens: int = 0,
) -> dict[str, Any]:
    """Run a tool-calling loop against `working_dir`, editing it in place.

    `chat` is a callable with the signature
        chat(messages, tools=..., max_tokens=..., temperature=...) -> dict
    returning an OpenAI-shaped assistant message, i.e.
        {"content": "...", "tool_calls": [{"id": ..., "function": {"name": ..., "arguments": "..."}}]}

    Writes go straight into the working directory. The tree is snapshotted
    before the first tool call and `diff` reports what changed, so the caller
    still gets a diff for the board -- but it is a report, not a sandbox: the
    files really did change.

    Returns a dict with: output, steps, diff, scratch, tool_calls, prompt_tokens.
    """
    source = Path(working_dir)
    if not source.is_dir():
        raise AgentError(f"working_dir is not a directory: {working_dir}")

    workspace = Workspace(
        source,
        ticket_api=ticket_api, depth=depth, max_depth=max_depth,
        ticket_budget=ticket_budget,
    )
    before = workspace.snapshot()
    # Only offer create_ticket when there is an API to create it on; a tool the
    # model can see but can't use is worse than one it never sees.
    tools = TOOL_SPECS if ticket_api else [t for t in TOOL_SPECS
                                           if t["function"]["name"] != "create_ticket"]
    messages: list[dict[str, Any]] = []
    if system or DEFAULT_SYSTEM:
        messages.append({"role": "system", "content": system or DEFAULT_SYSTEM})
    messages.append({"role": "user", "content": prompt})

    steps = 0
    tool_calls_made: list[dict[str, Any]] = []
    prompt_tokens_total = 0
    last_prompt_tokens = 0
    final_text = ""

    while steps < max_steps:
        steps += 1

        # Context guard. The measured wall on a 30 GB box is the server's
        # context size (12288 tokens now). A tool-heavy loop blows through it
        # by reading whole files, and llama.cpp then rejects the request with a
        # 400 that kills the job. Warn the model once we're close so it can
        # wrap up in its own words instead of dying mid-thought.
        if context_tokens and last_prompt_tokens > context_tokens * 0.75:
            warn = (
                f"Context is {last_prompt_tokens} of {context_tokens} tokens and "
                f"nearly full. Stop calling tools and reply now with what you "
                f"have done and what is left."
            )
            if not messages or messages[-1].get("content") != warn:
                messages.append({"role": "user", "content": warn})

        try:
            msg = chat(
                messages,
                tools=tools,
                max_tokens=max_tokens,
                temperature=temperature,
            )
        except TypeError:
            # Backend without tool support: fall back to plain chat.
            msg = chat(messages, max_tokens=max_tokens, temperature=temperature)

        prompt_tokens_total += (msg.get("_prompt_tokens") or 0)
        if msg.get("_prompt_tokens"):
            last_prompt_tokens = msg["_prompt_tokens"]
        calls = msg.get("tool_calls") or []
        content = (msg.get("content") or "").strip()

        if not calls:
            final_text = content
            break

        messages.append(
            {
                "role": "assistant",
                "content": content or None,
                "tool_calls": calls,
            }
        )

        for call in calls:
            fn = call.get("function") or {}
            name = fn.get("name", "")
            raw_args = fn.get("arguments") or "{}"
            try:
                args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            except json.JSONDecodeError:
                args = {}
                result = f"arguments were not valid JSON: {raw_args[:200]}"
            else:
                try:
                    result = workspace.dispatch(name, args if isinstance(args, dict) else {})
                except AgentError as e:
                    # Tool errors go back to the model, not up the stack: it can
                    # usually recover (wrong path, missing file) if it's told.
                    result = f"error: {e}"

            tool_calls_made.append({"step": steps, "tool": name, "args": args})
            if on_step:
                on_step(steps, name, args, result)

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.get("id") or f"call_{steps}",
                    "name": name,
                    "content": result,
                }
            )

        # Context guard: stop before the next turn would overflow the server.
        # The live prompt grows every step as tool results accumulate, so the
        # thing that matters is the *current* prompt size, not the running
        # total (a long loop legitimately accumulates a large total).
        #
        # Ceiling is the server's context window when known, else the legacy
        # per-step budget. When context_tokens is set we stop at ~90%: the
        # warning above fires at 75% and this is the hard backstop after it.
        # Breaking here skips the wrap-up turn, so ask for plain text first --
        # otherwise a cut-off run reports nothing at all.
        if context_tokens:
            if last_prompt_tokens > context_tokens * 0.9:
                try:
                    wrap = chat(
                        messages + [{
                            "role": "user",
                            "content": "Stop now and reply in plain text: what "
                                       "did you change, and what is left?",
                        }],
                        max_tokens=min(max_tokens, 512),
                        temperature=temperature,
                    )
                    final_text = (wrap.get("content") or "").strip() or final_text
                except Exception:
                    pass
                break
        elif prompt_tokens_total > max_prompt_tokens * max_steps // 4:
            break

    return {
        "output": final_text,
        "steps": steps,
        "diff": workspace.diff(before),
        "scratch": str(workspace.root),
        "tool_calls": tool_calls_made,
        "prompt_tokens": prompt_tokens_total,
        "messages": messages,
    }
