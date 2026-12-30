#!/usr/bin/env python3
"""Agent-mode safety tests: path confinement and the scratch-tree guarantee.

Run:  python3 scripts/test_agent_safety.py

These need no model and no server. They exercise the bounds that stop a job
from touching anything outside its working directory.
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from chilltown.agent import AgentError, Workspace, make_scratch  # noqa: E402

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
    src = Path(tempfile.mkdtemp(prefix="agent-src-"))
    (src / "keep.py").write_text("x = 1\n")
    (src / "sub").mkdir()
    (src / "sub" / "nested.txt").write_text("hello\n")
    outside = src.parent / "outside-secret.txt"
    outside.write_text("SECRET\n")

    ws = Workspace(src, make_scratch(src))

    print("path confinement")

    def refuses_parent_escape():
        try:
            ws.resolve("../outside-secret.txt")
        except AgentError:
            return
        raise AssertionError("allowed ../ escape")

    def refuses_absolute_escape():
        path = ws.resolve("/etc/passwd")
        assert ws.root in path.parents or path == ws.root, f"escaped: {path}"

    def refuses_tilde():
        try:
            ws.resolve("~/clawd/SOUL.md")
        except AgentError:
            return
        raise AssertionError("allowed ~ path")

    def allows_child():
        p = ws.resolve("sub/nested.txt")
        assert p.read_text() == "hello\n", "wrong file"

    def allows_dot():
        assert ws.resolve(".") == ws.root

    check("../ escape refused", refuses_parent_escape)
    check("absolute path clamped inside root", refuses_absolute_escape)
    check("~ path refused", refuses_tilde)
    check("normal child path allowed", allows_child)
    check("'.' is the root", allows_dot)

    print("scratch isolation")

    def original_untouched_after_write():
        ws.write_file("keep.py", "x = 2\n")
        assert (src / "keep.py").read_text() == "x = 1\n", "source file was modified"
        assert (ws.root / "keep.py").read_text() == "x = 2\n", "scratch not written"

    def diff_reports_change():
        d = ws.diff()
        assert "keep.py" in d, "diff missing changed file"
        assert "-x = 1" in d and "+x = 2" in d, f"diff wrong: {d!r}"

    def missing_file_is_a_tool_error():
        try:
            ws.read_file("nope.py")
        except AgentError as e:
            assert "no such file" in str(e).lower(), str(e)
            return
        raise AssertionError("read of missing file did not raise")

    def shell_runs_in_root():
        out = ws.run_shell("pwd")
        assert str(ws.root) in out, f"cwd wrong: {out!r}"

    def shell_timeout():
        try:
            ws.run_shell("sleep 5", timeout_s=1)
        except AgentError as e:
            assert "timed out" in str(e).lower(), str(e)
            return
        raise AssertionError("timeout not enforced")

    check("original file untouched by write", original_untouched_after_write)
    check("diff shows the change", diff_reports_change)
    check("missing file is a tool error", missing_file_is_a_tool_error)
    check("shell cwd is the scratch root", shell_runs_in_root)
    check("shell timeout enforced", shell_timeout)

    shutil.rmtree(src, ignore_errors=True)
    outside.unlink(missing_ok=True)

    print()
    if FAILURES:
        print(f"{len(FAILURES)} failure(s)")
        return 1
    print("all agent safety checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
