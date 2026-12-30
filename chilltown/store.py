"""SQLite storage for ChillTown.

One file, WAL mode, one table. The queue is serial by construction: a single
worker claims jobs with an atomic UPDATE, so no external lock is needed.

States: inbox -> processing -> done | failed
A job in `processing` whose started_at is older than the reaper timeout is
returned to `inbox` (the worker died mid-job). Failed jobs stay failed;
retry is always an explicit user action.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from typing import Any, Iterable

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    title         TEXT    NOT NULL DEFAULT '',
    prompt        TEXT    NOT NULL,
    system        TEXT    NOT NULL DEFAULT '',
    max_tokens    INTEGER NOT NULL DEFAULT 8192,
    temperature   REAL    NOT NULL DEFAULT 0.7,
    state         TEXT    NOT NULL DEFAULT 'inbox',
    attempt       INTEGER NOT NULL DEFAULT 0,
    created_at    INTEGER NOT NULL,
    started_at    INTEGER,
    finished_at   INTEGER,
    output        TEXT    NOT NULL DEFAULT '',
    partial       TEXT    NOT NULL DEFAULT '',
    error         TEXT    NOT NULL DEFAULT '',
    prompt_tokens INTEGER,
    gen_tokens    INTEGER,
    tok_per_sec   REAL,
    backend       TEXT    NOT NULL DEFAULT '',
    model         TEXT    NOT NULL DEFAULT '',
    kind          TEXT    NOT NULL DEFAULT 'prompt',
    workdir       TEXT    NOT NULL DEFAULT '',
    max_steps     INTEGER NOT NULL DEFAULT 12,
    steps         INTEGER,
    diff          TEXT    NOT NULL DEFAULT '',
    scratch       TEXT    NOT NULL DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_jobs_state_created ON jobs (state, created_at);
CREATE INDEX IF NOT EXISTS idx_jobs_updated ON jobs (finished_at);
"""

# Columns added after v1. SQLite's ALTER TABLE only appends, so a job table
# created by an older release gets these bolted on at open time.
MIGRATIONS = (
    ("kind", "TEXT NOT NULL DEFAULT 'prompt'"),
    ("workdir", "TEXT NOT NULL DEFAULT ''"),
    ("max_steps", "INTEGER NOT NULL DEFAULT 12"),
    ("steps", "INTEGER"),
    ("diff", "TEXT NOT NULL DEFAULT ''"),
    ("scratch", "TEXT NOT NULL DEFAULT ''"),
    ("depth", "INTEGER NOT NULL DEFAULT 0"),
)

VALID_STATES = ("inbox", "processing", "done", "failed")


class Store:
    def __init__(self, path: str):
        self.path = path
        # The worker thread and the HTTP threads share this connection, so the
        # same-thread check has to be off. Every statement goes through a lock.
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(path, timeout=30.0, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.executescript(SCHEMA)
        self._migrate()
        self._conn.commit()

    def _migrate(self) -> None:
        """Add columns introduced after v1 to an existing jobs table.

        A new database already has them from SCHEMA; an upgraded one does not.
        ALTER TABLE ADD COLUMN is cheap and idempotent here because we check
        the live column list first.
        """
        have = {r["name"] for r in self._conn.execute("PRAGMA table_info(jobs)")}
        for name, decl in MIGRATIONS:
            if name not in have:
                self._conn.execute(f"ALTER TABLE jobs ADD COLUMN {name} {decl}")

    def execute(self, sql: str, params: Any = ()) -> sqlite3.Cursor:
        with self._lock:
            return self._conn.execute(sql, params)

    def commit(self) -> None:
        with self._lock:
            self._conn.commit()

    def close(self, *a: Any) -> None:
        with self._lock:
            self._conn.close()

    # -- helpers ---------------------------------------------------------

    def _row(self, row: sqlite3.Row | None) -> dict[str, Any] | None:
        return dict(row) if row else None

    # -- writes ----------------------------------------------------------

    def create_job(
        self,
        prompt: str,
        title: str = "",
        system: str = "",
        max_tokens: int = 8192,
        temperature: float = 0.7,
        kind: str = "prompt",
        workdir: str = "",
        max_steps: int = 12,
        depth: int = 0,
    ) -> dict[str, Any]:
        now = int(time.time())
        if not title:
            # First line of the prompt, trimmed, is a decent default title.
            title = prompt.strip().splitlines()[0][:80] if prompt.strip() else "untitled"
        with self._lock:
            cur = self._conn.execute(
                """INSERT INTO jobs (title, prompt, system, max_tokens, temperature,
                                     state, created_at, kind, workdir, max_steps, depth)
                   VALUES (?, ?, ?, ?, ?, 'inbox', ?, ?, ?, ?, ?)""",
                (title, prompt, system, max_tokens, temperature, now,
                 kind, workdir, max_steps, depth),
            )
            self._conn.commit()
        return self.get_job(cur.lastrowid)  # type: ignore[arg-type]

    def claim_next(self) -> dict[str, Any] | None:
        """Atomically take the oldest inbox job and mark it processing."""
        now = int(time.time())
        with self._lock:
            cur = self._conn.execute(
                """UPDATE jobs
                      SET state='processing', started_at=?, attempt=attempt+1,
                          partial='', output='', error=''
                    WHERE id = (SELECT id FROM jobs WHERE state='inbox'
                                 ORDER BY created_at ASC, id ASC LIMIT 1)
                RETURNING id""",
                (now,),
            )
            row = cur.fetchone()
            self._conn.commit()
        if not row:
            return None
        return self.get_job(row["id"])

    def set_partial(self, job_id: int, partial: str, gen_tokens: int) -> None:
        """Persist streamed output so the board can show progress."""
        with self._lock:
            self._conn.execute(
                "UPDATE jobs SET partial=?, gen_tokens=? WHERE id=?",
                (partial, gen_tokens, job_id),
            )
            self._conn.commit()

    def finish_job(
        self,
        job_id: int,
        output: str,
        prompt_tokens: int | None = None,
        gen_tokens: int | None = None,
        tok_per_sec: float | None = None,
        backend: str = "",
        model: str = "",
    ) -> None:
        with self._lock:
            self._conn.execute(
                """UPDATE jobs
                      SET state='done', output=?, partial='', error='',
                          finished_at=?, prompt_tokens=?, gen_tokens=?,
                          tok_per_sec=?, backend=?, model=?
                    WHERE id=?""",
                (
                    output,
                    int(time.time()),
                    prompt_tokens,
                    gen_tokens,
                    tok_per_sec,
                    backend,
                    model,
                    job_id,
                ),
            )
            self._conn.commit()

    def finish_agent(
        self,
        job_id: int,
        output: str,
        diff: str,
        scratch: str,
        steps: int | None = None,
        prompt_tokens: int | None = None,
        gen_tokens: int | None = None,
        tok_per_sec: float | None = None,
        backend: str = "",
        model: str = "",
    ) -> None:
        """Finish an agent job: same as finish_job, plus diff and scratch path."""
        with self._lock:
            self._conn.execute(
                """UPDATE jobs
                      SET state='done', output=?, partial='', error='',
                          finished_at=?, prompt_tokens=?, gen_tokens=?,
                          tok_per_sec=?, backend=?, model=?,
                          diff=?, scratch=?, steps=COALESCE(?, steps)
                    WHERE id=?""",
                (
                    output,
                    int(time.time()),
                    prompt_tokens,
                    gen_tokens,
                    tok_per_sec,
                    backend,
                    model,
                    diff,
                    scratch,
                    steps,
                    job_id,
                ),
            )
            self._conn.commit()

    def fail_job(self, job_id: int, error: str, keep_partial: bool = True) -> None:
        """Mark failed. Partial output is kept so the user can see how far it got."""
        with self._lock:
            self._conn.execute(
                """UPDATE jobs
                      SET state='failed', error=?, finished_at=?,
                          partial=CASE WHEN ? THEN partial ELSE '' END
                    WHERE id=?""",
                (error, int(time.time()), 1 if keep_partial else 0, job_id),
            )
            self._conn.commit()

    def fail_agent(
        self,
        job_id: int,
        error: str,
        *,
        scratch: str = "",
        steps: int | None = None,
        prompt_tokens: int | None = None,
    ) -> None:
        """Mark an agent job failed, keeping the scratch tree for inspection.

        Used when the loop ran but changed nothing -- the scratch dir still
        holds whatever the model read, and `steps` shows how far it got.
        """
        with self._lock:
            self._conn.execute(
                """UPDATE jobs
                      SET state='failed', error=?, finished_at=?,
                          scratch=COALESCE(?, scratch),
                          steps=COALESCE(?, steps),
                          prompt_tokens=COALESCE(?, prompt_tokens),
                          partial=''
                    WHERE id=?""",
                (error, int(time.time()), scratch or None, steps,
                 prompt_tokens, job_id),
            )
            self._conn.commit()

    def retry_job(self, job_id: int) -> dict[str, Any] | None:
        """Manual retry: back to inbox, clear the error and any partial output."""
        with self._lock:
            self._conn.execute(
                """UPDATE jobs
                      SET state='inbox', error='', partial='', output='',
                          started_at=NULL, finished_at=NULL
                    WHERE id=? AND state='failed'""",
                (job_id,),
            )
            self._conn.commit()
        return self.get_job(job_id)

    def cancel_job(self, job_id: int) -> bool:
        """Move an inbox job to failed with a 'cancelled' reason."""
        with self._lock:
            cur = self._conn.execute(
                """UPDATE jobs SET state='failed', error='cancelled by user',
                          finished_at=?
                    WHERE id=? AND state='inbox'""",
                (int(time.time()), job_id),
            )
            self._conn.commit()
        return cur.rowcount > 0

    def delete_job(self, job_id: int) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM jobs WHERE id=?", (job_id,))
            self._conn.commit()
        return cur.rowcount > 0

    def reap_stuck(self, timeout_s: int) -> int:
        """Return jobs stuck in processing longer than timeout_s to the inbox."""
        cutoff = int(time.time()) - timeout_s
        with self._lock:
            cur = self._conn.execute(
                """UPDATE jobs
                      SET state='inbox', started_at=NULL, partial='',
                          gen_tokens=NULL,
                          error='worker stopped mid-job; requeued'
                    WHERE state='processing' AND started_at < ?""",
                (cutoff,),
            )
            self._conn.commit()
        return cur.rowcount

    # -- reads -----------------------------------------------------------

    def get_job(self, job_id: int) -> dict[str, Any] | None:
        cur = self.execute("SELECT * FROM jobs WHERE id=?", (job_id,))
        return self._row(cur.fetchone())

    def list_jobs(
        self,
        state: str | None = None,
        since: int | None = None,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        sql = "SELECT * FROM jobs"
        params: list[Any] = []
        where: list[str] = []
        if state:
            where.append("state=?")
            params.append(state)
        if since:
            where.append("(finished_at > ? OR created_at > ?)")
            params.extend([since, since])
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY COALESCE(finished_at, created_at) DESC, id DESC LIMIT ?"
        params.append(limit)
        cur = self.execute(sql, params)
        return [dict(r) for r in cur.fetchall()]

    def counts(self) -> dict[str, int]:
        cur = self.execute("SELECT state, COUNT(*) c FROM jobs GROUP BY state")
        counts = {s: 0 for s in VALID_STATES}
        for row in cur.fetchall():
            counts[row["state"]] = row["c"]
        return counts

    def max_timestamp(self) -> int:
        """Newest timestamp in the DB — used by the board for `since` polling."""
        cur = self.execute(
            "SELECT MAX(COALESCE(finished_at, created_at, 0)) m FROM jobs"
        )
        row = cur.fetchone()
        return int(row["m"] or 0)
