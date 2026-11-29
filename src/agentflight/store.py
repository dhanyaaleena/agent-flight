"""Runs and agent configs in one SQLite file. Runs are stored whole, as JSON."""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from pathlib import Path

from .model import Run, new_id

DEFAULT_PATH = os.environ.get("AGENTFLIGHT_DB", str(Path.cwd() / "data" / "agentflight.db"))

SCHEMA = """
create table if not exists runs (
  id text primary key, agent text not null, status text not null, mode text not null,
  parent_id text, started_at real not null, body text not null
);
create index if not exists runs_started on runs(started_at desc);
create index if not exists runs_parent on runs(parent_id);
create table if not exists agent_configs (agent text primary key, body text not null, updated_at real not null);
create table if not exists jobs (
  id text primary key, kind text not null, agent text not null, run_id text not null, payload text not null,
  status text not null, worker text, result_run_id text, error text,
  created_at real not null, claimed_at real, finished_at real
);
create index if not exists jobs_queue on jobs(status, created_at);
create table if not exists workers (name text primary key, agents text not null, last_seen real not null);
"""

JOB_COLS = ["id", "kind", "agent", "run_id", "payload", "status", "worker", "result_run_id", "error",
            "created_at", "claimed_at", "finished_at"]
STALE_S = 120  # a claimed job with no result after this long goes back on the queue


class Store:
    def __init__(self, path: str = DEFAULT_PATH):
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._lock = threading.Lock()
        with self._lock:
            self._db.executescript(SCHEMA)

    def save(self, run: Run) -> Run:
        with self._lock, self._db:
            self._db.execute(
                "insert or replace into runs (id, agent, status, mode, parent_id, started_at, body) values (?,?,?,?,?,?,?)",
                (run.id, run.agent, run.status, run.mode, run.parent_id, run.started_at, json.dumps(run.to_dict(), default=str)))
        return run

    def get(self, run_id: str) -> Run | None:
        with self._lock:
            row = self._db.execute("select body from runs where id = ?", (run_id,)).fetchone()
        return Run.from_dict(json.loads(row[0])) if row else None

    def list(self, limit: int = 500) -> list[Run]:
        with self._lock:
            rows = self._db.execute("select body from runs order by started_at desc limit ?", (limit,)).fetchall()
        return [Run.from_dict(json.loads(r[0])) for r in rows]

    def children(self, run_id: str) -> list[Run]:
        with self._lock:
            rows = self._db.execute("select body from runs where parent_id = ? order by started_at", (run_id,)).fetchall()
        return [Run.from_dict(json.loads(r[0])) for r in rows]

    def clear(self) -> None:
        with self._lock, self._db:
            for table in ("runs", "agent_configs", "jobs", "workers"):
                self._db.execute(f"delete from {table}")

    def agent_names(self) -> list[str]:
        with self._lock:
            return [r[0] for r in self._db.execute("select distinct agent from runs order by agent")]

    def latest_run(self, agent: str) -> Run | None:
        with self._lock:
            row = self._db.execute("select body from runs where agent = ? and mode = 'recorded' "
                                   "order by started_at desc limit 1", (agent,)).fetchone()
        return Run.from_dict(json.loads(row[0])) if row else None

    # ---- jobs for workers -------------------------------------------------------------------

    def _job(self, row: tuple | None) -> dict | None:
        if not row:
            return None
        job = dict(zip(JOB_COLS, row))
        job["payload"] = json.loads(job["payload"])
        return job

    def enqueue(self, kind: str, agent: str, run_id: str, payload: dict) -> dict:
        job_id = new_id()
        with self._lock, self._db:
            self._db.execute("insert into jobs (id, kind, agent, run_id, payload, status, created_at) "
                             "values (?,?,?,?,?, 'queued', ?)", (job_id, kind, agent, run_id, json.dumps(payload), time.time()))
        return self.job(job_id)

    def job(self, job_id: str) -> dict | None:
        with self._lock:
            return self._job(self._db.execute(f"select {', '.join(JOB_COLS)} from jobs where id = ?", (job_id,)).fetchone())

    def claim(self, worker: str, agents: list[str]) -> dict | None:
        now = time.time()
        with self._lock, self._db:
            self._db.execute("insert or replace into workers values (?,?,?)", (worker, json.dumps(agents), now))
            self._db.execute("update jobs set status = 'queued', worker = null where status = 'running' and claimed_at < ?",
                             (now - STALE_S,))
            if not agents:
                return None
            marks = ",".join("?" * len(agents))
            row = self._db.execute(f"select id from jobs where status = 'queued' and agent in ({marks}) "
                                   "order by created_at limit 1", agents).fetchone()
            if not row:
                return None
            self._db.execute("update jobs set status = 'running', worker = ?, claimed_at = ? where id = ?", (worker, now, row[0]))
        return self.job(row[0])

    def complete(self, job_id: str, *, result_run_id: str | None = None, error: str | None = None) -> dict | None:
        with self._lock, self._db:
            self._db.execute("update jobs set status = ?, result_run_id = ?, error = ?, finished_at = ? where id = ?",
                             ("failed" if error else "done", result_run_id, error, time.time(), job_id))
        return self.job(job_id)

    def workers_for(self, agent: str, within_s: float = 15) -> list[str]:
        with self._lock:
            rows = self._db.execute("select name, agents from workers where last_seen > ?", (time.time() - within_s,)).fetchall()
        return [name for name, agents in rows if agent in json.loads(agents)]

    def config(self, agent: str) -> dict | None:
        with self._lock:
            row = self._db.execute("select body from agent_configs where agent = ?", (agent,)).fetchone()
        return json.loads(row[0]) if row else None

    def set_config(self, agent: str, config: dict) -> None:
        with self._lock, self._db:
            self._db.execute("insert or replace into agent_configs values (?,?,?)", (agent, json.dumps(config), time.time()))
