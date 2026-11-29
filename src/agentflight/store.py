"""Runs and agent configs in one SQLite file. Runs are stored whole, as JSON."""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from pathlib import Path

from .model import Run

DEFAULT_PATH = os.environ.get("AGENTFLIGHT_DB", str(Path.cwd() / "data" / "agentflight.db"))

SCHEMA = """
create table if not exists runs (
  id text primary key, agent text not null, status text not null, mode text not null,
  parent_id text, started_at real not null, body text not null
);
create index if not exists runs_started on runs(started_at desc);
create index if not exists runs_parent on runs(parent_id);
create table if not exists agent_configs (agent text primary key, body text not null, updated_at real not null);
"""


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
            self._db.execute("delete from runs")
            self._db.execute("delete from agent_configs")

    def config(self, agent: str) -> dict | None:
        with self._lock:
            row = self._db.execute("select body from agent_configs where agent = ?", (agent,)).fetchone()
        return json.loads(row[0]) if row else None

    def set_config(self, agent: str, config: dict) -> None:
        with self._lock, self._db:
            self._db.execute("insert or replace into agent_configs values (?,?,?)", (agent, json.dumps(config), time.time()))
