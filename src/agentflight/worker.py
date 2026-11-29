"""The worker: replays and forks runs inside the customer's own environment.

Agent Flight never runs a customer's agent itself. The UI queues a job ("fork run 7d9b at
step 2 with this prompt"); a worker running next to the agent's code claims it, downloads
the tape, runs the agent against it, and uploads the new run.

    agentflight worker myapp.agents            # import the module that defines @agentflight.agent
    agentflight worker path/to/app.py --url https://agentflight.example.com
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import socket
import sys
import time
import traceback
from pathlib import Path
from typing import Callable

import httpx

from . import sdk
from .model import Run


def load_target(target: str) -> None:
    """Import a module (dotted path) or a .py file, registering the agents it defines."""
    if target.endswith(".py") or os.path.sep in target:
        path = Path(target).resolve()
        sys.path.insert(0, str(path.parent))
        spec = importlib.util.spec_from_file_location(path.stem, path)
        if spec is None or spec.loader is None:
            raise ImportError(f"can't import {target}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[path.stem] = module
        spec.loader.exec_module(module)
    else:
        sys.path.insert(0, os.getcwd())
        importlib.import_module(target)


class Worker:
    def __init__(self, url: str | None = None, *, agents: list[str] | None = None, name: str | None = None,
                 api_key: str | None = None, http: httpx.Client | None = None, poll_s: float = 1.0,
                 log: Callable[[str], None] | None = None):
        self.url = (url or os.environ.get("AGENTFLIGHT_URL", "http://127.0.0.1:7400")).rstrip("/")
        self.agents = agents or sorted(sdk.AGENTS)
        self.name = name or f"{socket.gethostname()}-{os.getpid()}"
        key = api_key or os.environ.get("AGENTFLIGHT_API_KEY")
        self.headers = {"Authorization": f"Bearer {key}"} if key else {}
        self.http = http or httpx.Client(timeout=30)
        self.poll_s = poll_s
        self.log = log or (lambda m: print(m, flush=True))

    def claim(self) -> dict | None:
        r = self.http.post(f"{self.url}/api/worker/claim", json={"worker": self.name, "agents": self.agents},
                           headers=self.headers)
        r.raise_for_status()
        return r.json().get("job")

    def handle(self, job: dict) -> Run | None:
        p = job["payload"]
        what = f"{job['kind']} of {job['run_id'][:6]}" + (f" at step {p.get('at')}" if job["kind"] == "fork" else "")
        try:
            original = Run.from_dict(job["run"])
            result = sdk.execute(job["agent"], original, kind=job["kind"], against=p.get("against", "recorded"),
                                 config=p.get("config"), at=p.get("at"), override=p.get("override"),
                                 label=p.get("label"))
            body: dict = {"run": result.to_dict()}
            self.log(f"✓ {what}: {result.status}, {len(result.steps)} steps"
                     + (f", diverged at step {result.divergence['step']}" if result.divergence else ""))
        except Exception as e:
            result, body = None, {"error": f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=5)}"}
            self.log(f"✗ {what}: {type(e).__name__}: {e}")
        self.http.post(f"{self.url}/api/worker/jobs/{job['id']}/complete", json=body,
                       headers=self.headers).raise_for_status()
        return result

    def run_once(self) -> bool:
        job = self.claim()
        if not job:
            return False
        self.handle(job)
        return True

    def run_forever(self) -> None:
        self.log(f"agentflight worker {self.name}: serving {', '.join(self.agents) or 'no agents'} from {self.url}")
        backoff = self.poll_s
        while True:
            try:
                busy = self.run_once()
                backoff = self.poll_s
                if not busy:
                    time.sleep(self.poll_s)
            except KeyboardInterrupt:
                return
            except httpx.HTTPError as e:
                self.log(f"can't reach {self.url} ({e}); retrying in {backoff:.0f}s")
                time.sleep(backoff)
                backoff = min(backoff * 2, 30)
