"""HTTP API for the UI, ingest for apps using the SDK, and the job queue workers pull from.

Agents bundled with Agent Flight (registered in this process) are replayed and forked
inline. Every other agent's runs came from an app using the SDK; replaying or forking
those queues a job for a worker running next to that app's code.
"""

from __future__ import annotations

import os
import statistics
import time
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import agents, examples, mockllm  # noqa: F401  (examples registers the bundled agents)
from .diff import diff_runs
from .export import evalgate_suite, tape_json
from .model import Run
from .store import Store

UI_DIST = Path(__file__).resolve().parents[2] / "ui" / "dist"


class RunIn(BaseModel):
    input: Any
    config: dict | None = None
    label: str | None = None


class ReplayIn(BaseModel):
    against: str = "recorded"  # recorded | current


class ForkIn(BaseModel):
    at: int
    override: dict
    label: str | None = None


class ConfigIn(BaseModel):
    model: str | None = None
    system_prompt: str | None = None


class ClaimIn(BaseModel):
    worker: str
    agents: list[str]


class CompleteIn(BaseModel):
    run: dict | None = None
    error: str | None = None


def create_app(store: Store | None = None, api_key: str | None = None) -> FastAPI:
    store = store or Store()
    api_key = api_key if api_key is not None else os.environ.get("AGENTFLIGHT_API_KEY")
    app = FastAPI(title="Agent Flight", version="0.2.0")

    def require_key(request: Request) -> None:
        """Ingest and worker endpoints need the API key when one is set."""
        if api_key and request.headers.get("authorization") != f"Bearer {api_key}":
            raise HTTPException(401, "missing or wrong API key")

    def load(run_id: str) -> Run:
        run = store.get(run_id)
        if not run:
            raise HTTPException(404, f"no run {run_id}")
        return run

    def inline(name: str) -> bool:
        return name in agents.REGISTRY

    def current_config(name: str) -> dict | None:
        if inline(name):
            return store.config(name) or agents.get(name).default_config
        return store.config(name)

    def queued(kind: str, run: Run, payload: dict) -> JSONResponse:
        job = {**store.enqueue(kind, run.agent, run.id, payload), "workers": store.workers_for(run.agent)}
        return JSONResponse({"job": job, "workers": job["workers"]}, status_code=202)

    # ---- agents -----------------------------------------------------------------------------

    @app.get("/api/agents")
    def list_agents() -> list[dict]:
        out = [{"name": s.name, "title": s.title, "description": s.description, "models": s.models, "external": False,
                "tools": [{"name": t.name, "description": t.description, "side_effect": t.side_effect} for t in s.tools],
                "config": current_config(s.name), "default_config": s.default_config, "examples": s.example_inputs,
                "workers": []} for s in agents.REGISTRY.values()]
        for name in store.agent_names():
            if inline(name):
                continue
            latest = store.latest_run(name)
            tools: dict[str, bool] = {}
            for s in latest.steps if latest else []:
                if s.kind == "tool":
                    tools[s.name] = tools.get(s.name, False) or s.side_effect
            config = store.config(name) or (latest.config if latest else {})
            out.append({"name": name, "title": name, "description": "Connected with the SDK.", "external": True,
                        "models": [config["model"]] if config.get("model") else [], "config": config,
                        "default_config": latest.config if latest else {}, "examples": [],
                        "tools": [{"name": n, "description": "", "side_effect": se} for n, se in tools.items()],
                        "workers": store.workers_for(name)})
        return out

    @app.put("/api/agents/{name}/config")
    def set_config(name: str, body: ConfigIn) -> dict:
        cfg = {**(current_config(name) or {}), **{k: v for k, v in body.model_dump().items() if v is not None}}
        store.set_config(name, cfg)
        return cfg

    @app.post("/api/agents/{name}/runs")
    def start_run(name: str, body: RunIn) -> dict:
        if not inline(name):
            raise HTTPException(400, f"{name} runs in its own app; start runs there")
        run = agents.record(agents.get(name), body.input, body.config or current_config(name), label=body.label)
        return store.save(run).to_dict()

    # ---- runs -------------------------------------------------------------------------------

    @app.get("/api/runs")
    def list_runs() -> list[dict]:
        return [r.summary() for r in store.list()]

    @app.post("/api/runs", dependencies=[Depends(require_key)])
    def ingest(run: dict) -> dict:
        """Store a run recorded by the SDK somewhere else (the same JSON a tape export has)."""
        try:
            parsed = Run.from_dict(run)
        except (TypeError, KeyError) as e:
            raise HTTPException(422, f"not a run: {e}")
        return store.save(parsed).summary()

    @app.get("/api/runs/{run_id}")
    def get_run(run_id: str) -> dict:
        run = load(run_id)
        parent = store.get(run.parent_id) if run.parent_id else None
        return {**run.to_dict(), "parent": parent.summary() if parent else None,
                "children": [c.summary() for c in store.children(run_id)]}

    @app.post("/api/runs/{run_id}/replay")
    def replay(run_id: str, body: ReplayIn):
        run = load(run_id)
        if not inline(run.agent):
            return queued("replay", run, {"against": body.against, "config": store.config(run.agent)})
        result = agents.replay(agents.get(run.agent), run, against=body.against, config=current_config(run.agent))
        store.save(result)
        return {"run": result.to_dict(), "matched": result.divergence is None,
                "steps_matched": result.divergence["step"] if result.divergence else len(run.steps)}

    @app.post("/api/runs/{run_id}/fork")
    def fork(run_id: str, body: ForkIn):
        run = load(run_id)
        if not 0 <= body.at < len(run.steps):
            raise HTTPException(400, f"step {body.at} is not on this run's tape (it has {len(run.steps)} steps)")
        if body.override.get("type") not in ("response", "config"):
            raise HTTPException(400, "override type must be 'response' or 'config'")
        if not inline(run.agent):
            return queued("fork", run, {"at": body.at, "override": body.override, "label": body.label})
        result = agents.fork(agents.get(run.agent), run, body.at, body.override, label=body.label)
        return {"run": store.save(result).to_dict()}

    @app.get("/api/diff")
    def diff(a: str, b: str) -> dict:
        return diff_runs(load(a), load(b))

    @app.get("/api/runs/{run_id}/export")
    def export(run_id: str, format: str = "tape", good: str | None = None):
        run = load(run_id)
        if format == "tape":
            return PlainTextResponse(tape_json(run), media_type="application/json",
                                     headers={"Content-Disposition": f'attachment; filename="run-{run.id}.json"'})
        if format == "evalgate":
            # Exporting a fixed fork: the case is its parent's input, the fork's outcome expected.
            bad, fixed = run, load(good) if good else None
            if fixed is None and run.mode == "fork" and run.parent_id and not run.incidents:
                bad, fixed = load(run.parent_id), run
            return PlainTextResponse(evalgate_suite(bad, fixed), media_type="application/x-yaml",
                                     headers={"Content-Disposition": f'attachment; filename="af-{bad.id}.yaml"'})
        raise HTTPException(400, "format must be tape or evalgate")

    @app.get("/api/stats")
    def stats() -> dict:
        runs = [r for r in store.list() if r.mode == "recorded"]
        day = [r for r in runs if r.started_at >= time.time() - 86400]
        lat = sorted(r.duration_ms for r in runs) or [0]
        p95 = lat[min(len(lat) - 1, int(len(lat) * 0.95))]
        return {"runs": len(runs), "runs_24h": len(day),
                "flagged": sum(r.status == "flagged" for r in runs), "errors": sum(r.status == "error" for r in runs),
                "p50_ms": statistics.median(lat), "p95_ms": p95,
                "cost_usd": round(sum(r.cost_usd for r in runs), 4),
                "incidents": sorted({i["code"] for r in runs for i in r.incidents})}

    # ---- jobs and workers -------------------------------------------------------------------

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str) -> dict:
        job = store.job(job_id)
        if not job:
            raise HTTPException(404, f"no job {job_id}")
        result = store.get(job["result_run_id"]) if job["result_run_id"] else None
        return {**job, "workers": store.workers_for(job["agent"]),
                "result": result.summary() if result else None,
                "matched": (result.divergence is None) if result else None}

    @app.post("/api/worker/claim", dependencies=[Depends(require_key)])
    def claim(body: ClaimIn) -> dict:
        job = store.claim(body.worker, body.agents)
        if not job:
            return {"job": None}
        return {"job": {**job, "run": load(job["run_id"]).to_dict()}}

    @app.post("/api/worker/jobs/{job_id}/complete", dependencies=[Depends(require_key)])
    def complete(job_id: str, body: CompleteIn) -> dict:
        job = store.job(job_id)
        if not job:
            raise HTTPException(404, f"no job {job_id}")
        if body.run is None:
            return store.complete(job_id, error=body.error or "the worker sent no run")
        result = Run.from_dict(body.run)
        result.parent_id, result.agent = job["run_id"], job["agent"]  # the server decides lineage
        result.mode = "fork" if job["kind"] == "fork" else "replay"
        store.save(result)
        return store.complete(job_id, result_run_id=result.id)

    # ---- stand-in models (OpenAI- and Anthropic-shaped), for the example apps ---------------------------

    @app.post("/mock/v1/chat/completions")
    def mock_completions(body: dict):
        out = mockllm.complete(body)
        if body.get("stream"):
            return StreamingResponse(mockllm.openai_sse(body, out), media_type="text/event-stream")
        return out

    @app.post("/mock/anthropic/v1/messages")
    def mock_messages(body: dict):
        out = mockllm.complete_anthropic(body)
        if body.get("stream"):
            return StreamingResponse(mockllm.anthropic_sse(out), media_type="text/event-stream")
        return out

    if UI_DIST.exists():
        app.mount("/assets", StaticFiles(directory=UI_DIST / "assets"), name="assets")

        @app.get("/{path:path}", include_in_schema=False)
        def ui(path: str):
            f = UI_DIST / path
            if path and f.is_file():
                return FileResponse(f)
            # Assets have hashed names and cache forever; the page itself must not, or a new build hides.
            return FileResponse(UI_DIST / "index.html", headers={"Cache-Control": "no-cache"})

    return app
