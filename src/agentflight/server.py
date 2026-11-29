"""HTTP API for the UI, plus ingest for runs recorded elsewhere."""

from __future__ import annotations

import statistics
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import agents, examples  # noqa: F401  (registers the bundled agents)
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


def create_app(store: Store | None = None) -> FastAPI:
    store = store or Store()
    app = FastAPI(title="Agent Flight", version="0.1.0")

    def load(run_id: str) -> Run:
        run = store.get(run_id)
        if not run:
            raise HTTPException(404, f"no run {run_id}")
        return run

    def spec_for(run: Run) -> agents.AgentSpec:
        try:
            return agents.get(run.agent)
        except KeyError:
            raise HTTPException(400, f"agent {run.agent!r} isn't registered here, so its runs can be viewed but not replayed")

    def current_config(name: str) -> dict:
        return store.config(name) or agents.get(name).default_config

    @app.get("/api/agents")
    def list_agents() -> list[dict]:
        return [{"name": s.name, "title": s.title, "description": s.description, "models": s.models,
                 "tools": [{"name": t.name, "description": t.description, "side_effect": t.side_effect} for t in s.tools],
                 "config": current_config(s.name), "default_config": s.default_config,
                 "examples": s.example_inputs} for s in agents.REGISTRY.values()]

    @app.put("/api/agents/{name}/config")
    def set_config(name: str, body: ConfigIn) -> dict:
        cfg = {**current_config(name), **{k: v for k, v in body.model_dump().items() if v is not None}}
        store.set_config(name, cfg)
        return cfg

    @app.post("/api/agents/{name}/runs")
    def start_run(name: str, body: RunIn) -> dict:
        spec = agents.get(name)
        run = agents.record(spec, body.input, body.config or current_config(name), label=body.label)
        return store.save(run).to_dict()

    @app.get("/api/runs")
    def list_runs() -> list[dict]:
        return [r.summary() for r in store.list()]

    @app.post("/api/runs")
    def ingest(run: dict) -> dict:
        """Store a run recorded by the SDK somewhere else (the same JSON a tape export has)."""
        return store.save(Run.from_dict(run)).summary()

    @app.get("/api/runs/{run_id}")
    def get_run(run_id: str) -> dict:
        run = load(run_id)
        parent = store.get(run.parent_id) if run.parent_id else None
        return {**run.to_dict(), "parent": parent.summary() if parent else None,
                "children": [c.summary() for c in store.children(run_id)]}

    @app.post("/api/runs/{run_id}/replay")
    def replay(run_id: str, body: ReplayIn) -> dict:
        run = load(run_id)
        spec = spec_for(run)
        result = agents.replay(spec, run, against=body.against, config=current_config(run.agent))
        store.save(result)
        return {"run": result.to_dict(), "matched": result.divergence is None,
                "steps_matched": result.divergence["step"] if result.divergence else len(run.steps)}

    @app.post("/api/runs/{run_id}/fork")
    def fork(run_id: str, body: ForkIn) -> dict:
        run = load(run_id)
        try:
            result = agents.fork(spec_for(run), run, body.at, body.override, label=body.label)
        except ValueError as e:
            raise HTTPException(400, str(e))
        return store.save(result).to_dict()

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

    if UI_DIST.exists():
        app.mount("/assets", StaticFiles(directory=UI_DIST / "assets"), name="assets")

        @app.get("/{path:path}", include_in_schema=False)
        def ui(path: str):
            f = UI_DIST / path
            return FileResponse(f if path and f.is_file() else UI_DIST / "index.html")

    return app
