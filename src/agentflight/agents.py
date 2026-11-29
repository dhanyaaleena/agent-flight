"""Agents Agent Flight can run, replay and fork, and the runner that drives them."""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from .model import Run, Step, new_id
from .session import Divergence, ModelClient, Session, Tool


@dataclass
class AgentSpec:
    name: str
    title: str
    entry: Callable[[Session, Any], Any]  # the agent itself: entry(ctx, input) -> output
    tools: list[Tool]
    default_config: dict  # {"model", "system_prompt"}
    model_factory: Callable[[str], ModelClient]
    make_world: Callable[[], Any] = lambda: None  # fresh sandbox state for each run
    checks: Callable[[Run], list[dict]] | None = None  # flag what went wrong
    outcome: Callable[[Run], dict] | None = None  # what the run did, for diffs and evals
    description: str = ""
    models: list[str] = field(default_factory=list)  # offered in the UI
    example_inputs: list[Any] = field(default_factory=list)

    @property
    def tool_map(self) -> dict[str, Tool]:
        return {t.name: t for t in self.tools}


REGISTRY: dict[str, AgentSpec] = {}


def register(spec: AgentSpec) -> AgentSpec:
    REGISTRY[spec.name] = spec
    return spec


def get(name: str) -> AgentSpec:
    if name not in REGISTRY:
        from . import examples  # noqa: F401  registers the bundled agents
    if name not in REGISTRY:
        raise KeyError(f"no agent named {name!r}")
    return REGISTRY[name]


def execute(spec: AgentSpec, input: Any, config: dict | None = None, *, tape: list[Step] | None = None,
            fork_at: int | None = None, override: dict | None = None, strict: bool = False,
            mode: str = "recorded", parent_id: str | None = None, started_at: float | None = None,
            label: str | None = None) -> Run:
    cfg = copy.deepcopy(config if config is not None else spec.default_config)
    run = Run(id=new_id(), agent=spec.name, input=copy.deepcopy(input), config=cfg,
              started_at=started_at if started_at is not None else time.time(), mode=mode,
              parent_id=parent_id, fork_at=fork_at, override=override, label=label)
    session = Session(run, tools=spec.tool_map, model_factory=spec.model_factory, world=spec.make_world(),
                      tape=tape, fork_at=fork_at, override=override, strict=strict,
                      simulated_clock=str(cfg.get("model", "")).startswith("scripted"))
    try:
        run.output = spec.entry(session, run.input)
        run.status = "ok"
    except Divergence:
        run.status = "diverged"
    except Exception as e:  # a crashed agent is a recorded run, not a lost one
        run.status = "error"
        run.error = f"{type(e).__name__}: {e}"
    run.duration_ms = round(session.now_ms(), 1)
    if spec.checks and run.status != "diverged":
        run.incidents = spec.checks(run)
        if run.incidents and run.status == "ok":
            run.status = "flagged"
    if spec.outcome:
        run.outcome = spec.outcome(run)
    return run


def record(spec: AgentSpec, input: Any, config: dict | None = None, **kw: Any) -> Run:
    return execute(spec, input, config, **kw)


def replay(spec: AgentSpec, run: Run, *, against: str = "recorded", config: dict | None = None) -> Run:
    """Re-run the agent's current code against a run's tape.

    against="recorded": the recorded config, strict. Every call must match the tape; the
    result proves the run is reproducible, or names the first call that isn't.
    against="current": the agent's current config (or `config`), loose. Matching calls
    come off the tape; from the first one that doesn't, the agent runs live.
    """
    if against == "recorded":
        return execute(spec, run.input, run.config, tape=run.steps, strict=True, mode="replay", parent_id=run.id)
    return execute(spec, run.input, config or spec.default_config, tape=run.steps, strict=False,
                   mode="replay", parent_id=run.id, label="replay vs current")


def fork(spec: AgentSpec, run: Run, at: int, override: dict, label: str | None = None) -> Run:
    """Replay up to step `at`, apply `override` there, run live after.

    override = {"type": "response", "value": ...}   replace what step `at` returned
             | {"type": "config", "config": {"system_prompt"?, "model"?}}   change the agent from step `at`
    """
    if not 0 <= at < len(run.steps):
        raise ValueError(f"step {at} is not on this run's tape (it has {len(run.steps)} steps)")
    if override.get("type") not in ("response", "config"):
        raise ValueError("override type must be 'response' or 'config'")
    return execute(spec, run.input, run.config, tape=run.steps, fork_at=at, override=override, mode="fork",
                   parent_id=run.id, label=label)
