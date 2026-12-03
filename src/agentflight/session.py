"""The context an agent runs in. Every model and tool call goes through it and lands on the tape.

The same agent code runs in three modes, and never knows which:

- record: every call is live.
- replay: calls are answered from a recorded tape. Each call must match the recording;
  the first one that doesn't is the divergence. Strict replay stops there, loose replay
  carries on live.
- fork: like replay up to step N, then a person's change (a new tool result, a new
  prompt, another model) is applied at N and everything after runs live.

Side-effect tools (refunds, emails) never run for real outside record mode: they run
against a sandbox if the tool provides one, and are stubbed otherwise.

Agents written for Agent Flight call `ctx.chat()` and `ctx.tool()`. The SDK (sdk.py)
records ordinary code through the lower-level `begin_step()` and `call()`.
"""

from __future__ import annotations

import builtins
import copy
import importlib
import inspect
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

from .model import Run, Step, digest


class ToolError(Exception):
    """A tool failed. The agent sees this; the tape keeps the message."""


class Divergence(Exception):
    def __init__(self, info: dict):
        super().__init__(info.get("reason", "diverged"))
        self.info = info


class ModelClient(Protocol):
    name: str

    def complete(self, request: dict) -> dict:
        """Return {"message": {"content", "tool_calls"}, "usage": {"input", "output"}, "latency_ms"?}."""


@dataclass
class Tool:
    name: str
    fn: Callable[..., Any]  # fn(world, **args)
    description: str = ""
    params: dict = field(default_factory=dict)  # JSON schema "properties"
    side_effect: bool = False
    # A version safe to run outside production. True means fn itself is safe (it only
    # touches the per-run world). None means side effects are stubbed in replays and forks.
    sandbox: Callable[..., Any] | bool | None = None


def _sim_latency(kind: str, name: str, request: dict) -> float:
    h = int(digest({"k": kind, "n": name, "r": request}, 8), 16)
    return float(40 + h % 260)


def _jsonable(obj: Any) -> Any:
    import json
    return json.loads(json.dumps(obj, default=str))


def exception_record(e: BaseException) -> dict:
    cls = type(e)
    return {"error_type": f"{cls.__module__}.{cls.__qualname__}", "error_args": _jsonable(list(e.args))}


def rebuild_exception(step: Step) -> BaseException:
    """The exception a recorded call raised, same type and args where possible."""
    raw = step.raw if isinstance(step.raw, dict) else {}
    path, args = raw.get("error_type"), raw.get("error_args", [])
    if path:
        mod, _, name = path.rpartition(".")
        try:
            cls = getattr(builtins, name) if mod == "builtins" else getattr(importlib.import_module(mod), name)
            if isinstance(cls, type) and issubclass(cls, BaseException):
                return cls(*args)
        except Exception:
            pass
    return ToolError(step.error or "failed")


SandboxSpec = Callable[[], Any] | bool | None


class Session:
    def __init__(
        self,
        run: Run,
        *,
        tools: dict[str, Tool] | None = None,
        model_factory: Callable[[str], ModelClient] | None = None,
        world: Any = None,
        tape: list[Step] | None = None,
        fork_at: int | None = None,
        override: dict | None = None,
        strict: bool = False,
        simulated_clock: bool = True,
    ):
        self.run = run
        self.tools = tools or {}
        self.model_factory = model_factory
        self.world = world
        self.tape = tape
        self.fork_at = fork_at
        self.override = override or {}
        self.strict = strict
        # Scripted models report how long a real model would take; tools get a plausible latency.
        self.scripted = simulated_clock
        # Replays and forks keep their own timeline: recorded latencies plus live ones.
        self.simulated = simulated_clock or tape is not None
        self.config = copy.deepcopy(run.config)
        self.config_forked = False  # True once a config override has taken effect
        self.live = tape is None
        self._t0 = time.perf_counter()
        self._sim_ms = 0.0
        self._models: dict[str, ModelClient] = {}
        self.open_streams: set = set()  # streams the SDK is still recording

    # ---- what agents written for Agent Flight call ------------------------------------

    def chat(self, messages: list[dict], tools: list[str] | None = None) -> dict:
        """Ask the configured model for its next message. Returns {"content", "tool_calls"}."""
        self.begin_step()
        cfg = self.config
        request = {
            "model": cfg.get("model"),
            "system": cfg.get("system_prompt", ""),
            "messages": copy.deepcopy(messages),
            "tools": list(tools or []),
        }
        return self.call("llm", cfg.get("model") or "model", request, lambda: self._model(request["model"]).complete(request))

    def tool(self, name: str, **args: Any) -> Any:
        if name not in self.tools:
            raise ToolError(f"unknown tool {name!r}")
        t = self.tools[name]
        self.begin_step()
        sandbox: SandboxSpec = (lambda: t.sandbox(self.world, **args)) if callable(t.sandbox) else t.sandbox
        return self.call("tool", name, {"args": args}, lambda: t.fn(self.world, **args),
                         side_effect=t.side_effect, sandbox=sandbox, wrap_errors=True)

    # ---- the general mechanism --------------------------------------------------------

    def now_ms(self) -> float:
        return self._sim_ms if self.simulated else (time.perf_counter() - self._t0) * 1000

    @property
    def next_index(self) -> int:
        return len(self.run.steps)

    def begin_step(self) -> None:
        """Call before building a request: a config fork takes effect at its step, so the
        request itself changes there and everything from it runs live."""
        i = self.next_index
        if not self.live and self.fork_at == i and self.override.get("type") == "config":
            self.config.update({k: v for k, v in self.override.get("config", {}).items() if v is not None})
            self.config_forked = True
            self.live = True

    def call(self, kind: str, name: str, request: dict, live: Callable[[], Any], *, side_effect: bool = False,
             sandbox: SandboxSpec = None, wrap_errors: bool = False) -> Any:
        """Record one call, or answer it from the tape.

        For kind "llm", `live()` returns {"message", "usage", "cost_usd"?, "latency_ms"?, "raw"?}
        and the step's response is the message. For tools, `live()` returns the result.
        Errors: tools wrapped as ToolError if `wrap_errors`, else re-raised as they were
        (on replay, rebuilt with the same type and args).
        """
        step, is_live = self.open_call(kind, name, request, side_effect=side_effect, wrap_errors=wrap_errors)
        if not is_live:
            return copy.deepcopy(step.response)
        fn = self._target(step, live, sandbox)
        started = time.perf_counter()
        try:
            out, error = fn(), None
        except Exception as e:  # the failure is part of the record
            out, error = None, e
        return self.close_call(step, out, error, started, wrap_errors=wrap_errors)

    async def acall(self, kind: str, name: str, request: dict, live: Callable[[], Any], *, side_effect: bool = False,
                    sandbox: SandboxSpec = None, wrap_errors: bool = False) -> Any:
        """`call` for async code: `live()` (and a sandbox) may return an awaitable."""
        step, is_live = self.open_call(kind, name, request, side_effect=side_effect, wrap_errors=wrap_errors)
        if not is_live:
            return copy.deepcopy(step.response)
        fn = self._target(step, live, sandbox)
        started = time.perf_counter()
        try:
            out = fn()
            if inspect.isawaitable(out):
                out = await out
            error = None
        except Exception as e:
            out, error = None, e
        return self.close_call(step, out, error, started, wrap_errors=wrap_errors)

    def open_call(self, kind: str, name: str, request: dict, *, side_effect: bool = False,
                  wrap_errors: bool = False) -> tuple[Step, bool]:
        """Start a step. Returns (step, live).

        Not live: the step was answered from the tape (or by a fork's override) and is
        complete; a recorded error is raised here. Live: the step holds its place on the
        tape now, so concurrent calls keep the order they started in, and the caller
        makes the call and finishes the step with `close_call`.
        """
        i = self.next_index
        step = Step(index=i, kind=kind, name=name, request=_jsonable(request), started_ms=self.now_ms(),
                    side_effect=side_effect)

        if not self.live:
            rec = self.tape[i] if i < len(self.tape) else None
            if rec is None or rec.signature != step.signature:
                info = _describe_divergence(i, rec, step)
                self.run.divergence = info
                if self.strict:
                    step.error = f"diverged: {info['reason']}"
                    self.run.steps.append(step)
                    raise Divergence(info)
                self.live = True  # loose replay: from here on, the agent runs live
            elif self.fork_at == i and self.override.get("type") == "response":
                step.response = copy.deepcopy(self.override.get("value"))
                step.source = "override"
                self.run.steps.append(step)
                self.live = True
                return step, False
            else:
                step.response = copy.deepcopy(rec.response)
                step.error, step.raw = rec.error, copy.deepcopy(rec.raw)
                step.latency_ms = rec.latency_ms
                step.tokens_in, step.tokens_out, step.cost_usd = rec.tokens_in, rec.tokens_out, rec.cost_usd
                step.source = "tape"
                self._advance(rec.latency_ms)
                self.run.steps.append(step)
                if rec.error:
                    if kind == "tool" and wrap_errors:
                        raise ToolError(rec.error)
                    raise rebuild_exception(rec)
                return step, False

        self.run.steps.append(step)
        return step, True

    def close_call(self, step: Step, out: Any, error: BaseException | None, started: float, *,
                   wrap_errors: bool = False) -> Any:
        """Finish a live step with what the call returned (or raised). Raises the error, if any."""
        hint: float | None = None
        if error is not None:
            step.error = f"{type(error).__name__}: {error}"
            step.raw = exception_record(error)
        elif step.kind == "llm":
            step.response = _jsonable(out["message"])
            usage = out.get("usage") or {}
            step.tokens_in, step.tokens_out = int(usage.get("input") or 0), int(usage.get("output") or 0)
            step.cost_usd = round(float(out.get("cost_usd") or 0.0), 6)
            step.raw = out.get("raw")
            hint = out.get("latency_ms")
        else:
            step.response = _jsonable(out)
        elapsed = (time.perf_counter() - started) * 1000
        if self.scripted and hint is not None:
            latency = float(hint)
        elif self.scripted and step.kind == "tool":
            latency = _sim_latency(step.kind, step.name, step.request)
        else:
            latency = elapsed
        step.latency_ms = round(latency, 1)
        self._advance(step.latency_ms)
        if error is not None:
            if step.kind == "tool" and wrap_errors:
                raise ToolError(step.error)
            raise error
        return copy.deepcopy(step.response) if step.kind == "llm" else out

    # ---- internals --------------------------------------------------------------------

    def _model(self, name: str) -> ModelClient:
        if name not in self._models:
            if self.model_factory is None:
                raise RuntimeError("this session has no model factory")
            self._models[name] = self.model_factory(name)
        return self._models[name]

    def _target(self, step: Step, live: Callable[[], Any], sandbox: SandboxSpec) -> Callable[[], Any]:
        """What actually runs for a live step: side-effect tools run their sandbox, or a stub,
        outside record mode."""
        if step.kind != "tool" or not step.side_effect or self.run.mode == "recorded":
            return live
        if sandbox is True:
            step.source = "sandbox"
            return live
        if callable(sandbox):
            step.source = "sandbox"
            return sandbox
        step.source = "stub"
        return lambda: {"stubbed": True, "note": "side-effect tool not run outside record mode"}

    def _advance(self, ms: float) -> None:
        self._sim_ms += ms


def _describe_divergence(i: int, rec: Step | None, new: Step) -> dict:
    if rec is None:
        return {"step": i, "reason": f"the tape ends at step {i}, but the agent made another call ({new.kind} {new.name})"}
    if rec.kind != new.kind or (new.kind == "tool" and rec.name != new.name):
        return {"step": i, "reason": f"expected {rec.kind} {rec.name}, the agent called {new.kind} {new.name}",
                "fields": ["kind" if rec.kind != new.kind else "name"]}
    changed = sorted(k for k in set(rec.request) | set(new.request) if rec.request.get(k) != new.request.get(k))
    what = "model call" if new.kind == "llm" else f"call to {new.name}"
    detail = f" ({rec.name} → {new.name})" if rec.name != new.name else ""
    return {"step": i, "reason": f"same {what} with a different request: {', '.join(changed)} changed{detail}",
            "fields": changed}
