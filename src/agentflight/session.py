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
"""

from __future__ import annotations

import copy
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


class Session:
    def __init__(
        self,
        run: Run,
        *,
        tools: dict[str, Tool],
        model_factory: Callable[[str], ModelClient],
        world: Any = None,
        tape: list[Step] | None = None,
        fork_at: int | None = None,
        override: dict | None = None,
        strict: bool = False,
        simulated_clock: bool = True,
    ):
        self.run = run
        self.tools = tools
        self.model_factory = model_factory
        self.world = world
        self.tape = tape
        self.fork_at = fork_at
        self.override = override or {}
        self.strict = strict
        self.simulated = simulated_clock
        self.config = copy.deepcopy(run.config)
        self.live = tape is None
        self._t0 = time.perf_counter()
        self._sim_ms = 0.0
        self._models: dict[str, ModelClient] = {}

    # ---- what agents call -------------------------------------------------------------

    def chat(self, messages: list[dict], tools: list[str] | None = None) -> dict:
        """Ask the configured model for its next message. Returns {"content", "tool_calls"}."""
        self._before_step()
        cfg = self.config
        request = {
            "model": cfg.get("model"),
            "system": cfg.get("system_prompt", ""),
            "messages": copy.deepcopy(messages),
            "tools": list(tools or []),
        }
        return self._step("llm", cfg.get("model") or "model", request)

    def tool(self, name: str, **args: Any) -> Any:
        if name not in self.tools:
            raise ToolError(f"unknown tool {name!r}")
        self._before_step()
        return self._step("tool", name, {"args": args}, self.tools[name])

    # ---- clock ------------------------------------------------------------------------

    def now_ms(self) -> float:
        return self._sim_ms if self.simulated else (time.perf_counter() - self._t0) * 1000

    # ---- internals --------------------------------------------------------------------

    def _before_step(self) -> None:
        """A config fork takes effect at its step: the request itself changes, so go live."""
        i = len(self.run.steps)
        if not self.live and self.fork_at == i and self.override.get("type") == "config":
            self.config.update({k: v for k, v in self.override.get("config", {}).items() if v is not None})
            self.live = True

    def _model(self, name: str) -> ModelClient:
        if name not in self._models:
            self._models[name] = self.model_factory(name)
        return self._models[name]

    def _step(self, kind: str, name: str, request: dict, tool: Tool | None = None) -> Any:
        i = len(self.run.steps)
        step = Step(index=i, kind=kind, name=name, request=request, started_ms=self.now_ms(),
                    side_effect=bool(tool and tool.side_effect))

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
                return copy.deepcopy(step.response)
            else:
                step.response = copy.deepcopy(rec.response)
                step.error = rec.error
                step.latency_ms = rec.latency_ms
                step.tokens_in, step.tokens_out, step.cost_usd = rec.tokens_in, rec.tokens_out, rec.cost_usd
                step.source = "tape"
                self._advance(rec.latency_ms)
                self.run.steps.append(step)
                if rec.error:
                    raise ToolError(rec.error)
                return copy.deepcopy(rec.response)

        return self._live(step, tool)

    def _live(self, step: Step, tool: Tool | None) -> Any:
        sandboxed = self.run.mode != "recorded"
        started = time.perf_counter()
        hint: float | None = None
        try:
            if step.kind == "llm":
                out = self._model(step.name).complete(step.request)
                step.response = out["message"]
                usage = out.get("usage") or {}
                step.tokens_in, step.tokens_out = int(usage.get("input", 0)), int(usage.get("output", 0))
                step.cost_usd = round(float(out.get("cost_usd", 0.0)), 6)
                hint = out.get("latency_ms")
            else:
                args = step.request["args"]
                fn: Callable[..., Any] | None = tool.fn
                if tool.side_effect and sandboxed:
                    if tool.sandbox is True:
                        step.source = "sandbox"
                    elif callable(tool.sandbox):
                        fn, step.source = tool.sandbox, "sandbox"
                    else:
                        fn, step.source = None, "stub"
                step.response = fn(self.world, **args) if fn else {"stubbed": True, "note": "side-effect tool not run outside record mode"}
        except Exception as e:  # the failure is part of the record
            step.error = f"{type(e).__name__}: {e}"
        elapsed = (time.perf_counter() - started) * 1000
        if self.simulated and hint is not None:
            latency = float(hint)  # scripted models say how long a real one would take
        elif self.simulated and step.kind == "tool":
            latency = _sim_latency(step.kind, step.name, step.request)
        else:
            latency = elapsed
        step.latency_ms = round(latency, 1)
        self._advance(step.latency_ms)
        self.run.steps.append(step)
        if step.error:
            if step.kind == "tool":
                raise ToolError(step.error)
            raise RuntimeError(step.error)
        return copy.deepcopy(step.response)

    def _advance(self, ms: float) -> None:
        self._sim_ms += ms


def _describe_divergence(i: int, rec: Step | None, new: Step) -> dict:
    if rec is None:
        return {"step": i, "reason": f"the tape ends at step {i}, but the agent made another call ({new.kind} {new.name})"}
    if rec.kind != new.kind or rec.name != new.name:
        return {"step": i, "reason": f"expected {rec.kind} {rec.name}, the agent called {new.kind} {new.name}"}
    changed = sorted(k for k in set(rec.request) | set(new.request) if rec.request.get(k) != new.request.get(k))
    return {"step": i, "reason": f"same {new.kind} call ({new.name}) with a different request: {', '.join(changed)} changed",
            "fields": changed}
