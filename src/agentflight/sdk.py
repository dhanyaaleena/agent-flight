"""Connect an existing AI app to Agent Flight with a few lines.

    import agentflight

    client = agentflight.wrap(OpenAI())          # model calls are recorded

    @agentflight.tool                             # tool calls are recorded
    def get_order(order_id: str) -> dict: ...

    @agentflight.tool(side_effect=True)           # never re-run for real in replays/forks
    def issue_refund(order_id: str, amount: float) -> dict: ...

    @agentflight.agent("support-agent")           # each call is one run, sent to Agent Flight
    def answer(ticket: dict) -> str: ...

Outside a run, wrapped clients and tools behave exactly as before. Inside one, every call
is recorded; when a worker replays or forks the run, the same calls are answered from the
tape. See worker.py.

Limits: sync code only, OpenAI-compatible chat completions without streaming, and tools
should take and return JSON data (other values are recorded as strings).
"""

from __future__ import annotations

import atexit
import contextvars
import copy
import functools
import importlib
import inspect
import logging
import os
import queue
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Iterator

import httpx

from . import llm
from .agents import finish, run_entry
from .model import Run, new_id
from .openai_format import canonical_message, canonical_request, completion_from_message, patch_kwargs, to_plain
from .session import Session, _jsonable

log = logging.getLogger("agentflight")

_current: contextvars.ContextVar[Session | None] = contextvars.ContextVar("agentflight_session", default=None)


# ---- configuration and transport --------------------------------------------------------

class _Transport:
    """Sends finished runs to the server on a background thread, so the app never waits."""

    def __init__(self, url: str, api_key: str | None, http: httpx.Client | None = None):
        self.url = url.rstrip("/")
        self.headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.http = http or httpx.Client(timeout=10)
        self.q: queue.Queue = queue.Queue()
        threading.Thread(target=self._loop, name="agentflight-upload", daemon=True).start()

    def send(self, run: dict) -> None:
        self.q.put(run)

    def _loop(self) -> None:
        while True:
            run = self.q.get()
            for attempt in range(3):
                try:
                    self.http.post(f"{self.url}/api/runs", json=run, headers=self.headers).raise_for_status()
                    break
                except Exception as e:
                    if attempt == 2:
                        log.warning("agentflight: couldn't upload run %s: %s", run.get("id"), e)
                    time.sleep(0.5 * (attempt + 1))
            self.q.task_done()

    def flush(self, timeout: float = 5.0) -> None:
        end = time.time() + timeout
        while self.q.unfinished_tasks and time.time() < end:
            time.sleep(0.02)


_state: dict[str, Any] = {"transport": None, "sink": None, "redact": None, "enabled": True, "inited": False}


def init(url: str | None = None, *, api_key: str | None = None, enabled: bool | None = None,
         redact: Callable[[dict], dict] | None = None, sink: Callable[[dict], None] | None = None,
         prices: dict[str, tuple[float, float]] | None = None, http: httpx.Client | None = None) -> None:
    """Configure where runs go. All optional; env vars AGENTFLIGHT_URL / AGENTFLIGHT_API_KEY work too.

    redact: called on each run (as a dict) before it leaves the process; strip personal data here.
    sink:   send runs somewhere else instead (a list in tests, a queue, a file).
    prices: {model: (usd per 1M input tokens, usd per 1M output tokens)} so cost shows up.
    """
    if enabled is None:
        enabled = os.environ.get("AGENTFLIGHT_DISABLED", "") not in ("1", "true")
    _state.update(enabled=enabled, redact=redact, sink=sink, inited=True, transport=None)
    if prices:
        llm.PRICES.update(prices)
    if enabled and sink is None:
        _state["transport"] = _Transport(url or os.environ.get("AGENTFLIGHT_URL", "http://127.0.0.1:7400"),
                                         api_key or os.environ.get("AGENTFLIGHT_API_KEY"), http)


def flush(timeout: float = 5.0) -> None:
    """Wait for queued runs to upload. Called automatically at exit."""
    if _state["transport"]:
        _state["transport"].flush(timeout)


atexit.register(flush)


def _send(run: Run) -> None:
    if not _state["inited"]:
        init()
    if not _state["enabled"]:
        return
    data = run.to_dict()
    if _state["redact"]:
        data = _state["redact"](data)
    if _state["sink"]:
        _state["sink"](data)
    elif _state["transport"]:
        _state["transport"].send(data)


# ---- runs and agents ----------------------------------------------------------------------

@dataclass
class SdkAgent:
    name: str
    fn: Callable[..., Any]  # the undecorated function
    checks: Callable[[Run], list[dict]] | None = None
    outcome: Callable[[Run], dict] | None = None


AGENTS: dict[str, SdkAgent] = {}


class RunHandle:
    def __init__(self, run: Run):
        self.run = run
        self.output: Any = None

    @property
    def id(self) -> str:
        return self.run.id


def current_session() -> Session | None:
    return _current.get()


@contextmanager
def run(agent: str, input: Any = None, *, config: dict | None = None, label: str | None = None) -> Iterator[RunHandle]:
    """Record everything inside the block as one run. Set `handle.output` to what the agent answered."""
    if _current.get() is not None:  # already inside a run (or a worker's replay): record into that one
        yield RunHandle(_current.get().run)
        return
    r = Run(id=new_id(), agent=agent, input=_jsonable(input), config=config or {}, started_at=time.time(), label=label)
    session = Session(r, simulated_clock=False)
    token = _current.set(session)
    handle = RunHandle(r)
    try:
        yield handle
        r.status, r.output = "ok", _jsonable(handle.output)
    except Exception as e:
        r.status, r.error = "error", f"{type(e).__name__}: {e}"
        raise
    finally:
        _current.reset(token)
        spec = AGENTS.get(agent)
        finish(r, session, spec.checks if spec else None, spec.outcome if spec else None)
        try:
            _send(r)
        except Exception as e:  # recording must never break the app
            log.warning("agentflight: couldn't send run %s: %s", r.id, e)


def _call_input(args: tuple, kwargs: dict) -> Any:
    return args[0] if len(args) == 1 and not kwargs else {"__call__": {"args": list(args), "kwargs": kwargs}}


def _invoke(fn: Callable[..., Any], input: Any) -> Any:
    if isinstance(input, dict) and "__call__" in input:
        return fn(*input["__call__"].get("args", []), **input["__call__"].get("kwargs", {}))
    return fn(input)


def agent(name: str | Callable | None = None, *, checks: Callable[[Run], list[dict]] | None = None,
          outcome: Callable[[Run], dict] | None = None):
    """Make a function an agent: each call is recorded as a run, and workers can replay it.

    checks(run) -> [{"code", "step", "severity", "title", "detail"}] flags what went wrong.
    outcome(run) -> {...} says what the run did, for diffs and evalgate cases.
    """
    def deco(fn: Callable[..., Any]) -> Callable[..., Any]:
        nm = name if isinstance(name, str) else fn.__name__
        spec = AGENTS[nm] = SdkAgent(nm, fn, checks, outcome)

        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            if _current.get() is not None:
                return fn(*args, **kwargs)
            with run(nm, _call_input(args, kwargs)) as h:
                h.output = fn(*args, **kwargs)
            return h.output

        wrapper.__agentflight__ = spec  # type: ignore[attr-defined]
        return wrapper

    return deco(name) if callable(name) else deco


def tool(fn: Callable | None = None, *, name: str | None = None, side_effect: bool = False,
         sandbox: Callable[..., Any] | bool | None = None):
    """Record calls to this function as tool steps.

    side_effect=True: in replays and forks it is not run for real. With sandbox=True the
    function itself runs (use when it's safe, e.g. it only writes to a test double); with
    sandbox=other_fn that runs instead; otherwise the call is stubbed.
    """
    def deco(f: Callable[..., Any]) -> Callable[..., Any]:
        tool_name = name or f.__name__
        sig = inspect.signature(f)

        @functools.wraps(f)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            session = _current.get()
            if session is None:
                return f(*args, **kwargs)
            bound = sig.bind(*args, **kwargs)
            bound.apply_defaults()
            session.begin_step()
            sb = (lambda: sandbox(*args, **kwargs)) if callable(sandbox) else sandbox
            return session.call("tool", tool_name, {"args": dict(bound.arguments)}, lambda: f(*args, **kwargs),
                                side_effect=side_effect, sandbox=sb)

        wrapper.__agentflight_tool__ = {"name": tool_name, "side_effect": side_effect}  # type: ignore[attr-defined]
        return wrapper

    return deco(fn) if fn is not None else deco


# ---- model clients ---------------------------------------------------------------------------

def _type_path(obj: Any) -> str:
    cls = type(obj)
    return f"{cls.__module__}.{cls.__qualname__}"


def _load_type(path: str) -> Any:
    mod, _, name = path.rpartition(".")
    return getattr(importlib.import_module(mod), name)


def _completion_object(data: dict, type_path: str | None) -> Any:
    for path in filter(None, [type_path, "openai.types.chat.ChatCompletion"]):
        try:
            return _load_type(path).model_validate(data)
        except Exception:
            continue
    return data


_warned_stream = False


def _recorded_create(create: Callable[..., Any], kwargs: dict) -> Any:
    global _warned_stream
    session = _current.get()
    if session is None:
        return create(**kwargs)
    if kwargs.get("stream"):
        if not _warned_stream:
            log.warning("agentflight: streaming calls aren't recorded yet")
            _warned_stream = True
        return create(**kwargs)

    session.begin_step()
    if session.config_forked:
        kwargs = patch_kwargs(kwargs, session.config)
    request = canonical_request(kwargs)
    if not session.run.config:  # the first call tells us the agent's model and prompt
        session.run.config = {"model": request["model"], "system_prompt": request["system"]}
        session.config = copy.deepcopy(session.run.config)
    holder: dict[str, Any] = {}

    def live() -> dict:
        resp = create(**kwargs)
        holder["resp"] = resp
        data = to_plain(resp)
        usage = data.get("usage") or {}
        tin, tout = int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0)
        return {"message": canonical_message(data), "usage": {"input": tin, "output": tout},
                "cost_usd": llm.price(request["model"], tin, tout), "raw": {"type": _type_path(resp), "data": data}}

    session.call("llm", request["model"] or "model", request, live)
    step = session.run.steps[-1]
    if "resp" in holder and step.source == "live":
        return holder["resp"]
    if isinstance(step.raw, dict) and "data" in step.raw:
        return _completion_object(step.raw["data"], step.raw.get("type"))
    return _completion_object(completion_from_message(step.response, request["model"]), None)


class _Completions:
    def __init__(self, inner: Any):
        self._inner = inner

    def create(self, **kwargs: Any) -> Any:
        return _recorded_create(self._inner.create, kwargs)

    def __getattr__(self, item: str) -> Any:
        return getattr(self._inner, item)


class _Chat:
    def __init__(self, inner: Any):
        self._inner = inner
        self.completions = _Completions(inner.completions)

    def __getattr__(self, item: str) -> Any:
        return getattr(self._inner, item)


class _Client:
    def __init__(self, inner: Any):
        self._inner = inner
        self.chat = _Chat(inner.chat)

    def __getattr__(self, item: str) -> Any:
        return getattr(self._inner, item)


def wrap(client: Any) -> Any:
    """Record `client.chat.completions.create(...)` calls. Works with the OpenAI SDK and any
    OpenAI-compatible client (Ollama, vLLM, Groq, Together, OpenRouter...)."""
    if hasattr(client, "chat") and hasattr(client.chat, "completions"):
        return _Client(client)
    raise TypeError("agentflight.wrap() supports OpenAI-style clients (client.chat.completions.create)")


# ---- replaying recorded runs (used by the worker) --------------------------------------------

def execute(agent_name: str, original: Run, *, kind: str, against: str = "recorded", config: dict | None = None,
            at: int | None = None, override: dict | None = None, label: str | None = None) -> Run:
    """Replay or fork a recorded run of an SDK agent in this process."""
    spec = AGENTS.get(agent_name)
    if spec is None:
        raise KeyError(f"no agent named {agent_name!r} in this process; known: {sorted(AGENTS)}")

    def entry(session: Session, input: Any) -> Any:
        token = _current.set(session)
        try:
            return _jsonable(_invoke(spec.fn, input))
        finally:
            _current.reset(token)

    common = dict(checks=spec.checks, outcome=spec.outcome, tape=original.steps, parent_id=original.id)
    if kind == "replay" and against == "recorded":
        return run_entry(agent_name, entry, original.input, original.config, strict=True, mode="replay", **common)
    if kind == "replay":
        ov = {"type": "config", "config": config} if config else None
        return run_entry(agent_name, entry, original.input, original.config, fork_at=0 if ov else None, override=ov,
                         mode="replay", label="replay vs current", **common)
    if kind == "fork":
        if at is None or not 0 <= at < len(original.steps):
            raise ValueError(f"step {at} is not on this run's tape")
        return run_entry(agent_name, entry, original.input, original.config, fork_at=at, override=override,
                         mode="fork", label=label, **common)
    raise ValueError(f"unknown job kind {kind!r}")
