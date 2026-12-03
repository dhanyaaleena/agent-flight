"""Connect an existing AI app to Agent Flight with a few lines.

    import agentflight

    client = agentflight.wrap(OpenAI())          # or Anthropic(), AsyncOpenAI(), AsyncAnthropic()

    @agentflight.tool                             # tool calls are recorded
    def get_order(order_id: str) -> dict: ...

    @agentflight.tool(side_effect=True)           # never re-run for real in replays/forks
    def issue_refund(order_id: str, amount: float) -> dict: ...

    @agentflight.agent("support-agent")           # each call is one run, sent to Agent Flight
    def answer(ticket: dict) -> str: ...

Outside a run, wrapped clients and tools behave exactly as before. Inside one, every call
is recorded; when a worker replays or forks the run, the same calls are answered from the
tape. See worker.py.

Works with the OpenAI SDK (and OpenAI-compatible clients) and the Anthropic SDK, sync or
async, streaming or not. Tools and agents may be `async def`.

Limits: tools should take and return JSON data (other values are recorded as strings).
"""

from __future__ import annotations

import asyncio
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
from . import anthropic_format as an
from . import openai_format as oa
from .model import Step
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
        for stream in list(session.open_streams):  # streams the app stopped reading
            stream._finish(complete=False)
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
        out = fn(*input["__call__"].get("args", []), **input["__call__"].get("kwargs", {}))
    else:
        out = fn(input)
    return _run_coro(out) if inspect.isawaitable(out) else out


_loop: asyncio.AbstractEventLoop | None = None


def _run_coro(coro: Any) -> Any:
    """Run an async agent for a worker. One loop for the process, so async clients whose
    connection pools outlive a job keep working on the next one."""
    global _loop
    if _loop is None or _loop.is_closed():
        _loop = asyncio.new_event_loop()
    return _loop.run_until_complete(coro)


def agent(name: str | Callable | None = None, *, checks: Callable[[Run], list[dict]] | None = None,
          outcome: Callable[[Run], dict] | None = None):
    """Make a function an agent: each call is recorded as a run, and workers can replay it.

    checks(run) -> [{"code", "step", "severity", "title", "detail"}] flags what went wrong.
    outcome(run) -> {...} says what the run did, for diffs and evalgate cases.
    """
    def deco(fn: Callable[..., Any]) -> Callable[..., Any]:
        nm = name if isinstance(name, str) else fn.__name__
        spec = AGENTS[nm] = SdkAgent(nm, fn, checks, outcome)

        if inspect.iscoroutinefunction(fn):
            @functools.wraps(fn)
            async def wrapper(*args: Any, **kwargs: Any) -> Any:
                if _current.get() is not None:
                    return await fn(*args, **kwargs)
                with run(nm, _call_input(args, kwargs)) as h:
                    h.output = await fn(*args, **kwargs)
                return h.output
        else:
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
    sandbox=other_fn that runs instead (it may be async for an async tool); otherwise the
    call is stubbed. Works on `def` and `async def` functions.
    """
    def deco(f: Callable[..., Any]) -> Callable[..., Any]:
        tool_name = name or f.__name__
        sig = inspect.signature(f)

        def prepare(args: tuple, kwargs: dict) -> tuple[dict, Any]:
            bound = sig.bind(*args, **kwargs)
            bound.apply_defaults()
            sb = (lambda: sandbox(*args, **kwargs)) if callable(sandbox) else sandbox
            return {"args": dict(bound.arguments)}, sb

        if inspect.iscoroutinefunction(f):
            @functools.wraps(f)
            async def wrapper(*args: Any, **kwargs: Any) -> Any:
                session = _current.get()
                if session is None:
                    return await f(*args, **kwargs)
                request, sb = prepare(args, kwargs)
                session.begin_step()
                return await session.acall("tool", tool_name, request, lambda: f(*args, **kwargs),
                                           side_effect=side_effect, sandbox=sb)
        else:
            @functools.wraps(f)
            def wrapper(*args: Any, **kwargs: Any) -> Any:
                session = _current.get()
                if session is None:
                    return f(*args, **kwargs)
                request, sb = prepare(args, kwargs)
                session.begin_step()
                return session.call("tool", tool_name, request, lambda: f(*args, **kwargs),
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


def _rebuild(data: Any, *type_paths: str | None) -> Any:
    """SDK objects from recorded JSON: the type the app got originally, so replays hand it the same thing."""
    for path in filter(None, type_paths):
        try:
            cls = _load_type(path)
            if hasattr(cls, "model_validate"):
                return cls.model_validate(data)
            from pydantic import TypeAdapter  # unions, e.g. Anthropic's stream events
            return TypeAdapter(cls).validate_python(data)
        except Exception:
            continue
    return data


@dataclass(frozen=True)
class _Provider:
    """How one model API maps to the canonical step shape."""
    name: str
    request: Callable[[dict], dict]               # create() kwargs -> canonical request
    message: Callable[[dict], dict]               # response -> canonical message
    usage: Callable[[dict], tuple[int, int] | None]
    from_message: Callable[..., dict]             # canonical message -> response payload
    patch: Callable[[dict, dict], dict]           # apply a forked config to create() kwargs
    assemble: Callable[[list[dict]], dict]        # stream chunks -> response payload
    split: Callable[[dict], list[dict]]           # response payload -> stream chunks
    response_type: str
    chunk_type: str


OPENAI = _Provider("openai", canonical_request, canonical_message, oa.usage, completion_from_message, patch_kwargs,
                   oa.assemble, oa.split, "openai.types.chat.ChatCompletion", "openai.types.chat.ChatCompletionChunk")
ANTHROPIC = _Provider("anthropic", an.canonical_request, an.canonical_message, an.usage, an.message_from_canonical,
                      an.patch_kwargs, an.assemble, an.split, "anthropic.types.Message",
                      "anthropic.types.RawMessageStreamEvent")


class _Call:
    """One model call inside a run: its canonical request, and how to record or rebuild its response."""

    def __init__(self, provider: _Provider, session: Session, kwargs: dict):
        session.begin_step()
        if session.config_forked:
            kwargs = provider.patch(kwargs, session.config)
        self.p, self.session, self.kwargs = provider, session, kwargs
        self.request = provider.request(kwargs)
        self.stream = bool(kwargs.get("stream"))
        self.model = self.request["model"] or "model"
        if not session.run.config:  # the first call tells us the agent's model and prompt
            session.run.config = {"model": self.request["model"], "system_prompt": self.request["system"]}
            session.config = copy.deepcopy(session.run.config)

    def open(self) -> tuple[Step, bool]:
        return self.session.open_call("llm", self.model, self.request)

    def out(self, data: dict, raw: dict) -> dict:
        message = self.p.message(data)
        tin, tout = self.p.usage(data) or (llm.estimate_tokens(self.request["messages"]), llm.estimate_tokens(message))
        return {"message": message, "usage": {"input": tin, "output": tout},
                "cost_usd": llm.price(self.request["model"], tin, tout), "raw": raw}

    def out_response(self, resp: Any) -> dict:
        data = to_plain(resp)
        return self.out(data, {"type": _type_path(resp), "data": data})

    def out_stream(self, chunks: list[dict], complete: bool) -> dict:
        data = self.p.assemble(chunks)
        raw: dict[str, Any] = {"type": self.p.response_type, "data": data, "stream": True}
        if not complete:
            raw["incomplete"] = True  # the app stopped reading before the stream ended
        return self.out(data, raw)

    def payload(self, step: Step) -> tuple[dict, str | None]:
        """The response a tape step stands for, as the provider's JSON."""
        raw = step.raw if isinstance(step.raw, dict) else {}
        if "data" in raw and step.source == "tape":
            return raw["data"], raw.get("type")
        return self.p.from_message(step.response, self.request["model"] or "", step.tokens_in, step.tokens_out), None

    def from_tape(self, step: Step) -> Any:
        data, type_path = self.payload(step)
        return _rebuild(data, type_path, self.p.response_type)

    def tape_chunks(self, step: Step) -> list[Any]:
        data, _ = self.payload(step)
        return [_rebuild(c, self.p.chunk_type) for c in self.p.split(data)]


class _Recording:
    """Records a live stream as the app reads it, without holding it up. The step is finished
    when the stream ends, fails, or is closed; if the app never finishes reading, at the end of the run."""

    def __init__(self, inner: Any, call: _Call, step: Step, started: float):
        self._inner, self._call, self._step, self._started = inner, call, step, started
        self._chunks: list[dict] = []
        self._done = False
        call.session.open_streams.add(self)

    def _take(self, chunk: Any) -> Any:
        self._chunks.append(to_plain(chunk))
        return chunk

    def _finish(self, error: BaseException | None = None, complete: bool = True) -> None:
        if self._done:
            return
        self._done = True
        self._call.session.open_streams.discard(self)
        out = None if error else self._call.out_stream(self._chunks, complete)
        try:
            self._call.session.close_call(self._step, out, error, self._started)
        except BaseException:
            pass  # the caller re-raises the original error

    def __getattr__(self, item: str) -> Any:
        return getattr(self._inner, item)


class _LiveStream(_Recording):
    def __iter__(self) -> "_LiveStream":
        return self

    def __next__(self) -> Any:
        if not hasattr(self, "_it"):
            self._it = iter(self._inner)
        try:
            return self._take(next(self._it))
        except StopIteration:
            self._finish()
            raise
        except Exception as e:
            self._finish(e)
            raise

    def close(self) -> None:
        self._finish(complete=False)
        self._inner.close()

    def __enter__(self) -> "_LiveStream":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


class _AsyncLiveStream(_Recording):
    def __aiter__(self) -> "_AsyncLiveStream":
        return self

    async def __anext__(self) -> Any:
        if not hasattr(self, "_it"):
            self._it = self._inner.__aiter__()
        try:
            return self._take(await self._it.__anext__())
        except StopAsyncIteration:
            self._finish()
            raise
        except Exception as e:
            self._finish(e)
            raise

    async def close(self) -> None:
        self._finish(complete=False)
        await self._inner.close()

    async def __aenter__(self) -> "_AsyncLiveStream":
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.close()


class _TapeStream:
    """A recorded stream, played back: the same content and tool calls, in fewer, larger chunks."""

    response = None

    def __init__(self, chunks: list[Any]):
        self._chunks = iter(chunks)

    def __iter__(self) -> "_TapeStream":
        return self

    def __next__(self) -> Any:
        return next(self._chunks)

    def __aiter__(self) -> "_TapeStream":
        return self

    async def __anext__(self) -> Any:
        try:
            return next(self._chunks)
        except StopIteration:
            raise StopAsyncIteration

    def close(self) -> Any:
        if _in_async_context():
            return _noop()
        return None

    def __enter__(self) -> "_TapeStream":
        return self

    def __exit__(self, *exc: Any) -> None:
        pass

    async def __aenter__(self) -> "_TapeStream":
        return self

    async def __aexit__(self, *exc: Any) -> None:
        pass


async def _noop() -> None:
    return None


def _in_async_context() -> bool:
    try:
        asyncio.get_running_loop()
        return True
    except RuntimeError:
        return False


def _create(provider: _Provider, create: Callable[..., Any], kwargs: dict) -> Any:
    session = _current.get()
    if session is None:
        return create(**kwargs)
    call = _Call(provider, session, kwargs)
    step, live = call.open()
    if not live:
        return _TapeStream(call.tape_chunks(step)) if call.stream else call.from_tape(step)
    started = time.perf_counter()
    try:
        resp = create(**call.kwargs)
    except Exception as e:
        session.close_call(step, None, e, started)  # records the failure, then raises it
        raise
    if call.stream:
        return _LiveStream(resp, call, step, started)
    session.close_call(step, call.out_response(resp), None, started)
    return resp


async def _acreate(provider: _Provider, create: Callable[..., Any], kwargs: dict) -> Any:
    session = _current.get()
    if session is None:
        return await create(**kwargs)
    call = _Call(provider, session, kwargs)
    step, live = call.open()
    if not live:
        return _TapeStream(call.tape_chunks(step)) if call.stream else call.from_tape(step)
    started = time.perf_counter()
    try:
        resp = await create(**call.kwargs)
    except Exception as e:
        session.close_call(step, None, e, started)
        raise
    if call.stream:
        return _AsyncLiveStream(resp, call, step, started)
    session.close_call(step, call.out_response(resp), None, started)
    return resp


class _Proxy:
    """Stands in for an SDK object, overriding some attributes and passing the rest through."""

    def __init__(self, inner: Any, **overrides: Any):
        self._inner = inner
        self.__dict__.update(overrides)

    def __getattr__(self, item: str) -> Any:
        return getattr(self._inner, item)


class _Create(_Proxy):
    def __init__(self, inner: Any, provider: _Provider, is_async: bool):
        super().__init__(inner)
        self._provider, self._async = provider, is_async

    def create(self, **kwargs: Any) -> Any:
        if self._async:
            return _acreate(self._provider, self._inner.create, kwargs)
        return _create(self._provider, self._inner.create, kwargs)


class _AnthropicMessages(_Create):
    def stream(self, **kwargs: Any) -> Any:
        """`client.messages.stream(...)`: the SDK's stream helper, fed by a recorded create(stream=True)."""
        if kwargs.get("output_format") is not None:
            log.warning("agentflight: messages.stream(output_format=...) isn't recorded yet")
            return self._inner.stream(**kwargs)
        from anthropic import NOT_GIVEN
        from anthropic.lib.streaming import AsyncMessageStreamManager, MessageStreamManager
        kwargs.pop("output_format", None)
        if self._async:
            return AsyncMessageStreamManager(self.create(**kwargs, stream=True), output_format=NOT_GIVEN)
        return MessageStreamManager(lambda: self.create(**kwargs, stream=True), output_format=NOT_GIVEN)


def _is_async(resource: Any) -> bool:
    return type(resource).__name__.startswith("Async") or inspect.iscoroutinefunction(getattr(resource, "create", None))


def wrap(client: Any) -> Any:
    """Record a model client's calls. Supports, sync or async, streaming or not:

    - OpenAI SDK and OpenAI-compatible clients (Ollama, vLLM, Groq, Together, OpenRouter):
      `client.chat.completions.create(...)`
    - Anthropic SDK: `client.messages.create(...)` and `client.messages.stream(...)`
    """
    if hasattr(client, "chat") and hasattr(client.chat, "completions"):
        comp = client.chat.completions
        return _Proxy(client, chat=_Proxy(client.chat, completions=_Create(comp, OPENAI, _is_async(comp))))
    if hasattr(client, "messages") and hasattr(client.messages, "create"):
        msgs = client.messages
        return _Proxy(client, messages=_AnthropicMessages(msgs, ANTHROPIC, _is_async(msgs)))
    raise TypeError("agentflight.wrap() supports OpenAI-style clients (client.chat.completions) "
                    "and Anthropic clients (client.messages)")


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
