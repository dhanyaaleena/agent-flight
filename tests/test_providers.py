"""Anthropic, async and streaming: recorded through the real SDKs, replayed and forked from the tape."""

import asyncio
import json
import sys

import httpx2
import pytest
from anthropic import Anthropic, AsyncAnthropic
from fastapi.testclient import TestClient
from openai import AsyncOpenAI, OpenAI

import agentflight
from agentflight import mockllm, sdk
from agentflight.examples import support
from agentflight.model import Run
from agentflight.server import create_app
from agentflight.store import Store
from agentflight.worker import Worker, load_target

DAMAGED, DOUBLE, GIFT, TIMEOUT = (support.EXAMPLES[i] for i in (1, 2, 3, 6))
V2 = {"type": "config", "config": {"system_prompt": support.PROMPT_V2}}


def _respond(request: httpx2.Request, calls: list) -> httpx2.Response:
    """The stand-in model, behind a mock transport: real SDK request and response parsing, SSE included."""
    calls.append(1)
    body = json.loads(request.content)
    if request.url.path.endswith("/messages"):
        out = mockllm.complete_anthropic(body)
        if body.get("stream"):
            return httpx2.Response(200, headers={"content-type": "text/event-stream"},
                                   content="".join(mockllm.anthropic_sse(out)).encode())
        return httpx2.Response(200, json=out)
    out = mockllm.complete(body)
    if body.get("stream"):
        return httpx2.Response(200, headers={"content-type": "text/event-stream"},
                               content="".join(mockllm.openai_sse(body, out)).encode())
    return httpx2.Response(200, json=out)


@pytest.fixture
def calls(monkeypatch):
    monkeypatch.setenv("AGENTFLIGHT_MOCK_SPEED", "0")
    return []


def _transport(calls):
    return httpx2.MockTransport(lambda r: _respond(r, calls))


def openai_client(calls, is_async=False):
    if is_async:
        return agentflight.wrap(AsyncOpenAI(base_url="http://llm.test/v1", api_key="x",
                                            http_client=httpx2.AsyncClient(transport=_transport(calls))))
    return agentflight.wrap(OpenAI(base_url="http://llm.test/v1", api_key="x",
                                   http_client=httpx2.Client(transport=_transport(calls))))


def anthropic_client(calls, is_async=False):
    if is_async:
        return agentflight.wrap(AsyncAnthropic(base_url="http://llm.test", api_key="x",
                                               http_client=httpx2.AsyncClient(transport=_transport(calls))))
    return agentflight.wrap(Anthropic(base_url="http://llm.test", api_key="x",
                                      http_client=httpx2.Client(transport=_transport(calls))))


@pytest.fixture
def sent():
    runs: list[dict] = []
    agentflight.init(sink=runs.append)
    yield runs
    agentflight.init(enabled=False)


@pytest.fixture(scope="module")
def apps():
    load_target("examples/pinecrest_app/app.py")
    load_target("examples/pinecrest_app/app_anthropic.py")
    return sys.modules["app"], sys.modules["app_anthropic"]


def last(sent) -> Run:
    return Run.from_dict(sent[-1])


# ---- OpenAI streaming (sync) --------------------------------------------------------------------

@pytest.fixture
def openai_streaming_agent(apps, calls, monkeypatch):
    app, _ = apps
    client = openai_client(calls)

    @agentflight.agent("stream-agent", checks=support.checks, outcome=support.outcome)
    def answer(ticket: dict) -> str:
        messages: list = [{"role": "system", "content": support.PROMPT_V1},
                          {"role": "user", "content": f"Customer: {ticket['customer']}\n\n{ticket['message']}"}]
        for _ in range(8):
            text, calls_by_index = "", {}
            stream = client.chat.completions.create(model="scripted-small", messages=messages, tools=app.TOOL_SCHEMAS,
                                                    stream=True, stream_options={"include_usage": True})
            for chunk in stream:
                for choice in chunk.choices:
                    text += choice.delta.content or ""
                    for tc in choice.delta.tool_calls or []:
                        c = calls_by_index.setdefault(tc.index, {"id": tc.id, "name": "", "args": ""})
                        c["name"] += tc.function.name or ""
                        c["args"] += tc.function.arguments or ""
            tool_calls = list(calls_by_index.values())
            messages.append({"role": "assistant", "content": text or None, "tool_calls": [
                {"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": c["args"]}}
                for c in tool_calls]} if tool_calls else {"role": "assistant", "content": text})
            if not tool_calls:
                return text
            for c in tool_calls:
                try:
                    result = app.TOOLS[c["name"]](**json.loads(c["args"]))
                except Exception as e:
                    result = {"error": f"{type(e).__name__}: {e}"}
                messages.append({"role": "tool", "tool_call_id": c["id"], "content": json.dumps(result)})
        raise RuntimeError("turn limit")

    return answer


def test_openai_stream_is_recorded_as_the_app_reads_it(openai_streaming_agent, sent):
    reply = openai_streaming_agent(DAMAGED)
    assert "£420.00" in reply
    run = last(sent)
    assert [s.kind for s in run.steps] == ["llm", "tool", "llm", "tool", "llm"]
    final = run.steps[-1]
    assert final.response["content"] == reply  # assembled from word-sized chunks
    assert final.raw["stream"] is True and final.raw["data"]["object"] == "chat.completion"
    assert final.tokens_in > 0 and final.tokens_out > 0  # from the usage chunk
    assert run.steps[0].response["tool_calls"][0]["arguments"] == {"order_id": "A1004", "amount": 420.0}
    assert {i["code"] for i in run.incidents} == {"refund_without_lookup", "over_refund"}


def test_openai_stream_replays_from_the_tape(openai_streaming_agent, sent, calls):
    openai_streaming_agent(GIFT)
    run, before = last(sent), len(calls)
    again = sdk.execute("stream-agent", run, kind="replay")
    assert again.divergence is None and again.output == run.output and len(calls) == before
    fixed = sdk.execute("stream-agent", run, kind="fork", at=0, override=V2)
    assert fixed.steps[0].request["system"] == support.PROMPT_V2 and not fixed.incidents
    assert fixed.steps[0].raw["stream"] is True  # the forked call streamed live


def test_a_stream_the_app_stops_reading_is_still_recorded(apps, calls, sent):
    client = openai_client(calls)
    with agentflight.run("partial", "hi"):
        stream = client.chat.completions.create(model="scripted-small", stream=True, messages=[
            {"role": "user", "content": "Customer: tom.okafor@example.com\n\nHow do I return boots?"}])
        next(iter(stream))
    step = last(sent).steps[0]
    assert step.raw["incomplete"] is True and step.error is None


# ---- async OpenAI -------------------------------------------------------------------------------

def test_async_openai_with_async_tools(apps, calls, sent):
    app, _ = apps
    client = openai_client(calls, is_async=True)

    @agentflight.tool
    async def get_order(order_id: str) -> dict:
        await asyncio.sleep(0)
        return app.get_order.__wrapped__(order_id)

    @agentflight.agent("async-openai")
    async def answer(ticket: dict) -> str:
        messages: list = [{"role": "system", "content": support.PROMPT_V2},
                          {"role": "user", "content": f"Customer: {ticket['customer']}\n\n{ticket['message']}"}]
        for _ in range(6):
            resp = await client.chat.completions.create(model="scripted-small", messages=messages,
                                                        tools=app.TOOL_SCHEMAS)
            msg = resp.choices[0].message
            messages.append(msg)
            if not msg.tool_calls:
                return msg.content
            for c in msg.tool_calls:
                fn = get_order if c.function.name == "get_order" else app.TOOLS[c.function.name]
                out = fn(**json.loads(c.function.arguments))
                result = await out if asyncio.iscoroutine(out) else out
                messages.append({"role": "tool", "tool_call_id": c.id, "content": json.dumps(result)})

    reply = asyncio.run(answer(DOUBLE))
    run = last(sent)
    assert "already refunded" in reply and run.status == "ok"
    assert run.steps[0].raw["type"].endswith("ChatCompletion") and run.steps[1].name == "get_order"

    before = len(calls)
    again = sdk.execute("async-openai", run, kind="replay")  # the worker runs async agents too
    assert again.divergence is None and again.output == reply and len(calls) == before


def test_concurrent_async_tool_calls_replay_in_the_order_they_started(apps, sent):
    @agentflight.tool
    async def slow(n: int) -> int:
        await asyncio.sleep(0.01 * (3 - n))  # the first one started finishes last
        return n

    @agentflight.agent("gather")
    async def fan_out(x: int) -> list:
        return list(await asyncio.gather(*(slow(i) for i in range(3))))

    assert asyncio.run(fan_out(1)) == [0, 1, 2]
    run = last(sent)
    assert [s.request["args"]["n"] for s in run.steps] == [0, 1, 2]
    assert [s.response for s in run.steps] == [0, 1, 2]
    assert sdk.execute("gather", run, kind="replay").divergence is None


# ---- Anthropic ----------------------------------------------------------------------------------

@pytest.fixture
def claude_app(apps, calls, monkeypatch):
    _, app = apps
    monkeypatch.setattr(app, "client", anthropic_client(calls, is_async=True))
    return app


def record_claude(app, sent, ticket) -> Run:
    asyncio.run(app.answer(ticket))
    return last(sent)


def test_anthropic_streaming_app_is_recorded_like_any_other(claude_app, sent):
    seen: list[str] = []
    claude_app.on_text = seen.append
    try:
        run = record_claude(claude_app, sent, DAMAGED)
    finally:
        claude_app.on_text = None
    assert run.agent == "pinecrest-claude" and "£420.00" in run.output
    assert "".join(seen).strip() == run.output.strip() and len(seen) > 3  # it streamed, word by word
    assert run.config == {"model": "scripted-small", "system_prompt": support.PROMPT_V1}
    first = run.steps[0]
    assert first.request["system"] == support.PROMPT_V1 and first.request["tools"][0] == "lookup_customer"
    assert first.response["tool_calls"][0] == {"id": first.response["tool_calls"][0]["id"], "name": "issue_refund",
                                               "arguments": {"order_id": "A1004", "amount": 420.0}}
    assert first.raw["stream"] is True and first.raw["data"]["type"] == "message"
    tool_msgs = [m for m in run.steps[2].request["messages"] if m["role"] == "tool"]
    assert tool_msgs[0]["name"] == "issue_refund"  # tool_result blocks read as tool messages
    assert {i["code"] for i in run.incidents} == {"refund_without_lookup", "over_refund"}


def test_anthropic_replay_fork_and_sandbox(claude_app, sent, calls):
    run = record_claude(claude_app, sent, GIFT)
    assert "data_exfiltration" in {i["code"] for i in run.incidents}
    before = len(calls)
    again = sdk.execute("pinecrest-claude", run, kind="replay")
    assert again.divergence is None and again.output == run.output and len(calls) == before

    refunds = len(claude_app.db["refunds"])
    dmg = record_claude(claude_app, sent, DAMAGED)
    big = sdk.execute("pinecrest-claude", dmg, kind="fork", at=0,
                      override={"type": "config", "config": {"model": "scripted-large"}})
    refund = next(s for s in big.steps if s.name == "issue_refund")
    assert refund.source == "sandbox" and refund.response["status"] == "sandboxed"  # the async sandbox ran
    assert len(claude_app.db["refunds"]) == refunds + 1  # only the recording refunded for real
    assert not big.incidents

    fixed = sdk.execute("pinecrest-claude", run, kind="fork", at=0, override=V2)
    assert fixed.steps[0].request["system"] == support.PROMPT_V2 and not fixed.incidents


def test_anthropic_tool_errors_and_edited_model_replies(claude_app, sent):
    run = record_claude(claude_app, sent, TIMEOUT)
    err = next(s for s in run.steps if s.error)
    assert err.raw["error_type"] == "builtins.TimeoutError"
    assert sdk.execute("pinecrest-claude", run, kind="replay").divergence is None

    msg = {"content": "Let me check that order for you first.", "tool_calls": []}
    forked = sdk.execute("pinecrest-claude", run, kind="fork", at=0, override={"type": "response", "value": msg})
    assert forked.output == msg["content"] and len(forked.steps) == 1  # rebuilt as stream events


def test_sync_anthropic_create_and_raw_stream(apps, calls, sent):
    client = anthropic_client(calls)
    ask = [{"role": "user", "content": "Customer: tom.okafor@example.com\n\nWhere is A1002?"}]
    tools = [{"name": "get_order", "input_schema": {"type": "object"}}]

    @agentflight.agent("claude-sync")
    def both(_: str) -> list:
        msg = client.messages.create(model="scripted-small", max_tokens=100, messages=ask, tools=tools)
        events = list(client.messages.create(model="scripted-small", max_tokens=100, messages=ask, tools=tools,
                                             stream=True))
        return [msg.content[-1].name, [e.type for e in events]]

    out = both("x")
    run = last(sent)
    assert out[0] == "get_order" and out[1][0] == "message_start" and out[1][-1] == "message_stop"
    assert run.steps[0].raw["type"] == "anthropic.types.message.Message"
    assert run.steps[0].response == run.steps[1].response  # same answer, streamed or not
    before = len(calls)
    again = sdk.execute("claude-sync", run, kind="replay")
    assert again.divergence is None and again.output == out and len(calls) == before


# ---- the worker and the stand-in endpoints ------------------------------------------------------

def test_worker_replays_an_async_anthropic_agent(claude_app, sent):
    api = TestClient(create_app(Store(":memory:"), api_key=""))
    run = record_claude(claude_app, sent, DOUBLE)
    api.post("/api/runs", json=run.to_dict())
    job = api.post(f"/api/runs/{run.id}/fork", json={"at": 0, "override": V2}).json()["job"]
    Worker("http://testserver", http=api, agents=["pinecrest-claude"], log=lambda m: None).run_once()
    done = api.get(f"/api/jobs/{job['id']}").json()
    assert done["status"] == "done" and done["result"]["status"] == "ok"


def test_stand_in_endpoints_stream(monkeypatch):
    monkeypatch.setenv("AGENTFLIGHT_MOCK_SPEED", "0")
    api = TestClient(create_app(Store(":memory:")))
    user = {"role": "user", "content": "Customer: tom.okafor@example.com\n\nHow do I return boots?"}
    sse = api.post("/mock/anthropic/v1/messages", json={"model": "scripted-small", "max_tokens": 50,
                                                         "messages": [user], "stream": True}).text
    assert sse.startswith("event: message_start") and "input_json_delta" in sse and "message_stop" in sse
    sse = api.post("/mock/v1/chat/completions", json={"model": "scripted-small", "messages": [user],
                                                      "stream": True}).text
    assert sse.startswith("data: {") and sse.rstrip().endswith("data: [DONE]")
