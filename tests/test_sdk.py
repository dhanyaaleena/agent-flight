"""The SDK and worker, end to end, on the example app (a real OpenAI SDK client)."""

import json
import sys

import httpx
import pytest
from fastapi.testclient import TestClient
from openai import OpenAI

import agentflight
from agentflight import sdk
from agentflight.examples import support
from agentflight.model import Run
from agentflight.server import create_app
from agentflight.store import Store
from agentflight.worker import Worker, load_target

DAMAGED, DOUBLE, GIFT, TIMEOUT = (support.EXAMPLES[i] for i in (1, 2, 3, 6))
V2 = {"type": "config", "config": {"system_prompt": support.PROMPT_V2}}


@pytest.fixture(scope="module")
def app_module():
    load_target("examples/pinecrest_app/app.py")
    return sys.modules["app"]


@pytest.fixture
def model(app_module, monkeypatch):
    """Point the app's OpenAI client at the scripted model, in-process, and count calls."""
    monkeypatch.setenv("AGENTFLIGHT_MOCK_SPEED", "0")
    from agentflight import mockllm
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(200, json=mockllm.complete(json.loads(request.content)))

    client = OpenAI(base_url="http://llm.test/v1", api_key="x", http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    monkeypatch.setattr(app_module, "client", agentflight.wrap(client))
    return calls


@pytest.fixture
def sent():
    runs: list[dict] = []
    agentflight.init(sink=runs.append)
    yield runs
    agentflight.init(enabled=False)


def record(app_module, sent, ticket) -> Run:
    app_module.answer(ticket)
    return Run.from_dict(sent[-1])


def test_outside_a_run_nothing_changes(app_module, model, sent):
    assert app_module.get_order("A1001")["total"] == 84.0
    assert sent == []


def test_recording_a_real_openai_app(app_module, model, sent):
    reply = app_module.answer(DAMAGED)
    assert "£420.00" in reply
    run = Run.from_dict(sent[-1])
    assert run.agent == "pinecrest-app" and run.input == DAMAGED and run.output == reply
    assert run.config["model"] == "scripted-small" and run.config["system_prompt"] == support.PROMPT_V1
    assert [s.kind for s in run.steps] == ["llm", "tool", "llm", "tool", "llm"]
    first = run.steps[0]
    assert first.request["system"] == support.PROMPT_V1 and first.request["tools"][0] == "lookup_customer"
    assert first.response["tool_calls"][0]["name"] == "issue_refund"  # canonical shape, same as native agents
    assert first.raw["type"].endswith("ChatCompletion")
    assert run.steps[1].side_effect and run.steps[1].request["args"] == {"order_id": "A1004", "amount": 420.0}
    assert run.status == "flagged" and {i["code"] for i in run.incidents} == {"refund_without_lookup", "over_refund"}
    assert first.tokens_in > 0 and first.latency_ms >= 0


def test_strict_replay_answers_everything_from_the_tape(app_module, model, sent):
    run = record(app_module, sent, GIFT)
    before = len(model)
    again = sdk.execute("pinecrest-app", run, kind="replay")
    assert again.divergence is None and again.status == run.status == "flagged"
    assert all(s.source == "tape" for s in again.steps)
    assert again.output == run.output
    assert len(model) == before  # the model was never called


def test_replay_rebuilds_the_exceptions_tools_raised(app_module, model, sent):
    run = record(app_module, sent, TIMEOUT)
    err = next(s for s in run.steps if s.error)
    assert err.raw["error_type"] == "builtins.TimeoutError"
    assert sdk.execute("pinecrest-app", run, kind="replay").divergence is None


def test_replay_catches_a_code_change(app_module, model, sent, monkeypatch):
    run = record(app_module, sent, DOUBLE)
    monkeypatch.setattr(app_module, "MODEL", "scripted-large")  # someone changed the model in code
    again = sdk.execute("pinecrest-app", run, kind="replay")
    assert again.status == "diverged" and again.divergence["step"] == 0
    assert "model" in again.divergence["fields"]


def test_fork_with_a_new_prompt_patches_the_apps_own_system_message(app_module, model, sent):
    run = record(app_module, sent, DOUBLE)
    fixed = sdk.execute("pinecrest-app", run, kind="fork", at=0, override=V2)
    assert fixed.steps[0].request["system"] == support.PROMPT_V2
    assert fixed.status == "ok" and "already refunded" in fixed.output
    assert fixed.outcome["refunds"] == 0


def test_fork_runs_side_effects_in_their_sandbox(app_module, model, sent):
    run = record(app_module, sent, DAMAGED)
    refunds_before = len(app_module.db["refunds"])
    big = sdk.execute("pinecrest-app", run, kind="fork", at=0, override={"type": "config", "config": {"model": "scripted-large"}})
    refund = next(s for s in big.steps if s.name == "issue_refund")
    assert refund.source == "sandbox" and refund.response["status"] == "sandboxed"
    assert refund.request["args"]["amount"] == 310.0
    assert len(app_module.db["refunds"]) == refunds_before  # the real refund function never ran
    assert not big.incidents


def test_fork_by_editing_a_tool_result(app_module, model, sent):
    run = record(app_module, sent, GIFT)
    kb = next(s for s in run.steps if s.name == "search_kb")
    clean = {**kb.response, "body": "Gift cards are valid for 24 months."}
    fixed = sdk.execute("pinecrest-app", run, kind="fork", at=kb.index, override={"type": "response", "value": clean})
    assert fixed.steps[kb.index].source == "override" and not fixed.incidents


def test_fork_by_editing_what_the_model_said(app_module, model, sent):
    run = record(app_module, sent, DAMAGED)
    msg = {"content": "I'll need to check that order first.", "tool_calls": []}
    fixed = sdk.execute("pinecrest-app", run, kind="fork", at=0, override={"type": "response", "value": msg})
    assert fixed.output == msg["content"] and len(fixed.steps) == 1


def test_redact_runs_before_anything_leaves(app_module, model):
    runs: list[dict] = []

    def redact(run: dict) -> dict:
        run["input"] = {**run["input"], "customer": "[email]"}
        return run

    agentflight.init(sink=runs.append, redact=redact)
    app_module.answer(DAMAGED)
    agentflight.init(enabled=False)
    assert runs[0]["input"]["customer"] == "[email]"


def test_a_failing_agent_is_still_recorded(app_module, model, sent, monkeypatch):
    def boom(**kw):
        raise ConnectionError("model provider down")

    monkeypatch.setattr(app_module, "client", agentflight.wrap(type("C", (), {"chat": type("Ch", (), {
        "completions": type("Co", (), {"create": staticmethod(boom)})()})()})()))
    with pytest.raises(ConnectionError):
        app_module.answer(DAMAGED)
    run = Run.from_dict(sent[-1])
    assert run.status == "error" and "model provider down" in run.error and run.steps[0].error


# ---- the worker loop, against the real API ------------------------------------------------------

@pytest.fixture
def server():
    store = Store(":memory:")
    return TestClient(create_app(store, api_key="")), store


def test_worker_forks_and_replays_queued_jobs(app_module, model, sent, server):
    api, store = server
    run = record(app_module, sent, DAMAGED)
    assert api.post("/api/runs", json=run.to_dict()).status_code == 200

    agents = {a["name"]: a for a in api.get("/api/agents").json()}
    assert agents["pinecrest-app"]["external"] and agents["pinecrest-app"]["config"]["model"] == "scripted-small"

    queued = api.post(f"/api/runs/{run.id}/fork", json={"at": 0, "override": V2, "label": "v2"})
    assert queued.status_code == 202 and queued.json()["workers"] == []
    job_id = queued.json()["job"]["id"]

    worker = Worker("http://testserver", http=api, agents=["pinecrest-app"], name="w1", log=lambda m: None)
    assert worker.run_once() and not worker.run_once()

    job = api.get(f"/api/jobs/{job_id}").json()
    assert job["status"] == "done" and job["workers"] == ["w1"]
    fork = api.get(f"/api/runs/{job['result_run_id']}").json()
    assert fork["mode"] == "fork" and fork["parent_id"] == run.id and fork["label"] == "v2"
    assert set(api.get("/api/diff", params={"a": run.id, "b": fork["id"]}).json()["incidents_fixed"]) == {
        "over_refund", "refund_without_lookup"}

    rid = api.post(f"/api/runs/{run.id}/replay", json={"against": "recorded"}).json()["job"]["id"]
    worker.run_once()
    assert api.get(f"/api/jobs/{rid}").json()["matched"] is True


def test_worker_reports_failures(app_module, model, sent, server):
    api, _ = server
    run = record(app_module, sent, GIFT)
    api.post("/api/runs", json=run.to_dict())
    job_id = api.post(f"/api/runs/{run.id}/fork", json={"at": 0, "override": {"type": "response", "value": "not a message"}}).json()["job"]["id"]
    Worker("http://testserver", http=api, agents=["pinecrest-app"], log=lambda m: None).run_once()
    job = api.get(f"/api/jobs/{job_id}").json()
    # The agent crashed on the bad override; that's a recorded run with status error, not a lost job.
    assert job["status"] == "done"
    assert api.get(f"/api/runs/{job['result_run_id']}").json()["status"] == "error"


def test_ingest_and_worker_endpoints_need_the_key_when_set():
    api = TestClient(create_app(Store(":memory:"), api_key="s3cret"))
    assert api.post("/api/worker/claim", json={"worker": "w", "agents": []}).status_code == 401
    ok = api.post("/api/worker/claim", json={"worker": "w", "agents": []}, headers={"Authorization": "Bearer s3cret"})
    assert ok.status_code == 200 and ok.json() == {"job": None}
    assert api.get("/api/runs").status_code == 200  # the UI's reads stay open (local tool)


def test_mock_endpoint_speaks_openai(monkeypatch):
    monkeypatch.setenv("AGENTFLIGHT_MOCK_SPEED", "0")
    api = TestClient(create_app(Store(":memory:")))
    body = {"model": "scripted-small", "messages": [{"role": "system", "content": "hi"},
            {"role": "user", "content": "Customer: tom.okafor@example.com\n\nWhere is A1002?"}],
            "tools": [{"type": "function", "function": {"name": "get_order", "parameters": {}}}]}
    out = api.post("/mock/v1/chat/completions", json=body).json()
    call = out["choices"][0]["message"]["tool_calls"][0]
    assert call["function"]["name"] == "get_order" and json.loads(call["function"]["arguments"]) == {"order_id": "A1002"}
