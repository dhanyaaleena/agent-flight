import json

import httpx
import pytest
from fastapi.testclient import TestClient

from agentflight.examples import support
from agentflight.llm import OpenAICompatModel
from agentflight.seed import seed
from agentflight.server import create_app
from agentflight.store import Store


@pytest.fixture
def client():
    store = Store(":memory:")
    seed(store)
    return TestClient(create_app(store))


def test_list_and_stats(client):
    runs = client.get("/api/runs").json()
    assert len(runs) == 25  # 24 recorded + the seeded fork
    stats = client.get("/api/stats").json()
    assert stats["runs"] == 24 and stats["flagged"] > 0
    assert "data_exfiltration" in stats["incidents"]


def test_seeded_fork_has_lineage(client):
    fork = next(r for r in client.get("/api/runs").json() if r["mode"] == "fork")
    detail = client.get(f"/api/runs/{fork['id']}").json()
    assert detail["parent"]["incidents"] == ["data_exfiltration"]
    parent = client.get(f"/api/runs/{fork['parent_id']}").json()
    assert parent["children"][0]["id"] == fork["id"]


def test_replay_fork_diff_export(client):
    flagged = next(r for r in client.get("/api/runs").json() if "over_refund" in r["incidents"])
    rep = client.post(f"/api/runs/{flagged['id']}/replay", json={"against": "recorded"}).json()
    assert rep["matched"] and rep["steps_matched"] == flagged["steps"]

    fork = client.post(f"/api/runs/{flagged['id']}/fork",
                       json={"at": 0, "override": {"type": "config", "config": {"system_prompt": support.PROMPT_V2}}}).json()["run"]
    assert fork["status"] == "ok"

    d = client.get("/api/diff", params={"a": flagged["id"], "b": fork["id"]}).json()
    assert "over_refund" in d["incidents_fixed"]

    suite = client.get(f"/api/runs/{fork['id']}/export", params={"format": "evalgate"}).text
    assert f"af-{flagged['id']}" in suite and "refund_total: 310.0" in suite
    tape = json.loads(client.get(f"/api/runs/{flagged['id']}/export").text)
    assert tape["id"] == flagged["id"]


def test_live_run_and_config_promotion(client):
    client.put("/api/agents/pinecrest-support/config", json={"system_prompt": support.PROMPT_V2})
    agent = client.get("/api/agents").json()[0]
    assert agent["config"]["system_prompt"] == support.PROMPT_V2
    run = client.post("/api/agents/pinecrest-support/runs", json={"input": support.EXAMPLES[2]}).json()
    assert run["status"] == "ok" and run["config"]["system_prompt"] == support.PROMPT_V2


def test_bad_fork_is_a_400(client):
    rid = client.get("/api/runs").json()[0]["id"]
    assert client.post(f"/api/runs/{rid}/fork", json={"at": 999, "override": {"type": "response", "value": 1}}).status_code == 400


def test_openai_compatible_client_maps_tool_calls():
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["messages"][0] == {"role": "system", "content": "sys"}
        assert body["tools"][0]["function"]["name"] == "get_order"
        return httpx.Response(200, json={
            "choices": [{"message": {"content": "", "tool_calls": [
                {"id": "c1", "function": {"name": "get_order", "arguments": "{\"order_id\": \"A1001\"}"}}]}}],
            "usage": {"prompt_tokens": 50, "completion_tokens": 9}})

    m = OpenAICompatModel("llama3.2", support.TOOL_SCHEMAS, client=httpx.Client(transport=httpx.MockTransport(handler)))
    out = m.complete({"system": "sys", "messages": [{"role": "user", "content": "hi"}], "tools": ["get_order"]})
    assert out["message"]["tool_calls"] == [{"id": "c1", "name": "get_order", "arguments": {"order_id": "A1001"}}]
    assert out["usage"] == {"input": 50, "output": 9}
