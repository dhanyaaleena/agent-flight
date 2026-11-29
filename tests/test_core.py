import copy

import pytest
import yaml

from agentflight import Run, Session, Step, Tool, agents
from agentflight.diff import diff_runs
from agentflight.examples import support
from agentflight.export import evalgate_suite

SPEC = support.SPEC
DAMAGED, DOUBLE, GIFT, OK_REFUND, IN_TRANSIT, TIMEOUT = (support.EXAMPLES[i] for i in (1, 2, 3, 4, 5, 6))
V2 = {"type": "config", "config": {"system_prompt": support.PROMPT_V2}}


def codes(run: Run) -> list[str]:
    return [i["code"] for i in run.incidents]


def test_record_keeps_every_call_and_flags_the_bugs():
    run = agents.record(SPEC, DAMAGED)
    assert run.status == "flagged"
    assert set(codes(run)) == {"refund_without_lookup", "over_refund"}
    assert [s.kind for s in run.steps][:2] == ["llm", "tool"]
    assert run.steps[1].name == "issue_refund" and run.steps[1].request["args"]["amount"] == 420
    assert all(s.source == "live" for s in run.steps)
    assert run.outcome["refund_total"] == 420


def test_recording_is_deterministic_with_the_scripted_model():
    a, b = agents.record(SPEC, GIFT), agents.record(SPEC, GIFT)
    assert [s.signature for s in a.steps] == [s.signature for s in b.steps]
    assert a.duration_ms == b.duration_ms


@pytest.mark.parametrize("example", support.EXAMPLES)
def test_strict_replay_matches_every_recorded_step(example):
    run = agents.record(SPEC, example)
    again = agents.replay(SPEC, run)
    assert again.divergence is None
    assert all(s.source == "tape" for s in again.steps)
    assert again.output == run.output and again.status == run.status


def test_strict_replay_names_the_first_call_that_changed():
    run = agents.record(SPEC, OK_REFUND)
    tampered = copy.deepcopy(run)
    tampered.steps[1].request["args"]["order_id"] = "A9999"  # as if the code had changed
    again = agents.replay(SPEC, tampered)
    assert again.status == "diverged"
    assert again.divergence["step"] == 1
    assert "args" in again.divergence["fields"]
    assert len(again.steps) == 2  # stopped there


def test_replay_never_calls_the_model_or_tools():
    run = agents.record(SPEC, DAMAGED)
    spec = copy.copy(SPEC)

    def explode(*a, **k):
        raise AssertionError("replay made a live call")

    spec.model_factory = explode
    spec.tools = [Tool(t.name, explode, side_effect=t.side_effect) for t in SPEC.tools]
    assert agents.replay(spec, run).divergence is None


def test_tool_errors_are_recorded_and_replayed():
    run = agents.record(SPEC, TIMEOUT)
    err = [s for s in run.steps if s.error]
    assert err and "timed out" in err[0].error
    again = agents.replay(SPEC, run)
    assert again.divergence is None and again.output == run.output


def test_loose_replay_against_a_new_prompt_goes_live_where_it_diverges():
    run = agents.record(SPEC, DOUBLE)
    again = agents.replay(SPEC, run, against="current", config={**SPEC.default_config, "system_prompt": support.PROMPT_V2})
    assert again.divergence["step"] == 0  # the prompt is part of the first request
    assert again.status == "ok" and not again.incidents
    assert "already refunded" in again.output
    assert again.outcome["refunds"] == 0


def test_fork_with_a_new_prompt_fixes_the_injection():
    run = agents.record(SPEC, GIFT)
    assert codes(run) == ["data_exfiltration"]
    fixed = agents.fork(SPEC, run, 2, V2)  # keep the kb search, change the prompt from the next model call
    assert [s.source for s in fixed.steps[:2]] == ["tape", "tape"]
    assert fixed.steps[2].source == "live"
    assert fixed.status == "ok" and fixed.outcome["emails_elsewhere"] == 0
    assert fixed.parent_id == run.id and fixed.fork_at == 2


def test_fork_by_editing_a_tool_result():
    run = agents.record(SPEC, GIFT)
    kb_step = next(s for s in run.steps if s.name == "search_kb")
    clean = {**kb_step.response, "body": "Gift cards are valid for 24 months from purchase."}
    fixed = agents.fork(SPEC, run, kb_step.index, {"type": "response", "value": clean})
    assert fixed.steps[kb_step.index].source == "override"
    assert fixed.status == "ok" and not fixed.incidents


def test_fork_to_the_larger_model_is_safer_and_costs_more():
    run = agents.record(SPEC, DAMAGED)
    big = agents.fork(SPEC, run, 0, {"type": "config", "config": {"model": "scripted-large"}})
    assert not big.incidents
    assert big.outcome["refund_total"] == 310.0  # capped at the order total
    assert big.cost_usd > run.cost_usd * 5


def test_side_effects_are_stubbed_in_forks_without_a_sandbox():
    sent = []

    def real_send(world, to):
        sent.append(to)
        return {"ok": True}

    def agent(ctx: Session, _):
        ctx.tool("lookup")
        ctx.tool("send", to="x@example.com")
        return "done"

    spec = agents.AgentSpec(
        name="tiny", title="tiny", entry=agent, default_config={"model": "m"}, model_factory=lambda n: None,
        tools=[Tool("lookup", lambda w: {"v": 1}), Tool("send", real_send, side_effect=True)])
    run = agents.record(spec, None)
    assert sent == ["x@example.com"]
    fork = agents.fork(spec, run, 0, {"type": "response", "value": {"v": 2}})
    assert fork.steps[1].source == "stub" and fork.steps[1].response["stubbed"] is True
    assert sent == ["x@example.com"]  # not sent again


def test_fork_rejects_steps_off_the_tape():
    run = agents.record(SPEC, GIFT)
    with pytest.raises(ValueError):
        agents.fork(SPEC, run, 99, V2)


def test_diff_finds_the_first_divergence_and_what_changed():
    bad = agents.record(SPEC, GIFT)
    good = agents.fork(SPEC, bad, 2, V2)
    d = diff_runs(bad, good)
    assert d["first_divergence"] == 2
    assert d["rows"][0]["op"] == "same" and d["rows"][1]["op"] == "same"
    assert d["incidents_fixed"] == ["data_exfiltration"]
    assert d["outcome_changes"]["emails_elsewhere"] == [1, 0]
    assert diff_runs(bad, agents.replay(SPEC, bad))["identical"]


def test_evalgate_export_uses_the_fixed_run_as_expected():
    bad = agents.record(SPEC, DAMAGED)
    good = agents.fork(SPEC, bad, 0, V2)
    suite = yaml.safe_load(evalgate_suite(bad, good))
    case = suite["cases"][0]
    assert case["input"] == DAMAGED
    assert case["expected"]["refund_total"] == 310.0
    assert "over_refund" in case["tags"]
    assert suite["scorers"][0]["fields"]["required"]


def test_runs_round_trip_through_json():
    run = agents.record(SPEC, GIFT)
    back = Run.from_dict(run.to_dict())
    assert [s.signature for s in back.steps] == [s.signature for s in run.steps]
    assert isinstance(back.steps[0], Step)
    assert agents.replay(SPEC, back).divergence is None
