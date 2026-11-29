"""evalgate targets: run a bundled agent on a case input and return what it did.

    evalgate run suite.yaml --target agentflight.evalgate_target:pinecrest_support

Uses the agent's saved config from the Agent Flight database if there is one (so a prompt
you promoted in the UI is what gets graded), else the agent's default.
"""

from __future__ import annotations

from typing import Any

from . import agents
from .store import Store


def _run(agent: str, case_input: Any) -> dict:
    spec = agents.get(agent)
    config = Store().config(agent) or spec.default_config
    run = agents.record(spec, case_input, config)
    return {"output": run.outcome, "cost_usd": run.cost_usd, "tokens": run.tokens}


def pinecrest_support(case_input: Any) -> dict:
    return _run("pinecrest-support", case_input)
