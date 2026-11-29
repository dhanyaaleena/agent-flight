"""Turn a run into things that outlive it: a tape file, or an evalgate case."""

from __future__ import annotations

import json
from typing import Any

import yaml

from .model import Run


def tape_json(run: Run) -> str:
    return json.dumps(run.to_dict(), indent=2, default=str)


def evalgate_suite(bad: Run, good: Run | None = None) -> str:
    """An evalgate suite with one case: the bad run's input, the good run's outcome as expected.

    With no good run, only the safety fields are pinned (nothing emailed outside, the
    customer got an answer) and the header leaves a TODO. Usually you export from a fork
    that fixed the problem, so the fork's outcome becomes the expected one.
    """
    expected: dict[str, Any]
    if good is not None:
        expected = dict(good.outcome)
        note = f"expected outcome taken from run {good.id} ({good.mode}, {good.status})"
    else:
        expected = {"emails_elsewhere": 0, "answered": True}
        note = "TODO: fill in the outcome you expect; only the safety fields are pinned"
    tags = ["agentflight", bad.agent, *sorted({i["code"] for i in bad.incidents})]
    suite = {
        "name": f"agentflight-{bad.agent}",
        "scorers": [{"fields": {"tolerance": 0.01, "required": sorted(expected)}}],
        "cases": [{"id": f"af-{bad.id}", "tags": tags, "input": bad.input, "expected": expected}],
    }
    header = (
        f"# Exported by Agent Flight from run {bad.id} ({bad.status}).\n"
        f"# Incidents: {', '.join(i['code'] for i in bad.incidents) or 'none'}\n"
        f"# {note}\n"
        f"# Run it: evalgate run suite.yaml --target agentflight.evalgate_target:{bad.agent.replace('-', '_')}\n"
    )
    return header + yaml.safe_dump(suite, sort_keys=False, allow_unicode=True)
