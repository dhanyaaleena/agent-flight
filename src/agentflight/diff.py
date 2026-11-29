"""Line two runs up step by step and find where they part ways."""

from __future__ import annotations

import difflib

from .model import Run, Step, digest


def _key(s: Step) -> str:
    """What a step *did*. Model steps match on the decision they made, not on their prompt."""
    if s.kind == "tool":
        return f"tool:{s.name}:{digest(s.request)}"
    calls = (s.response or {}).get("tool_calls") or []
    if calls:
        return "llm:" + ",".join(f"{c['name']}:{digest(c.get('arguments'))}" for c in calls)
    return "llm:answer"


def _same(a: Step, b: Step) -> bool:
    return a.kind == b.kind and a.name == b.name and a.request == b.request and a.response == b.response \
        and a.error == b.error


def diff_runs(a: Run, b: Run) -> dict:
    ka, kb = [_key(s) for s in a.steps], [_key(s) for s in b.steps]
    rows: list[dict] = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, ka, kb, autojunk=False).get_opcodes():
        if op == "equal":
            for i, j in zip(range(i1, i2), range(j1, j2)):
                rows.append({"op": "same" if _same(a.steps[i], b.steps[j]) else "changed", "a": i, "b": j})
        else:
            left, right = list(range(i1, i2)), list(range(j1, j2))
            for n in range(max(len(left), len(right))):
                i = left[n] if n < len(left) else None
                j = right[n] if n < len(right) else None
                rows.append({"op": "changed" if i is not None and j is not None else ("only_a" if j is None else "only_b"),
                             "a": i, "b": j})
    first = next((n for n, r in enumerate(rows) if r["op"] != "same"), None)

    def side(r: Run) -> dict:
        return {"id": r.id, "status": r.status, "steps": len(r.steps), "cost_usd": r.cost_usd, "tokens": r.tokens,
                "duration_ms": r.duration_ms, "incidents": [i["code"] for i in r.incidents], "outcome": r.outcome,
                "output": r.output}

    sa, sb = side(a), side(b)
    outcome_changes = {k: [a.outcome.get(k), b.outcome.get(k)]
                       for k in sorted(set(a.outcome) | set(b.outcome)) if a.outcome.get(k) != b.outcome.get(k)}
    return {
        "a": sa, "b": sb, "rows": rows,
        "first_divergence": first,
        "identical": first is None,
        "outcome_changes": outcome_changes,
        "incidents_fixed": sorted(set(sa["incidents"]) - set(sb["incidents"])),
        "incidents_new": sorted(set(sb["incidents"]) - set(sa["incidents"])),
        "delta": {"cost_usd": round(b.cost_usd - a.cost_usd, 6), "tokens": b.tokens - a.tokens,
                  "duration_ms": round(b.duration_ms - a.duration_ms, 1), "steps": len(b.steps) - len(a.steps)},
    }
