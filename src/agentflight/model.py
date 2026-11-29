"""The two records Agent Flight keeps: a Run, and the Steps on its tape."""

from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import asdict, dataclass, field, fields
from typing import Any


def canonical(obj: Any) -> str:
    """Stable JSON: same data, same string, so signatures don't depend on dict order."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def digest(obj: Any, n: int = 16) -> str:
    return hashlib.sha256(canonical(obj).encode()).hexdigest()[:n]


def new_id() -> str:
    return uuid.uuid4().hex[:10]


@dataclass
class Step:
    """One call the agent made: to a model ("llm") or to a tool ("tool").

    `request` is everything that went in, `response` everything that came out. Replay
    matches a new call to the tape by `signature`, a hash of kind, name and request.
    """

    index: int
    kind: str  # "llm" | "tool"
    name: str  # model name or tool name
    request: dict
    response: Any = None
    error: str | None = None
    started_ms: float = 0.0  # offset from the start of the run
    latency_ms: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    side_effect: bool = False
    # live: really called. tape: served from the recording. override: edited by a person
    # in a fork. sandbox: a side-effect tool run against a sandbox. stub: not run at all.
    source: str = "live"
    # What an SDK wrapper needs to hand back the same object on replay: the response's type
    # and data, or the exception's type and args. Not part of the signature.
    raw: Any = None

    @property
    def signature(self) -> str:
        return digest({"kind": self.kind, "name": self.name, "request": self.request})

    def to_dict(self) -> dict:
        d = asdict(self)
        d["signature"] = self.signature
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Step":
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})


@dataclass
class Run:
    id: str
    agent: str
    input: Any
    config: dict
    started_at: float  # unix seconds
    status: str = "running"  # ok | flagged | error | diverged
    output: Any = None
    error: str | None = None
    duration_ms: float = 0.0
    steps: list[Step] = field(default_factory=list)
    incidents: list[dict] = field(default_factory=list)
    outcome: dict = field(default_factory=dict)
    mode: str = "recorded"  # recorded | replay | fork
    parent_id: str | None = None  # the run this one replays or forks
    fork_at: int | None = None
    override: dict | None = None
    divergence: dict | None = None  # where a replay stopped matching its tape
    label: str | None = None

    @property
    def cost_usd(self) -> float:
        return round(sum(s.cost_usd for s in self.steps), 6)

    @property
    def tokens(self) -> int:
        return sum(s.tokens_in + s.tokens_out for s in self.steps)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["steps"] = [s.to_dict() for s in self.steps]
        d["cost_usd"] = self.cost_usd
        d["tokens"] = self.tokens
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Run":
        names = {f.name for f in fields(cls)}
        data = {k: v for k, v in d.items() if k in names}
        data["steps"] = [Step.from_dict(s) for s in d.get("steps", [])]
        return cls(**data)

    def summary(self) -> dict:
        return {
            "id": self.id,
            "agent": self.agent,
            "input": self.input,
            "status": self.status,
            "mode": self.mode,
            "parent_id": self.parent_id,
            "fork_at": self.fork_at,
            "started_at": self.started_at,
            "duration_ms": self.duration_ms,
            "steps": len(self.steps),
            "cost_usd": self.cost_usd,
            "tokens": self.tokens,
            "incidents": [i["code"] for i in self.incidents],
            "label": self.label,
        }
