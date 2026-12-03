"""Stand-in model endpoints that serve the demo's scripted model, OpenAI- and Anthropic-shaped.

    OpenAI:     base_url http://127.0.0.1:7400/mock/v1           (POST /chat/completions)
    Anthropic:  base_url http://127.0.0.1:7400/mock/anthropic    (POST /v1/messages)

Any API key string works. Both stream when asked (`stream=True`), word by word, the way the
real APIs send server-sent events. The example apps use these, so real SDK integrations can
be shown with no key and no network.

AGENTFLIGHT_MOCK_SPEED scales the simulated latency: 1 (default) waits as long as a real
model would, 0 answers at once.
"""

from __future__ import annotations

import json
import os
import time
from typing import Iterator

from . import anthropic_format as an
from . import openai_format as oa
from .examples.support import support_policy
from .llm import ScriptedModel


def _speed() -> float:
    return float(os.environ.get("AGENTFLIGHT_MOCK_SPEED", "1"))


def _answer(model: str, request: dict, stream: bool) -> dict:
    slow = model == "scripted-large"
    out = ScriptedModel(model, support_policy, latency_ms=(1200, 2400) if slow else (280, 820)).complete(request)
    if _speed() > 0:  # a stream sends its first chunk sooner and spreads the rest out
        time.sleep(out["latency_ms"] / 1000 * _speed() * (0.4 if stream else 1.0))
    return out


def complete(body: dict) -> dict:
    """An OpenAI chat completion."""
    model = body.get("model") or "scripted-small"
    out = _answer(model, oa.canonical_request(body), bool(body.get("stream")))
    return oa.completion_from_message(out["message"], model, out["usage"]["input"], out["usage"]["output"])


def complete_anthropic(body: dict) -> dict:
    """An Anthropic message."""
    model = body.get("model") or "scripted-small"
    out = _answer(model, an.canonical_request(body), bool(body.get("stream")))
    return an.message_from_canonical(out["message"], model, out["usage"]["input"], out["usage"]["output"])


def _pace(n: int) -> float:
    return 0.6 / max(n, 1) * _speed() if _speed() > 0 else 0.0


def openai_sse(body: dict, completion: dict) -> Iterator[str]:
    include_usage = bool((body.get("stream_options") or {}).get("include_usage"))
    chunks = oa.split(completion, words=True, include_usage=include_usage)
    for c in chunks:
        time.sleep(_pace(len(chunks)))
        yield f"data: {json.dumps(c)}\n\n"
    yield "data: [DONE]\n\n"


def anthropic_sse(message: dict) -> Iterator[str]:
    events = an.split(message, words=True)
    for e in events:
        time.sleep(_pace(len(events)))
        yield f"event: {e['type']}\ndata: {json.dumps(e)}\n\n"
