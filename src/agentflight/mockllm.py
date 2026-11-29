"""An OpenAI-compatible endpoint that serves the demo's scripted model.

Point any OpenAI client at http://127.0.0.1:7400/mock/v1 (any API key string works) and
it answers like the Pinecrest demo model. The example app uses it, so a real OpenAI SDK
integration can be shown with no key and no network.

AGENTFLIGHT_MOCK_SPEED scales the simulated latency: 1 (default) waits as long as a real
model would, 0 answers at once.
"""

from __future__ import annotations

import os
import time

from .examples.support import support_policy
from .llm import ScriptedModel
from .openai_format import canonical_request, completion_from_message


def complete(body: dict) -> dict:
    model = body.get("model") or "scripted-small"
    request = canonical_request(body)
    slow = model == "scripted-large"
    out = ScriptedModel(model, support_policy, latency_ms=(1200, 2400) if slow else (280, 820)).complete(request)
    speed = float(os.environ.get("AGENTFLIGHT_MOCK_SPEED", "1"))
    if speed > 0:
        time.sleep(out["latency_ms"] / 1000 * speed)
    return completion_from_message(out["message"], model, out["usage"]["input"], out["usage"]["output"])
