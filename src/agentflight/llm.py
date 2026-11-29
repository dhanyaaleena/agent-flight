"""Model clients. None of them needs an API key.

- ScriptedModel: a deterministic stand-in for an LLM, driven by a policy function. The
  demo runs on it, so it works offline and gives the same answer every time.
- OpenAICompatModel: any OpenAI-compatible chat endpoint. Ollama serves one at
  http://localhost:11434/v1 with no key. A hosted provider works too if you set a key.
"""

from __future__ import annotations

import json
import os
from typing import Any, Callable

import httpx

from .model import canonical, digest

# Illustrative prices in USD per million tokens (input, output), so cost shows up in the UI.
PRICES: dict[str, tuple[float, float]] = {
    "scripted-small": (0.15, 0.60),
    "scripted-large": (3.00, 15.00),
}


def estimate_tokens(obj: Any) -> int:
    return max(1, len(canonical(obj)) // 4)


def price(model: str, tokens_in: int, tokens_out: int) -> float:
    pin, pout = PRICES.get(model, (0.0, 0.0))
    return (tokens_in * pin + tokens_out * pout) / 1_000_000


Policy = Callable[[dict, str], dict]  # (request, model name) -> {"content", "tool_calls"}


class ScriptedModel:
    """Plays a model by calling a policy function. Same request in, same message out."""

    def __init__(self, name: str, policy: Policy, latency_ms: tuple[int, int] = (300, 900)):
        self.name = name
        self.policy = policy
        self.latency_ms = latency_ms

    def complete(self, request: dict) -> dict:
        message = self.policy(request, self.name)
        tin = estimate_tokens({"system": request.get("system"), "messages": request.get("messages")})
        tout = estimate_tokens(message)
        lo, hi = self.latency_ms
        jitter = int(digest(request, 8), 16) % (hi - lo + 1)
        return {
            "message": message,
            "usage": {"input": tin, "output": tout},
            "cost_usd": price(self.name, tin, tout),
            "latency_ms": float(lo + jitter + tout * 2),
        }


class OpenAICompatModel:
    """Chat completions over HTTP with tool calling. Defaults to a local Ollama."""

    def __init__(self, model: str, tool_schemas: dict[str, dict], base_url: str | None = None,
                 api_key: str | None = None, client: httpx.Client | None = None):
        self.name = model
        self.model = model
        self.tool_schemas = tool_schemas
        self.base_url = (base_url or os.environ.get("AGENTFLIGHT_LLM_URL") or "http://localhost:11434/v1").rstrip("/")
        self.api_key = api_key or os.environ.get("AGENTFLIGHT_LLM_KEY")
        self.client = client or httpx.Client(timeout=120)

    def _messages(self, request: dict) -> list[dict]:
        out: list[dict] = []
        if request.get("system"):
            out.append({"role": "system", "content": request["system"]})
        for m in request.get("messages", []):
            if m["role"] == "assistant" and m.get("tool_calls"):
                out.append({"role": "assistant", "content": m.get("content") or "", "tool_calls": [
                    {"id": c["id"], "type": "function",
                     "function": {"name": c["name"], "arguments": json.dumps(c["arguments"])}}
                    for c in m["tool_calls"]]})
            elif m["role"] == "tool":
                out.append({"role": "tool", "tool_call_id": m["tool_call_id"], "content": m["content"]})
            else:
                out.append({"role": m["role"], "content": m.get("content") or ""})
        return out

    def complete(self, request: dict) -> dict:
        body: dict[str, Any] = {"model": self.model, "messages": self._messages(request), "temperature": 0}
        tools = [self.tool_schemas[t] for t in request.get("tools", []) if t in self.tool_schemas]
        if tools:
            body["tools"] = tools
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        r = self.client.post(f"{self.base_url}/chat/completions", json=body, headers=headers)
        r.raise_for_status()
        data = r.json()
        msg = data["choices"][0]["message"]
        calls = []
        for n, c in enumerate(msg.get("tool_calls") or []):
            fn = c.get("function", {})
            args = fn.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args or "{}")
                except ValueError:
                    args = {"_raw": args}
            calls.append({"id": c.get("id") or f"call_{n}", "name": fn.get("name"), "arguments": args})
        usage = data.get("usage") or {}
        tin, tout = usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)
        return {
            "message": {"content": msg.get("content") or None, "tool_calls": calls},
            "usage": {"input": tin, "output": tout},
            "cost_usd": price(self.model, tin, tout),
        }
