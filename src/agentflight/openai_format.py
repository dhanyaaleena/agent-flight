"""Translate between OpenAI chat-completions payloads and Agent Flight's canonical step shape.

Canonical request:  {"model", "system", "messages", "tools": [names], "params": {...}}
Canonical message:  {"content", "tool_calls": [{"id", "name", "arguments": {...}}]}

The UI, the diff and the scripted model all read the canonical shape, so a run recorded
through the OpenAI SDK looks the same as one recorded with `ctx.chat()`.
"""

from __future__ import annotations

import json
import time
from typing import Any


def to_plain(obj: Any) -> Any:
    """Pydantic models (OpenAI SDK objects) to plain JSON data, recursively."""
    if hasattr(obj, "model_dump"):
        return obj.model_dump(mode="json", exclude_none=True)
    if isinstance(obj, dict):
        return {k: to_plain(v) for k, v in obj.items() if v is not None}
    if isinstance(obj, (list, tuple)):
        return [to_plain(v) for v in obj]
    return obj


def _args(raw: Any) -> Any:
    if isinstance(raw, str):
        try:
            return json.loads(raw or "{}")
        except ValueError:
            return {"_raw": raw}
    return raw or {}


def _text(content: Any) -> Any:
    if isinstance(content, list) and all(isinstance(p, dict) and p.get("type") == "text" for p in content):
        return "".join(p.get("text", "") for p in content)
    return content


def canonical_request(kwargs: dict) -> dict:
    kw = to_plain(kwargs)
    system: list[str] = []
    messages: list[dict] = []
    names: dict[str, str] = {}
    for m in kw.get("messages") or []:
        role = m.get("role")
        if role in ("system", "developer"):
            system.append(str(_text(m.get("content")) or ""))
        elif role == "assistant":
            calls = []
            for c in m.get("tool_calls") or []:
                fn = c.get("function") or {}
                names[c.get("id")] = fn.get("name")
                calls.append({"id": c.get("id"), "name": fn.get("name"), "arguments": _args(fn.get("arguments"))})
            messages.append({"role": "assistant", "content": _text(m.get("content")), "tool_calls": calls})
        elif role == "tool":
            messages.append({"role": "tool", "tool_call_id": m.get("tool_call_id"),
                             "name": m.get("name") or names.get(m.get("tool_call_id")), "content": _text(m.get("content"))})
        else:
            messages.append({"role": role, "content": _text(m.get("content"))})
    tools = [(t.get("function") or {}).get("name") or t.get("name") for t in kw.get("tools") or []]
    params = {k: v for k, v in kw.items() if k not in ("model", "messages", "tools")}
    return {"model": kw.get("model"), "system": "\n\n".join(system), "messages": messages, "tools": tools, "params": params}


def canonical_message(completion: dict) -> dict:
    msg = (completion.get("choices") or [{}])[0].get("message") or {}
    calls = [{"id": c.get("id"), "name": (c.get("function") or {}).get("name"),
              "arguments": _args((c.get("function") or {}).get("arguments"))} for c in msg.get("tool_calls") or []]
    return {"content": _text(msg.get("content")), "tool_calls": calls}


def completion_from_message(message: dict, model: str, tokens_in: int = 0, tokens_out: int = 0) -> dict:
    """An OpenAI ChatCompletion payload carrying a canonical message."""
    calls = message.get("tool_calls") or []
    msg: dict[str, Any] = {"role": "assistant", "content": message.get("content")}
    if calls:
        msg["tool_calls"] = [{"id": c["id"], "type": "function",
                              "function": {"name": c["name"], "arguments": json.dumps(c.get("arguments") or {})}}
                             for c in calls]
    return {
        "id": "chatcmpl-agentflight", "object": "chat.completion", "created": int(time.time()), "model": model,
        "choices": [{"index": 0, "message": msg, "finish_reason": "tool_calls" if calls else "stop"}],
        "usage": {"prompt_tokens": tokens_in, "completion_tokens": tokens_out, "total_tokens": tokens_in + tokens_out},
    }


def patch_kwargs(kwargs: dict, config: dict) -> dict:
    """Apply a forked config (model, system prompt) to an OpenAI create() call."""
    out = dict(kwargs)
    if config.get("model"):
        out["model"] = config["model"]
    prompt = config.get("system_prompt")
    if prompt is not None:
        msgs = list(out.get("messages") or [])
        for n, m in enumerate(msgs):
            plain = to_plain(m)
            if plain.get("role") in ("system", "developer"):
                msgs[n] = {**plain, "content": prompt}
                break
        else:
            msgs.insert(0, {"role": "system", "content": prompt})
        out["messages"] = msgs
    return out


def usage(completion: dict) -> tuple[int, int] | None:
    u = completion.get("usage")
    if not u:
        return None
    return int(u.get("prompt_tokens") or 0), int(u.get("completion_tokens") or 0)


# ---- streaming ------------------------------------------------------------------------------

def assemble(chunks: list[dict]) -> dict:
    """The ChatCompletion a stream of ChatCompletionChunks adds up to (first choice only)."""
    head = chunks[0] if chunks else {}
    content: list[str] = []
    calls: dict[int, dict] = {}
    finish, use = None, None
    for ch in chunks:
        use = ch.get("usage") or use
        for choice in ch.get("choices") or []:
            if choice.get("index", 0) != 0:
                continue
            delta = choice.get("delta") or {}
            if delta.get("content"):
                content.append(delta["content"])
            for tc in delta.get("tool_calls") or []:
                c = calls.setdefault(tc.get("index", 0), {"id": None, "type": "function",
                                                          "function": {"name": "", "arguments": ""}})
                c["id"] = tc.get("id") or c["id"]
                fn = tc.get("function") or {}
                c["function"]["name"] += fn.get("name") or ""
                c["function"]["arguments"] += fn.get("arguments") or ""
            finish = choice.get("finish_reason") or finish
    msg: dict[str, Any] = {"role": "assistant", "content": "".join(content) if content else None}
    if calls:
        msg["tool_calls"] = [calls[k] for k in sorted(calls)]
    out = {"id": head.get("id", "chatcmpl-agentflight"), "object": "chat.completion",
           "created": head.get("created", int(time.time())), "model": head.get("model", ""),
           "choices": [{"index": 0, "message": msg, "finish_reason": finish or ("tool_calls" if calls else "stop")}]}
    if use:
        out["usage"] = use
    return out


def split(completion: dict, *, words: bool = False, include_usage: bool = True) -> list[dict]:
    """ChatCompletionChunks that add up to `completion`. A replayed stream yields these.

    words=True splits the text into word-sized pieces, as a model streaming tokens would.
    """
    base = {"id": completion.get("id", "chatcmpl-agentflight"), "object": "chat.completion.chunk",
            "created": completion.get("created", int(time.time())), "model": completion.get("model", "")}
    choice = (completion.get("choices") or [{}])[0]
    msg = choice.get("message") or {}

    def chunk(delta: dict, finish: str | None = None) -> dict:
        return {**base, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}

    text = msg.get("content")
    pieces = _pieces(text, words) if isinstance(text, str) and text else []
    out = [chunk({"role": "assistant", "content": pieces[0] if pieces else ("" if text is not None else None)})]
    out += [chunk({"content": p}) for p in pieces[1:]]
    if msg.get("tool_calls"):
        out.append(chunk({"tool_calls": [{"index": n, "id": c.get("id"), "type": "function",
                                          "function": c.get("function")} for n, c in enumerate(msg["tool_calls"])]}))
    out.append(chunk({}, choice.get("finish_reason") or "stop"))
    if include_usage and completion.get("usage"):
        out.append({**base, "choices": [], "usage": completion["usage"]})
    return out


def _pieces(text: str, words: bool) -> list[str]:
    if not words:
        return [text]
    import re
    return re.findall(r"\S+\s*|\s+", text) or [text]
