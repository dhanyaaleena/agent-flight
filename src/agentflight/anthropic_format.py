"""Translate between Anthropic Messages API payloads and Agent Flight's canonical step shape.

Canonical request:  {"model", "system", "messages", "tools": [names], "params": {...}}
Canonical message:  {"content", "tool_calls": [{"id", "name", "arguments": {...}}]}

Tool results (user-turn `tool_result` blocks) become `{"role": "tool"}` messages, so runs
recorded through the Anthropic SDK look the same as OpenAI ones in the UI and the diff.
"""

from __future__ import annotations

import copy
import json
from typing import Any

from .openai_format import _pieces, to_plain


def _text(content: Any) -> Any:
    if isinstance(content, list) and all(isinstance(b, dict) and b.get("type") == "text" for b in content):
        return "".join(b.get("text", "") for b in content)
    return content


def canonical_request(kwargs: dict) -> dict:
    kw = to_plain(kwargs)
    messages: list[dict] = []
    names: dict[str, str] = {}
    for m in kw.get("messages") or []:
        role, content = m.get("role"), m.get("content")
        if isinstance(content, str):
            messages.append({"role": role, "content": content})
            continue
        texts, calls, results, other = [], [], [], []
        for b in content or []:
            t = b.get("type")
            if t == "text":
                texts.append(b.get("text", ""))
            elif t == "tool_use":
                names[b.get("id")] = b.get("name")
                calls.append({"id": b.get("id"), "name": b.get("name"), "arguments": b.get("input") or {}})
            elif t == "tool_result":
                r = {"role": "tool", "tool_call_id": b.get("tool_use_id"), "name": names.get(b.get("tool_use_id")),
                     "content": _text(b.get("content"))}
                if b.get("is_error"):
                    r["is_error"] = True
                results.append(r)
            elif t not in ("thinking", "redacted_thinking"):  # thinking follows from earlier responses
                other.append(b)
        if role == "assistant":
            messages.append({"role": "assistant", "content": "".join(texts) or None, "tool_calls": calls})
            continue
        messages.extend(results)
        if other:
            messages.append({"role": role, "content": [{"type": "text", "text": x} for x in texts] + other})
        elif texts or not results:
            messages.append({"role": role, "content": "\n".join(texts)})
    system = kw.get("system")
    tools = [t.get("name") for t in kw.get("tools") or []]
    params = {k: v for k, v in kw.items() if k not in ("model", "messages", "tools", "system")}
    return {"model": kw.get("model"), "system": _text(system) or "", "messages": messages, "tools": tools,
            "params": params}


def canonical_message(message: dict) -> dict:
    blocks = message.get("content") or []
    text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
    calls = [{"id": b.get("id"), "name": b.get("name"), "arguments": b.get("input") or {}}
             for b in blocks if b.get("type") == "tool_use"]
    return {"content": text or None, "tool_calls": calls}


def usage(message: dict) -> tuple[int, int] | None:
    u = message.get("usage")
    if not u:
        return None
    tin = sum(int(u.get(k) or 0) for k in ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"))
    return tin, int(u.get("output_tokens") or 0)


def message_from_canonical(message: dict, model: str, tokens_in: int = 0, tokens_out: int = 0) -> dict:
    """An Anthropic Message payload carrying a canonical message."""
    calls = message.get("tool_calls") or []
    blocks: list[dict] = []
    if message.get("content"):
        blocks.append({"type": "text", "text": message["content"]})
    blocks += [{"type": "tool_use", "id": c["id"], "name": c["name"], "input": c.get("arguments") or {}} for c in calls]
    return {"id": "msg_agentflight", "type": "message", "role": "assistant", "model": model, "content": blocks,
            "stop_reason": "tool_use" if calls else "end_turn", "stop_sequence": None,
            "usage": {"input_tokens": tokens_in, "output_tokens": tokens_out}}


def patch_kwargs(kwargs: dict, config: dict) -> dict:
    """Apply a forked config (model, system prompt) to a messages.create() call."""
    out = dict(kwargs)
    if config.get("model"):
        out["model"] = config["model"]
    if config.get("system_prompt") is not None:
        out["system"] = config["system_prompt"]
    return out


# ---- streaming ------------------------------------------------------------------------------

def assemble(events: list[dict]) -> dict:
    """The Message a stream of raw message events adds up to."""
    msg: dict[str, Any] = {"type": "message", "role": "assistant", "content": [], "usage": {}}
    json_bufs: dict[int, str] = {}
    for e in events:
        t = e.get("type")
        if t == "message_start":
            msg = copy.deepcopy(e.get("message") or {})
            msg["content"] = list(msg.get("content") or [])
            msg.setdefault("usage", {})
        elif t == "content_block_start":
            i = e.get("index", len(msg["content"]))
            while len(msg["content"]) <= i:
                msg["content"].append({})
            msg["content"][i] = copy.deepcopy(e.get("content_block") or {})
        elif t == "content_block_delta":
            i, d = e.get("index", 0), e.get("delta") or {}
            if i >= len(msg["content"]):
                continue
            b = msg["content"][i]
            kind = d.get("type")
            if kind == "text_delta":
                b["text"] = b.get("text", "") + d.get("text", "")
            elif kind == "input_json_delta":
                json_bufs[i] = json_bufs.get(i, "") + d.get("partial_json", "")
            elif kind == "thinking_delta":
                b["thinking"] = b.get("thinking", "") + d.get("thinking", "")
            elif kind == "signature_delta":
                b["signature"] = d.get("signature")
            elif kind == "citations_delta":
                b.setdefault("citations", []).append(d.get("citation"))
        elif t == "message_delta":
            d = e.get("delta") or {}
            for k in ("stop_reason", "stop_sequence"):
                if k in d:
                    msg[k] = d[k]
            msg["usage"].update({k: v for k, v in (e.get("usage") or {}).items() if v is not None})
    for i, buf in json_bufs.items():
        try:
            msg["content"][i]["input"] = json.loads(buf) if buf else {}
        except ValueError:
            msg["content"][i]["input"] = {"_raw": buf}
    return msg


def split(message: dict, *, words: bool = False) -> list[dict]:
    """Raw message stream events that add up to `message`. A replayed stream yields these."""
    use = dict(message.get("usage") or {})
    start = {**copy.deepcopy(message), "content": [], "stop_reason": None, "stop_sequence": None,
             "usage": {**use, "output_tokens": 0}}
    out: list[dict] = [{"type": "message_start", "message": start}]
    for i, b in enumerate(message.get("content") or []):
        kind = b.get("type")
        if kind == "text":
            out.append({"type": "content_block_start", "index": i, "content_block": {"type": "text", "text": ""}})
            for p in _pieces(b.get("text", ""), words) if b.get("text") else []:
                out.append({"type": "content_block_delta", "index": i, "delta": {"type": "text_delta", "text": p}})
        elif kind == "tool_use":
            out.append({"type": "content_block_start", "index": i,
                        "content_block": {"type": "tool_use", "id": b.get("id"), "name": b.get("name"), "input": {}}})
            out.append({"type": "content_block_delta", "index": i,
                        "delta": {"type": "input_json_delta", "partial_json": json.dumps(b.get("input") or {})}})
        elif kind == "thinking":
            out.append({"type": "content_block_start", "index": i,
                        "content_block": {"type": "thinking", "thinking": "", "signature": ""}})
            out.append({"type": "content_block_delta", "index": i,
                        "delta": {"type": "thinking_delta", "thinking": b.get("thinking", "")}})
            if b.get("signature"):
                out.append({"type": "content_block_delta", "index": i,
                            "delta": {"type": "signature_delta", "signature": b["signature"]}})
        else:
            out.append({"type": "content_block_start", "index": i, "content_block": copy.deepcopy(b)})
        out.append({"type": "content_block_stop", "index": i})
    out.append({"type": "message_delta", "delta": {"stop_reason": message.get("stop_reason"),
                                                   "stop_sequence": message.get("stop_sequence")},
                "usage": {"output_tokens": int(use.get("output_tokens") or 0)}})
    out.append({"type": "message_stop"})
    return out
