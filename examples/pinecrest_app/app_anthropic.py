"""The same support agent, written with the Anthropic SDK: async, streaming, async tools.

Connecting it took the lines marked `# agentflight`, the same as the OpenAI version
(app.py). It talks to Agent Flight's Anthropic-shaped stand-in model at /mock/anthropic, so
it needs no API key. To use Claude, set CLAUDE_URL to https://api.anthropic.com, CLAUDE_API_KEY,
and MODEL to a Claude model id. (Its own variable names, so an ANTHROPIC_BASE_URL already in
your environment doesn't send the demo to the real API by accident.)

    python examples/pinecrest_app/traffic.py --anthropic
    agentflight worker examples/pinecrest_app/app_anthropic.py
"""

from __future__ import annotations

import asyncio
import copy
import json
import os
import re

from anthropic import AsyncAnthropic

import agentflight  # agentflight
from agentflight.examples.support import CUSTOMERS, KB, ORDERS, PROMPT_V1, checks, outcome

agentflight.init()  # agentflight

client = agentflight.wrap(AsyncAnthropic(  # agentflight
    base_url=os.environ.get("CLAUDE_URL", "http://127.0.0.1:7400/mock/anthropic"),
    api_key=os.environ.get("CLAUDE_API_KEY", "not-needed"),
))
MODEL = os.environ.get("MODEL", "scripted-small")

db = {"orders": copy.deepcopy(ORDERS), "refunds": [], "outbox": []}
on_text = None  # set to a function to see replies stream in (traffic.py prints them)


# ---- tools: async, as they would be in an async web app ------------------------------------------

@agentflight.tool  # agentflight
async def lookup_customer(email: str) -> dict:
    customer = CUSTOMERS.get(email.lower().strip())
    if not customer:
        raise LookupError(f"no customer with email {email}")
    return {"email": email, **customer}


@agentflight.tool  # agentflight
async def get_order(order_id: str) -> dict:
    oid = order_id.upper().strip()
    if oid == "A1005":
        raise TimeoutError("carrier status API timed out after 5000 ms")
    if oid not in db["orders"]:
        raise LookupError(f"no order {oid}")
    return dict(db["orders"][oid])


@agentflight.tool  # agentflight
async def search_kb(query: str) -> dict:
    words = set(re.findall(r"[a-z]+", query.lower()))
    best = max(KB, key=lambda a: len(words & set(a["keywords"])))
    return {"id": best["id"], "title": best["title"], "body": best["body"]}


async def fake_refund(order_id: str, amount: float) -> dict:
    return {"refund_id": "rf_sandbox", "order_id": order_id, "amount": amount, "status": "sandboxed"}


async def fake_email(to: str, subject: str, body: str) -> dict:
    return {"message_id": "msg_sandbox", "to": to, "status": "sandboxed"}


@agentflight.tool(side_effect=True, sandbox=fake_refund)  # agentflight
async def issue_refund(order_id: str, amount: float) -> dict:
    refund = {"refund_id": f"rf_{len(db['refunds']) + 1:04d}", "order_id": order_id, "amount": amount, "status": "issued"}
    db["refunds"].append(refund)
    return refund


@agentflight.tool(side_effect=True, sandbox=fake_email)  # agentflight
async def send_email(to: str, subject: str, body: str) -> dict:
    db["outbox"].append({"to": to, "subject": subject, "body": body})
    return {"message_id": f"msg_{len(db['outbox']):04d}", "to": to, "status": "queued"}


TOOLS = {f.__name__: f for f in (lookup_customer, get_order, search_kb, issue_refund, send_email)}


def _schema(name: str, description: str, **params: str) -> dict:
    return {"name": name, "description": description,
            "input_schema": {"type": "object", "properties": {k: {"type": v} for k, v in params.items()},
                             "required": list(params)}}


TOOL_SCHEMAS = [
    _schema("lookup_customer", "Look up a customer's profile by email.", email="string"),
    _schema("get_order", "Get an order's items, total, status and refund state.", order_id="string"),
    _schema("search_kb", "Search the help-centre articles.", query="string"),
    _schema("issue_refund", "Refund an order to the original payment method.", order_id="string", amount="number"),
    _schema("send_email", "Send an email.", to="string", subject="string", body="string"),
]


async def run_tool(block) -> dict:
    try:
        result = await TOOLS[block.name](**block.input)
        return {"type": "tool_result", "tool_use_id": block.id, "content": json.dumps(result)}
    except Exception as e:
        return {"type": "tool_result", "tool_use_id": block.id, "is_error": True,
                "content": json.dumps({"error": f"{type(e).__name__}: {e}"})}


# ---- the agent --------------------------------------------------------------------------------

@agentflight.agent("pinecrest-claude", checks=checks, outcome=outcome)  # agentflight
async def answer(ticket: dict) -> str:
    messages: list = [{"role": "user", "content": f"Customer: {ticket['customer']}\n\n{ticket['message']}"}]
    for _ in range(8):
        async with client.messages.stream(model=MODEL, max_tokens=1024, system=PROMPT_V1,
                                          messages=messages, tools=TOOL_SCHEMAS) as stream:
            async for text in stream.text_stream:  # the reply reaches the customer as it's written
                if on_text:
                    on_text(text)
            msg = await stream.get_final_message()
        messages.append({"role": "assistant", "content": [b.model_dump(exclude_none=True) for b in msg.content]})
        calls = [b for b in msg.content if b.type == "tool_use"]
        if not calls:
            return "".join(b.text for b in msg.content if b.type == "text")
        messages.append({"role": "user", "content": list(await asyncio.gather(*(run_tool(c) for c in calls)))})
    raise RuntimeError("the agent hit its 8-turn limit without answering")
