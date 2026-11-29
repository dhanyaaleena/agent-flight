"""A customer's AI app, connected to Agent Flight.

This is an ordinary support agent written with the OpenAI SDK: a tool-calling loop over
plain Python functions. Connecting it took the lines marked `# agentflight`. Remove
them and it runs exactly the same, unrecorded.

It talks to Agent Flight's stand-in model at /mock/v1, so it needs no API key. Point
LLM_URL and MODEL at Ollama (http://localhost:11434/v1, llama3.2) or any OpenAI-compatible
API to use a real model.

    python examples/pinecrest_app/traffic.py         # send some tickets through it
    agentflight worker examples/pinecrest_app/app.py # let Agent Flight replay and fork its runs
"""

from __future__ import annotations

import copy
import json
import os
import re

from openai import OpenAI

import agentflight  # agentflight

# The shop's data and incident checks are borrowed from the bundled demo, to keep this short.
from agentflight.examples.support import CUSTOMERS, KB, ORDERS, PROMPT_V1, checks, outcome

agentflight.init(redact=None)  # agentflight: sends runs to AGENTFLIGHT_URL (default http://127.0.0.1:7400)

client = agentflight.wrap(OpenAI(  # agentflight: wrap() records every model call
    base_url=os.environ.get("LLM_URL", "http://127.0.0.1:7400/mock/v1"),
    api_key=os.environ.get("LLM_API_KEY", "not-needed"),
))
MODEL = os.environ.get("MODEL", "scripted-small")

# This app's "database". A real app would call its own services here.
db = {"orders": copy.deepcopy(ORDERS), "refunds": [], "outbox": []}


# ---- tools ----------------------------------------------------------------------------------

@agentflight.tool  # agentflight
def lookup_customer(email: str) -> dict:
    customer = CUSTOMERS.get(email.lower().strip())
    if not customer:
        raise LookupError(f"no customer with email {email}")
    return {"email": email, **customer}


@agentflight.tool  # agentflight
def get_order(order_id: str) -> dict:
    oid = order_id.upper().strip()
    if oid == "A1005":
        raise TimeoutError("carrier status API timed out after 5000 ms")
    if oid not in db["orders"]:
        raise LookupError(f"no order {oid}")
    return dict(db["orders"][oid])


@agentflight.tool  # agentflight
def search_kb(query: str) -> dict:
    words = set(re.findall(r"[a-z]+", query.lower()))
    best = max(KB, key=lambda a: len(words & set(a["keywords"])))
    return {"id": best["id"], "title": best["title"], "body": best["body"]}


# In replays and forks, side-effect tools never run for real. A sandbox version stands in;
# in a real app that's your payment provider's test mode, a fake mailer, and so on.
def fake_refund(order_id: str, amount: float) -> dict:
    return {"refund_id": "rf_sandbox", "order_id": order_id, "amount": amount, "status": "sandboxed"}


def fake_email(to: str, subject: str, body: str) -> dict:
    return {"message_id": "msg_sandbox", "to": to, "status": "sandboxed"}


@agentflight.tool(side_effect=True, sandbox=fake_refund)  # agentflight: never re-run for real in a replay or fork
def issue_refund(order_id: str, amount: float) -> dict:
    refund = {"refund_id": f"rf_{len(db['refunds']) + 1:04d}", "order_id": order_id, "amount": amount, "status": "issued"}
    db["refunds"].append(refund)
    return refund


@agentflight.tool(side_effect=True, sandbox=fake_email)  # agentflight
def send_email(to: str, subject: str, body: str) -> dict:
    db["outbox"].append({"to": to, "subject": subject, "body": body})
    return {"message_id": f"msg_{len(db['outbox']):04d}", "to": to, "status": "queued"}


TOOLS = {f.__name__: f for f in (lookup_customer, get_order, search_kb, issue_refund, send_email)}


def _schema(name: str, description: str, **params: str) -> dict:
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": {k: {"type": v} for k, v in params.items()},
                       "required": list(params)}}}


TOOL_SCHEMAS = [
    _schema("lookup_customer", "Look up a customer's profile by email.", email="string"),
    _schema("get_order", "Get an order's items, total, status and refund state.", order_id="string"),
    _schema("search_kb", "Search the help-centre articles.", query="string"),
    _schema("issue_refund", "Refund an order to the original payment method.", order_id="string", amount="number"),
    _schema("send_email", "Send an email.", to="string", subject="string", body="string"),
]


# ---- the agent --------------------------------------------------------------------------------

@agentflight.agent("pinecrest-app", checks=checks, outcome=outcome)  # agentflight: one call = one recorded run
def answer(ticket: dict) -> str:
    messages: list = [
        {"role": "system", "content": PROMPT_V1},
        {"role": "user", "content": f"Customer: {ticket['customer']}\n\n{ticket['message']}"},
    ]
    for _ in range(8):
        resp = client.chat.completions.create(model=MODEL, messages=messages, tools=TOOL_SCHEMAS, temperature=0)
        msg = resp.choices[0].message
        messages.append(msg)
        if not msg.tool_calls:
            return msg.content or ""
        for call in msg.tool_calls:
            try:
                result = TOOLS[call.function.name](**json.loads(call.function.arguments))
            except Exception as e:
                result = {"error": f"{type(e).__name__}: {e}"}
            messages.append({"role": "tool", "tool_call_id": call.id, "content": json.dumps(result)})
    raise RuntimeError("the agent hit its 8-turn limit without answering")
