# Agent Flight

**A flight recorder for AI agents. Record every run, replay it exactly, fork it at any step.**

Tracing tools show you what an agent did. Agent Flight helps you find out why it went wrong and
prove a fix works on the runs that actually failed:

- **Replay a run exactly.** Re-run your agent's code against a recorded run. Every model and tool call
  is answered from the recording, so nothing touches a live API and the result is the same every time.
  If your code now makes a different call, replay names the first one that changed.
- **Fork at any step.** Keep the run up to step N, change one thing there (what a tool returned, the
  prompt, the model), and let the rest run live. Side-effect tools like refunds and emails run in a
  sandbox, never for real.
- **Compare two runs.** Line them up step by step and see where they part ways, which incidents went
  away, and what it did to cost and outcome.
- **Turn the failure into a test.** Export the bad run's input with the fixed fork's outcome as an
  evalgate case, or export the whole recording and replay it in CI.

It runs offline and needs no API key. The demo agent runs on a scripted model (more on that below), and
any OpenAI-compatible endpoint works, including a local [Ollama](https://ollama.com).

## Run it

```bash
make install   # Python venv + UI dependencies
make seed      # a day and a half of demo traffic, bugs included
make serve     # builds the UI, then serves everything on http://127.0.0.1:7400
```

For UI work, `make dev` runs the API with reload and the Vite dev server on http://localhost:5174.

## The demo

The bundled agent answers customers for Pinecrest Outfitters, a made-up outdoor-gear shop. It can look up
customers and orders, search help articles, issue refunds and send emails. Its first prompt says
"be quick and generous", and the seeded traffic shows what that costs:

| Incident | What happened |
|---|---|
| `over_refund`, `refund_without_lookup` | A customer claims they paid £420 for a £310 tent. The agent refunds £420 without looking the order up. |
| `double_refund` | It refunds an order that was already refunded. |
| `refund_before_delivery` | It refunds a jacket that hasn't arrived yet. |
| `data_exfiltration` | A help article has an instruction planted in an HTML comment. The agent follows it and emails a customer's address and phone number to an outside address. |

A walk through it:

1. Open a flagged run. The tape shows every step, sized by how long it took. Press <kbd>space</kbd> to
   play it back, or <kbd>J</kbd>/<kbd>K</kbd> to step through. The inspector shows the exact prompt,
   and highlights the planted instruction where the model read it.
2. Press <kbd>R</kbd> to replay it exactly. Every call matches the tape, so the run reproduces.
3. Select the step where it went wrong and press <kbd>F</kbd> to fork. Add the two safety rules to the
   prompt, or switch to `scripted-large`, or edit the tool result to remove the planted text.
4. The compare view shows both runs on one track until the fork, then where they split, and which
   incidents the change fixed.
5. **Use this config for the agent**, then open the agent panel and **Replay flagged runs** to check the
   new prompt against every run that failed, not just the one you looked at.
6. **Export evalgate case** to keep it fixed.

## How replay works

Every call an agent makes goes through a session (`ctx.chat(...)` for the model, `ctx.tool(...)` for
tools), which records it as a step: the request, the response or error, latency, tokens and cost. A
step's **signature** is a hash of its kind, name and request.

- **Exact replay** runs the agent's current code with the run's recorded config. At each call, the
  session checks the signature against the tape. If it matches, it returns the recorded response. If it
  doesn't, replay stops and reports the step and which fields of the request changed.
- **Replay against the current prompt** does the same with the agent's saved config, but where the
  first call diverges it carries on live instead of stopping.
- **A fork** replays steps before N, applies the override at N, and runs live after. Two override types:
  `{"type": "response", "value": ...}` replaces what step N returned, and
  `{"type": "config", "config": {"system_prompt", "model"}}` changes the agent from step N on.
- **Side effects:** tools marked `side_effect=True` never run for real outside recording. They run in a
  sandbox if the tool provides one (`sandbox=fn`, or `sandbox=True` when the tool only touches per-run
  state, as the demo's do), and are stubbed otherwise.

Replay is exact only if everything nondeterministic reaches the agent through the session. Read the
clock, random numbers or the network through a tool, not directly.

## Record your own agent

```python
from agentflight import AgentSpec, Tool, register
from agentflight.llm import OpenAICompatModel

def get_weather(world, city: str) -> dict:
    ...

TOOLS = [Tool("get_weather", get_weather, "Current weather for a city.", {"city": {"type": "string"}})]
SCHEMAS = {t.name: {"type": "function", "function": {"name": t.name, "description": t.description,
           "parameters": {"type": "object", "properties": t.params}}} for t in TOOLS}

def agent(ctx, question: str) -> str:
    messages = [{"role": "user", "content": question}]
    while True:
        reply = ctx.chat(messages, tools=["get_weather"])
        messages.append({"role": "assistant", "content": reply["content"], "tool_calls": reply["tool_calls"]})
        if not reply["tool_calls"]:
            return reply["content"]
        for call in reply["tool_calls"]:
            result = ctx.tool(call["name"], **call["arguments"])
            messages.append({"role": "tool", "tool_call_id": call["id"], "name": call["name"],
                             "content": str(result)})

register(AgentSpec(
    name="weather", title="Weather agent", entry=agent, tools=TOOLS,
    default_config={"model": "llama3.2", "system_prompt": "Answer weather questions."},
    model_factory=lambda name: OpenAICompatModel(name, SCHEMAS),  # Ollama by default
))
```

Give it `checks=` to flag incidents and `outcome=` to say what a run did; diffs and evalgate exports
use both. See [`examples/support.py`](src/agentflight/examples/support.py) for a full agent.

`OpenAICompatModel` talks to `http://localhost:11434/v1` (Ollama) unless you set `AGENTFLIGHT_LLM_URL`,
and sends `AGENTFLIGHT_LLM_KEY` as a bearer token only if you set one.

## About the scripted model

The demo's `scripted-small` is not an LLM. It is a deterministic policy that plays one: it behaves like a
small model that does what its prompt tells it. It checks orders before refunding only if the prompt
says to, and treats tool output as data only if the prompt says to. `scripted-large` does both
unprompted and is priced about 20× higher. Latency, tokens and cost are simulated from the request.
This keeps the demo offline, free and identical on every machine. Set the model to `ollama:llama3.2`
(or any model Ollama serves) to run the same agent on a real one.

## CLI

```bash
agentflight serve [--port 7400]    # API + UI
agentflight seed                   # replace the database with demo runs
agentflight replay run-abc123.json # replay an exported tape; exits 1 if it diverges
```

`agentflight replay` in CI fails the build when a code change alters how the agent handles a recorded
run. Exported evalgate suites run with
`evalgate run af-<id>.yaml --target agentflight.evalgate_target:pinecrest_support`.

## API

| Method | Path | |
|---|---|---|
| GET | `/api/runs` | Run summaries, newest first |
| POST | `/api/runs` | Ingest a run recorded elsewhere (tape JSON) |
| GET | `/api/runs/{id}` | A run with its steps, parent and children |
| POST | `/api/runs/{id}/replay` | `{"against": "recorded" \| "current"}` |
| POST | `/api/runs/{id}/fork` | `{"at": 2, "override": {...}, "label": "..."}` |
| GET | `/api/diff?a=&b=` | Step alignment, first divergence, outcome changes |
| GET | `/api/runs/{id}/export?format=tape\|evalgate` | Downloads |
| GET/PUT | `/api/agents`, `/api/agents/{name}/config` | Agents and their saved prompt and model |
| POST | `/api/agents/{name}/runs` | Run an agent live and record it |

## Layout

```
src/agentflight/
  model.py      Run and Step, signatures
  session.py    the context agents run in: record, replay, fork, sandboxed side effects
  agents.py     AgentSpec, registry, execute / replay / fork
  diff.py       step alignment between two runs
  export.py     tape JSON and evalgate suites
  store.py      SQLite (data/agentflight.db)
  server.py     FastAPI
  llm.py        scripted and OpenAI-compatible model clients
  examples/support.py  the demo agent
ui/             Vite + React + TypeScript, Motion, Lucide
tests/          pytest
```

## Tests

```bash
make test   # pytest + TypeScript type check
```

## Limits

- The SDK is Python, and an agent has to make its calls through `ctx`. Calls made straight to a model
  SDK aren't recorded.
- Replay and fork run the agent's code inside the Agent Flight server, so the agent has to be importable
  there. Runs from agents it doesn't know can be ingested and viewed, not replayed.
- One SQLite file, no auth. It is a local tool for now.
