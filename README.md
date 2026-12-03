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

Connect your own app with three decorators. Agent Flight never runs your code itself: a **worker** next
to your code replays and forks runs when you ask for them in the UI.

It runs offline and needs no API key. The demo runs on a scripted model (more on that below), and any
OpenAI-compatible endpoint works, including a local [Ollama](https://ollama.com).

## Run it

```bash
make install   # Python venv + UI dependencies
make seed      # a day and a half of demo traffic, bugs included
make serve     # builds the UI, then serves everything on http://127.0.0.1:7400
```

For UI work, `make dev` runs the API with reload and the Vite dev server on http://localhost:5174.

To see connected apps, with the server running:

```bash
make example             # 8 tickets through an ordinary OpenAI-SDK agent (examples/pinecrest_app/app.py)
make example-anthropic   # the same agent on the Anthropic SDK: async, streaming (app_anthropic.py)
make worker              # a worker for both apps; now Replay and Fork work on their runs
```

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

## Connect your app

```bash
pip install agentflight            # from this repo for now: pip install -e path/to/agent-flight
export AGENTFLIGHT_URL=http://127.0.0.1:7400
```

```python
import agentflight
from openai import OpenAI

client = agentflight.wrap(OpenAI())        # or AsyncOpenAI(), Anthropic(), AsyncAnthropic()

@agentflight.tool                           # calls are recorded as tool steps
def get_order(order_id: str) -> dict: ...

@agentflight.tool(side_effect=True, sandbox=fake_refund)   # never re-run for real in a replay or fork
def issue_refund(order_id: str, amount: float) -> dict: ...

@agentflight.agent("support-agent", checks=my_checks)       # each call is one run
def answer(ticket: dict) -> str: ...
```

Then run a worker wherever that code can run (your laptop, a container next to the app, CI):

```bash
agentflight worker myapp.support         # modules or path/to/app.py, as many as you like
```

What each piece does:

- **`wrap(client)`** records model calls, sync or async, streaming or not:
  - the OpenAI SDK and OpenAI-compatible clients (Ollama, vLLM, Groq, Together, OpenRouter):
    `chat.completions.create()`;
  - the Anthropic SDK: `messages.create()` and `messages.stream()`.

  Requests and responses are stored in one common shape, so runs from either SDK look the same in
  the UI and the diff. A replay hands your code back the same response type it got originally.
- **Streams** pass straight through to your app as it reads them; the step is recorded when the
  stream ends (or is closed, or the run ends). A replayed stream yields the same content and tool
  calls, in fewer, larger chunks.
- **`@tool`** works on `def` and `async def` functions. It records a function's arguments and result, or the exception it raised (replays raise the
  same type with the same arguments). `side_effect=True` tools run their `sandbox` in replays and forks,
  or are stubbed if there is none.
- **`@agent`** (also on `async def`) makes each call one run and sends it to Agent Flight in the background; your app never
  waits on it. `checks(run)` flags incidents, `outcome(run)` says what the run did.
- **`agentflight.init(redact=fn)`** runs on every run before it leaves the process. Strip personal data
  there. `AGENTFLIGHT_DISABLED=1` turns recording off.
- Outside a run, wrapped clients and tools behave exactly as before.

**The worker** claims jobs from the server (`POST /api/worker/claim`), downloads the tape, runs your agent
against it, and uploads the result. Forking with a new prompt or model works without changing your code:
the worker swaps the system message and model in your app's own calls from the fork step on. Set
`AGENTFLIGHT_API_KEY` on the server and the clients to require a key for uploads and workers.

[`examples/pinecrest_app/app.py`](examples/pinecrest_app/app.py) is the demo agent rewritten as an
ordinary OpenAI-SDK app, and [`app_anthropic.py`](examples/pinecrest_app/app_anthropic.py) is the
same agent on `AsyncAnthropic`, streaming its replies and running tool calls concurrently. The lines
that connect them are marked `# agentflight`.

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

## Write an agent natively

Agents bundled with the server (like the demo) skip the worker: Agent Flight runs them in-process.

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
agentflight worker myapp.support   # replay and fork runs for an app's agents (several apps: list them)
agentflight replay run-abc123.json [--app myapp.support]  # replay a tape; exits 1 if it diverges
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
| POST | `/api/agents/{name}/runs` | Run a bundled agent live and record it |
| GET | `/api/jobs/{id}` | A queued replay or fork, and its result |
| POST | `/api/worker/claim`, `/api/worker/jobs/{id}/complete` | For workers |
| POST | `/mock/v1/chat/completions` | OpenAI-shaped stand-in model used by the example apps (streams too) |
| POST | `/mock/anthropic/v1/messages` | Anthropic-shaped stand-in model |

Replays and forks of connected apps return `202` with a job instead of a run.

## Layout

```
src/agentflight/
  model.py      Run and Step, signatures
  session.py    the context agents run in: record, replay, fork, sandboxed side effects
  agents.py     AgentSpec, registry, execute / replay / fork
  sdk.py        wrap(), @tool, @agent, run(): connect an existing app
  worker.py     claims replay and fork jobs and runs them next to the app's code
  openai_format.py  OpenAI payloads to and from the canonical step shape
  anthropic_format.py  Anthropic payloads to and from the canonical step shape
  mockllm.py    the scripted model behind OpenAI- and Anthropic-shaped endpoints
  diff.py       step alignment between two runs
  export.py     tape JSON and evalgate suites
  store.py      SQLite (data/agentflight.db)
  server.py     FastAPI
  llm.py        scripted and OpenAI-compatible model clients
  examples/support.py  the demo agent
examples/pinecrest_app/  the same agent as ordinary OpenAI- and Anthropic-SDK apps, connected with the SDK
ui/             Vite + React + TypeScript, Motion, Lucide
tests/          pytest
```

## Tests

```bash
make test   # pytest + TypeScript type check
```

## Limits

- The SDK is Python only. It wraps OpenAI-style chat completions and Anthropic messages; other APIs
  (OpenAI's Responses API, `with_raw_response`, `messages.stream(output_format=...)`, LangChain's own
  clients) aren't recorded. Streams record the first choice only (`n > 1` keeps choice 0).
- Replay is exact only if everything nondeterministic goes through a wrapped client or a `@tool`.
  Tools should take and return JSON data.
- A connected app's runs can be replayed and forked only while a worker for it is running.
- One SQLite file, and the UI's own endpoints have no auth (the API key covers uploads and workers). It is
  a local tool for now, not a hosted service.
