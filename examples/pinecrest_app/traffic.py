"""Send a handful of real tickets through the example app, as its users would.

    python examples/pinecrest_app/traffic.py               # the OpenAI SDK version (app.py)
    python examples/pinecrest_app/traffic.py --anthropic   # the async, streaming Anthropic version

Needs `agentflight serve` running (it hosts the stand-in models and receives the runs).
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import agentflight  # noqa: E402
from agentflight.examples.support import EXAMPLES  # noqa: E402


def openai_traffic() -> None:
    from app import answer
    for ticket in EXAMPLES:
        try:
            reply = answer(ticket)
        except Exception as e:
            reply = f"(failed: {e})"
        print(f"· {ticket['message'][:60]:<60} → {reply[:70]}")


async def anthropic_traffic() -> None:
    import app_anthropic
    app_anthropic.on_text = lambda t: print(t, end="", flush=True)  # replies print as they stream in
    for ticket in EXAMPLES:
        print(f"· {ticket['message'][:60]:<60} → ", end="", flush=True)
        try:
            await app_anthropic.answer(ticket)
        except Exception as e:
            print(f"(failed: {e})", end="")
        print()


if __name__ == "__main__":
    anthropic = "--anthropic" in sys.argv
    asyncio.run(anthropic_traffic()) if anthropic else openai_traffic()
    agentflight.flush()
    name = "pinecrest-claude" if anthropic else "pinecrest-app"
    print(f"\nRecorded. Open http://127.0.0.1:7400 and look for {name} runs.")
