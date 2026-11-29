"""Send a handful of real tickets through the example app, as its users would.

Needs `agentflight serve` running (it hosts the stand-in model and receives the runs).
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import agentflight  # noqa: E402
from agentflight.examples.support import EXAMPLES  # noqa: E402
from app import answer  # noqa: E402

if __name__ == "__main__":
    for ticket in EXAMPLES:
        try:
            reply = answer(ticket)
        except Exception as e:
            reply = f"(failed: {e})"
        print(f"· {ticket['message'][:60]:<60} → {reply[:70]}")
    agentflight.flush()
    print("\nRecorded. Open http://127.0.0.1:7400 and look for pinecrest-app runs.")
