"""agentflight serve | seed | worker <app>... | replay <tape.json>"""

from __future__ import annotations

import argparse
import json
import sys


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="agentflight", description="A flight recorder for AI agents.")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve", help="run the API and UI")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=7400)
    s.add_argument("--reload", action="store_true")
    sub.add_parser("seed", help="replace the database with demo runs")
    r = sub.add_parser("replay", help="replay a tape file against the agent's current code; exits 1 if it diverges")
    r.add_argument("tape")
    r.add_argument("--app", help="module or .py file defining the agent (for SDK agents)")
    w = sub.add_parser("worker", help="replay and fork runs for the agents an app defines")
    w.add_argument("app", nargs="+", help="modules or .py files that define @agentflight.agent functions")
    w.add_argument("--url", help="Agent Flight server (default: $AGENTFLIGHT_URL or http://127.0.0.1:7400)")
    w.add_argument("--name", help="worker name shown in Agent Flight")
    w.add_argument("--once", action="store_true", help="handle queued jobs, then exit")
    args = p.parse_args(argv)

    if args.cmd == "serve":
        import uvicorn
        uvicorn.run("agentflight.server:create_app", factory=True, host=args.host, port=args.port, reload=args.reload)
        return 0
    if args.cmd == "seed":
        from .seed import main as seed_main
        seed_main()
        return 0
    if args.cmd == "worker":
        from . import sdk
        from .worker import Worker, load_target
        for target in args.app:
            load_target(target)
        if not sdk.AGENTS:
            print(f"{' '.join(args.app)} define no @agentflight.agent functions", file=sys.stderr)
            return 2
        worker = Worker(args.url, name=args.name)
        if args.once:
            while worker.run_once():
                pass
        else:
            worker.run_forever()
        return 0
    if args.cmd == "replay":
        from . import agents, sdk
        from .model import Run
        with open(args.tape) as f:
            run = Run.from_dict(json.load(f))
        if args.app:
            from .worker import load_target
            load_target(args.app)
        if run.agent in sdk.AGENTS:
            result = sdk.execute(run.agent, run, kind="replay")
        else:
            result = agents.replay(agents.get(run.agent), run)
        if result.divergence:
            print(f"✗ diverged at step {result.divergence['step']}: {result.divergence['reason']}")
            return 1
        print(f"✓ replayed {len(result.steps)} steps, all matched the tape")
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
