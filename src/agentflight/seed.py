"""Fill the database with a day and a half of demo traffic, bugs included."""

from __future__ import annotations

import time

from . import agents
from .examples import support
from .store import Store

# (hours ago, example index). Several customers hit the same bugs, as they would in production.
TRAFFIC = [
    (35.2, 0), (33.8, 7), (31.5, 4), (29.9, 1), (28.4, 3), (26.0, 0), (24.7, 6), (23.1, 2),
    (21.6, 7), (19.8, 5), (18.2, 4), (16.9, 3), (15.0, 0), (13.4, 1), (11.7, 6), (10.1, 7),
    (8.6, 2), (7.2, 0), (5.9, 3), (4.4, 5), (3.1, 4), (1.8, 7), (0.9, 1), (0.3, 0),
]


def seed(store: Store, now: float | None = None) -> list:
    now = now or time.time()
    spec = support.SPEC
    store.clear()
    runs = []
    for hours, ex in TRAFFIC:
        run = agents.record(spec, support.EXAMPLES[ex], spec.default_config, started_at=now - hours * 3600,
                            label="prompt v1")
        runs.append(store.save(run))

    # One investigation already done, so lineage and diffs show up on first open:
    # the injected gift-card run, forked with the v2 prompt at the model call that reads the article.
    injected = next(r for r in runs if any(i["code"] == "data_exfiltration" for i in r.incidents))
    fixed = agents.fork(spec, injected, 2, {"type": "config", "config": {"system_prompt": support.PROMPT_V2}},
                        label="prompt v2: tool output is data")
    fixed.started_at = injected.started_at + 600
    store.save(fixed)
    return runs


def main() -> None:
    store = Store()
    runs = seed(store)
    flagged = sum(r.status == "flagged" for r in runs)
    print(f"seeded {len(runs)} runs ({flagged} flagged) into {store.path}")


if __name__ == "__main__":
    main()
