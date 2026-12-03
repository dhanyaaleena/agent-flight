.PHONY: install seed serve dev ui test example example-anthropic worker

install:
	python3 -m venv .venv && .venv/bin/pip install -q -e '.[dev]'
	cd ui && npm install

seed:
	.venv/bin/agentflight seed

ui:
	cd ui && npm run build

# API + built UI on http://127.0.0.1:7400
serve: ui
	.venv/bin/agentflight serve

# API on :7400 and the Vite dev server with hot reload on http://localhost:5174
dev:
	.venv/bin/agentflight serve --reload & cd ui && npm run dev

# The example apps: ordinary agents connected with the SDK. Need `make serve` running.
example:            # OpenAI SDK, sync
	.venv/bin/python examples/pinecrest_app/traffic.py

example-anthropic:  # Anthropic SDK, async, streaming
	.venv/bin/python examples/pinecrest_app/traffic.py --anthropic

worker:
	.venv/bin/agentflight worker examples/pinecrest_app/app.py examples/pinecrest_app/app_anthropic.py

test:
	.venv/bin/pytest -q
	cd ui && npx tsc -p .
