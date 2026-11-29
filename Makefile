.PHONY: install seed serve dev ui test example worker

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

# The example app: a normal OpenAI-SDK agent connected with the SDK. Needs `make serve` running.
example:
	.venv/bin/python examples/pinecrest_app/traffic.py

worker:
	.venv/bin/agentflight worker examples/pinecrest_app/app.py

test:
	.venv/bin/pytest -q
	cd ui && npx tsc -p .
