.PHONY: install seed serve dev ui test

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

test:
	.venv/bin/pytest -q
	cd ui && npx tsc -p .
