.PHONY: setup lint test
setup:
	uv sync --locked

# Strict mypy needs the typed decorators from the optional adapters.
lint:
	uv run --locked ruff check .
	uv run --locked --extra mcp --extra api --extra ui mypy src/

test:
	uv run --locked pytest -q

.PHONY: eval-smoke
eval-smoke:
	uv run --locked fabx eval run

.PHONY: demo
demo:
	uv run --locked fabx demo

.PHONY: eval-full
eval-full:
	uv run --locked fabx eval full

.PHONY: index serve-mcp
index:
	uv run --locked fabx index

serve-mcp:
	uv run --locked --extra mcp --extra analytics fabx mcp serve

.PHONY: serve-api serve-ui check-integrations
serve-api:
	uv run --locked --extra api uvicorn fabx.api.main:app_from_env --factory --host 127.0.0.1

serve-ui:
	uv run --locked --extra ui streamlit run src/fabx/ui/app.py --server.address 127.0.0.1

check-integrations:
	uv run --locked --extra mcp --extra api --extra analytics pytest -q tests/mcp tests/rag tests/api tests/analytics
