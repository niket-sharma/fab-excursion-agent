.PHONY: setup lint test
setup:
	uv sync --locked

lint:
	uv run --locked ruff check .
	uv run --locked mypy src/

test:
	uv run --locked pytest -q

.PHONY: eval-smoke
eval-smoke:
	uv run --locked fabx eval run

.PHONY: demo
demo:
	uv run --locked fabx demo
