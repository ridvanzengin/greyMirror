.PHONY: dev open check setup test test-backend test-frontend

dev:            ## start Ollama (if needed), backend and frontend; Ctrl-C stops everything
	@scripts/dev.sh

open:           ## same as dev, and open the browser when ready
	@scripts/dev.sh --open

check:          ## check prerequisites without starting anything
	@scripts/dev.sh --check

setup:          ## install backend and frontend dependencies
	cd backend && uv sync --extra kokoro --extra vad
	cd frontend && npm install

test: test-backend test-frontend   ## run all tests

test-backend:
	cd backend && uv run pytest -q

test-frontend:
	cd frontend && npx tsc -p tsconfig.json && npx vitest run
