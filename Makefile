.PHONY: dev open check setup test test-backend test-frontend test-e2e

# Pick the avatar engine: make dev AVATAR=ampixa  (names from backend/config/models.yaml)
ifdef AVATAR
export GREYMIRROR_AVATAR := $(AVATAR)
endif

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

test-e2e:       ## browser journey against the running app (start it with make dev first); E2E_MIC_WAV=file.wav adds the mic
	cd frontend && npm run e2e
