#!/usr/bin/env bash
# Start greyMirror for local development: checks prerequisites, installs missing dependencies,
# runs Ollama (if it is not already running), the backend and the frontend, and stops
# everything it started on Ctrl-C.
#
#   scripts/dev.sh           start everything
#   scripts/dev.sh --check   only check prerequisites
#   scripts/dev.sh --open    start and open the browser when ready
#   GREYMIRROR_AVATAR=ampixa scripts/dev.sh   use another avatar engine from models.yaml
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BACKEND_PORT="${BACKEND_PORT:-8000}"
FRONTEND_PORT="${FRONTEND_PORT:-5180}"
OLLAMA_URL="${OLLAMA_URL:-http://127.0.0.1:11434}"
MODE="run"; OPEN=0
for arg in "$@"; do
  case "$arg" in
    --check) MODE="check" ;;
    --open) OPEN=1 ;;
    -h|--help) sed -n '2,9p' "$0"; exit 0 ;;
    *) echo "unknown option: $arg" >&2; exit 2 ;;
  esac
done

bold=$'\e[1m'; red=$'\e[31m'; green=$'\e[32m'; yellow=$'\e[33m'; dim=$'\e[2m'; reset=$'\e[0m'
ok()   { echo "  ${green}✓${reset} $*"; }
warn() { echo "  ${yellow}!${reset} $*"; }
fail() { echo "  ${red}✗${reset} $*"; FAILED=1; }
FAILED=0

config_value() {  # a value from the resolved config (honours GREYMIRROR_AVATAR): config_value avatar.python
  (cd "$ROOT/backend" && .venv/bin/python - "$1" <<'PY' 2>/dev/null)
import sys
from app.config import load_config
cfg = load_config()
for key in sys.argv[1].split("."):
    cfg = getattr(cfg, key, None)
print(cfg if cfg is not None else "")
PY
}

port_busy() { lsof -nP -iTCP:"$1" -sTCP:LISTEN >/dev/null 2>&1; }

# ------------------------------------------------------------------ checks
cd "$ROOT"
echo "${bold}Checking prerequisites${reset}"
for tool in uv node npm ffmpeg; do
  command -v "$tool" >/dev/null && ok "$tool" || fail "$tool not found (brew install $tool)"
done
command -v espeak-ng >/dev/null && ok "espeak-ng" || fail "espeak-ng not found (brew install espeak-ng) — Kokoro needs it"
if curl -fs -m 2 "$OLLAMA_URL/api/version" >/dev/null; then ok "Ollama running"
elif command -v ollama >/dev/null; then warn "Ollama installed but not running — will start it"
else fail "Ollama not installed (https://ollama.com)"; fi

if [ ! -x backend/.venv/bin/python ]; then
  warn "backend environment missing — installing"
  (cd backend && uv sync -q --extra kokoro --extra vad) || fail "backend install failed"
else
  (cd backend && uv sync -q --extra kokoro --extra vad) || fail "backend dependencies could not be synced"
  ok "backend environment"
fi

LLM_MODEL="$(config_value llm.model)"
if [ -n "$LLM_MODEL" ] && command -v ollama >/dev/null; then
  if ollama list 2>/dev/null | awk '{print $1}' | grep -qx "$LLM_MODEL"; then ok "LLM model $LLM_MODEL"
  elif curl -fs -m 2 "$OLLAMA_URL/api/version" >/dev/null; then fail "LLM model missing: ollama pull $LLM_MODEL"
  else warn "cannot check LLM model until Ollama runs ($LLM_MODEL)"; fi
fi
for key in stt.server_binary stt.model_path; do
  p="$(config_value "$key")"
  [ -e "$ROOT/$p" ] || [ -e "$p" ] && ok "$key" || fail "$key not found: $p (see backend/README.md)"
done
case "$(config_value avatar.provider)" in
  musetalk)
    py="$(config_value avatar.python)"; ml="$(config_value avatar.unet_coreml)"
    if [ -e "$ROOT/$py" ] && [ -e "$ROOT/$ml" ]; then ok "avatar: MuseTalk"
    else warn "MuseTalk not set up ($py / $ml) — meetings will be voice-only (see backend/README.md)"; fi ;;
  ampixa)
    py="$(config_value avatar.python)"
    if [ -e "$ROOT/$py" ]; then ok "avatar: Ampixa (experimental)"
    else warn "Ampixa not set up ($py) — meetings will be voice-only (see backend/README.md)"; fi ;;
  none) ok "avatar: off (voice only)" ;;
  *) fail "avatar configuration could not be read (check backend/config/models.yaml)" ;;
esac

if [ ! -d frontend/node_modules ] || [ frontend/package-lock.json -nt frontend/node_modules/.package-lock.json ]; then
  warn "frontend dependencies missing or outdated — installing"
  (cd frontend && npm install --silent) || fail "npm install failed"
else
  ok "frontend dependencies"
fi
for port in "$BACKEND_PORT" "$FRONTEND_PORT"; do
  port_busy "$port" && fail "port $port is already in use (lsof -nP -iTCP:$port -sTCP:LISTEN)"
done

if [ "$FAILED" = 1 ]; then echo "${red}Fix the items above and run again.${reset}"; exit 1; fi
[ "$MODE" = "check" ] && { echo "${green}All good.${reset}"; exit 0; }

# ------------------------------------------------------------------ run
PIDS=()
cleanup() {
  trap - INT TERM EXIT
  echo; echo "${bold}Stopping…${reset}"
  for pid in "${PIDS[@]}"; do kill "$pid" 2>/dev/null; done
  wait 2>/dev/null
  echo "Stopped."
}
trap cleanup INT TERM EXIT

prefix() { local tag="$1"; while IFS= read -r line; do echo "${dim}[$tag]${reset} $line"; done; }

if ! curl -fs -m 2 "$OLLAMA_URL/api/version" >/dev/null; then
  echo "${bold}Starting Ollama${reset}"
  ollama serve 2>&1 | prefix ollama &
  PIDS+=($!)
  for _ in $(seq 1 30); do curl -fs -m 1 "$OLLAMA_URL/api/version" >/dev/null && break; sleep 0.5; done
fi

echo "${bold}Starting backend on :$BACKEND_PORT${reset} ${dim}(first start prepares avatars, can take minutes)${reset}"
(cd backend && exec uv run uvicorn app.main:app --port "$BACKEND_PORT") 2>&1 | prefix backend &
PIDS+=($!)
echo "${bold}Starting frontend on :$FRONTEND_PORT${reset}"
(cd frontend && exec npx vite --port "$FRONTEND_PORT" --strictPort) 2>&1 | prefix frontend &
PIDS+=($!)

for _ in $(seq 1 120); do
  curl -fs -m 1 "http://127.0.0.1:$BACKEND_PORT/api/health" >/dev/null && break
  sleep 1
done
URL="http://localhost:$FRONTEND_PORT"
echo; echo "${green}${bold}greyMirror is running:${reset} $URL   ${dim}(Ctrl-C to stop)${reset}"; echo
[ "$OPEN" = 1 ] && command -v open >/dev/null && open "$URL"
wait
