# greyMirror

Local-first AI video calls: create personas and talk to a photorealistic AI character in a
Teams-style meeting. Everything (LLM, speech recognition, speech synthesis, talking-head video)
runs on your machine.

| Part | Where | Docs |
|---|---|---|
| Backend (FastAPI, engines, MuseTalk worker) | `backend/` | [backend/README.md](backend/README.md) |
| Frontend (React + Vite) | `frontend/` | below |
| Phase 0 feasibility report | `docs/feasibility-report.md` | |
| Benchmarks and avatar-asset pipeline | `experiments/` | |

## Run

Use two terminals, both starting in the repository root (`greyMirror/`). Ollama must be running.

Terminal 1, backend (first time: follow the prerequisites in backend/README.md):

```bash
cd backend
uv sync --extra kokoro
uv run uvicorn app.main:app --port 8000
```

Terminal 2, frontend:

```bash
cd frontend
npm install
npm run dev
```

Then open http://localhost:5180.

The backend log contains some harmless third-party warnings at startup (for example
"Torch version … has not been tested with coremltools" or "Defaulting to unsafe serialization"
for the VAE weights). Real problems show up as `ERROR` lines and in `/api/health`.

The backend's first start analyses each avatar's idle video (~90 s, cached afterwards); until
then meetings run voice-only and switch to video automatically. Engine status is shown at the
top right of the persona library.

## Frontend layout

```
frontend/src/
  api/          REST client + types mirroring the backend protocol
  meeting/      useMeeting (WebSocket session), MeetingView (stage, transcript, controls), protocol parsing
  media/        AudioScheduler (Web Audio on the wall clock), FrameBuffer, meeting clock math
  avatar/       AvatarPlayer: idle video synced to the meeting clock, talking frames on a canvas
  personas/     PersonaLibrary, PersonaEditor
  ui/           icons and small shared components
```

Frontend checks: `npm run typecheck`, `npm test`, `npm run build`.
