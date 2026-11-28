# greyMirror

Local-first AI video calls: create personas and talk to a photorealistic AI character in a
Teams-style meeting. Everything (LLM, speech recognition, speech synthesis, talking-head video)
runs on your machine.

| Part | Where | Docs |
|---|---|---|
| Backend (FastAPI, engines, MuseTalk worker) | `backend/` | [backend/README.md](backend/README.md) |
| Frontend (React + Vite) | `frontend/` | below |
| **Project status, roadmap, open issues** | `docs/status.md` | |
| Phase 0 feasibility report | `docs/feasibility-report.md` | |
| Benchmarks and avatar-asset pipeline | `experiments/` | |

## Run

```bash
make dev        # checks prerequisites, installs missing dependencies, starts Ollama (if needed),
                # the backend (:8000) and the frontend (:5180); Ctrl-C stops everything
make open       # same, and opens the browser
make check      # only check prerequisites
make test       # backend and frontend tests
make test-e2e   # browser journey against the running app (E2E_MIC_WAV=question.wav adds the mic)
make dev AVATAR=ampixa   # try the experimental whole-face avatar engine (see backend/README.md)
```

First time on a new machine, follow the prerequisites in [backend/README.md](backend/README.md)
(Ollama model, whisper.cpp, and MuseTalk for the video avatar); `make check` tells you what is
missing.

The backend's first start analyses each avatar's talking loop (~90 s, cached afterwards); until
then meetings run voice-only and switch to video automatically.

The backend log contains some harmless third-party warnings at startup (for example
"Torch version … has not been tested with coremltools" or "Defaulting to unsafe serialization"
for the VAE weights). Real problems show up as `ERROR` lines and in `/api/health`.

### In a meeting

- Type in the transcript panel, or press **Unmute** and talk: the backend detects when you stop
  speaking (Silero VAD), transcribes it (whisper.cpp) and the character answers.
- Talking or typing while the character speaks interrupts it.
- Use headphones if you can: echo cancellation helps, but loud speakers can still trigger the mic.
- Past meetings are under **History** in the lobby. The header shows each engine's status and memory.
- After the first start everything runs offline (Kokoro's model and voices are cached once).

### Running it by hand

Two terminals from the repository root: `cd backend && uv sync --extra kokoro --extra vad && uv run
uvicorn app.main:app --port 8000`, and `cd frontend && npm install && npm run dev`.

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
