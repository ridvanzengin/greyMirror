# greyMirror backend

FastAPI service that owns the AI engines (LLM, speech recognition, speech synthesis, avatar).
Every engine sits behind an interface in `app/engines/base.py`; which implementation runs and
with which model is set only in `config/models.yaml`.

## Prerequisites (macOS, Apple Silicon)

```bash
brew install uv cmake espeak-ng ffmpeg
# Ollama with the configured model
ollama pull qwen3:4b-instruct-2507-q4_K_M
# whisper.cpp server + model (from the repo root)
git clone --depth 1 https://github.com/ggml-org/whisper.cpp vendor/whisper.cpp
cmake -S vendor/whisper.cpp -B vendor/whisper.cpp/build -DGGML_METAL=ON -DCMAKE_BUILD_TYPE=Release
cmake --build vendor/whisper.cpp/build -j --config Release
sh vendor/whisper.cpp/models/download-ggml-model.sh small.en
```

Kokoro downloads its weights (~330 MB, Apache 2.0) from Hugging Face on first start.

## Run

```bash
cd backend
uv sync --extra kokoro
uv run uvicorn app.main:app --port 8000
curl localhost:8000/api/health        # status of every engine
```

The backend starts and stops `whisper-server` itself. If an engine fails to load (missing model,
Ollama not running, out of memory) the app still starts and `/api/health` reports why.

## Data

User data lives in `data/` at the repo root (gitignored; override with `GREYMIRROR_DATA_DIR`):

```
data/
  personas/<id>.json          one file per persona (seeded with backend/seed/personas on first run)
  avatars/<id>/avatar.json    avatar metadata + its portrait and idle-loop video
```

To add an avatar, create a folder with `avatar.json`:

```json
{"id": "maya", "name": "Maya", "portrait": "portrait.png", "idle_video": "idle.mp4",
 "source": "how it was made", "license": "license of the assets"}
```

## API

| Method | Path | |
|---|---|---|
| GET | `/api/health` | engine status |
| GET | `/api/voices` | TTS voices |
| GET / POST | `/api/personas` | list / create |
| GET / PUT / DELETE | `/api/personas/{id}` | read / replace / delete |
| POST | `/api/personas/{id}/duplicate` | copy with a new id and "(copy)" name |
| GET | `/api/avatars` | avatar library |
| GET | `/api/avatars/{id}/portrait` · `/idle` | avatar media |

| GET | `/api/transcripts` | saved meetings, newest first |
| GET | `/api/transcripts/{meeting_id}` | one meeting's transcript |
| WS | `/ws/meeting` | live conversation (protocol below) |

Interactive docs: http://localhost:8000/docs

### Meeting WebSocket

The full protocol is documented at the top of `app/api/conversation.py`. In short: the client
sends `start` (persona id), then `user_text` messages; the server streams `reply_text` deltas for
captions and, per sentence, an `audio` JSON header followed by one binary frame of 16-bit mono
PCM. Sending a new `user_text` (or `interrupt`) while the character is talking stops the reply;
the character only remembers what it actually said.

Transcripts are saved to `data/transcripts/<meeting_id>.jsonl` when the persona's
`history.persist` is on. Each persona's `history.max_turns` limits how much of the conversation
the LLM sees.

## Smoke test without the web app

```bash
uv run python -m app.smoke "What makes a good onboarding flow?"   # LLM -> TTS -> smoke_reply.wav
uv run python -m app.smoke --audio question.wav                    # STT -> LLM -> TTS
```

Latency for each stage is logged (`llm first_token=…`, `stt took=…`, `tts took=…`).

## Tests

```bash
uv run pytest
```

## Layout

```
app/
  config.py            load + validate config/models.yaml
  engines/
    base.py            interfaces: LLMEngine, STTEngine, TTSEngine, AvatarEngine
    registry.py        build engines from config, start/stop, health
    llm_ollama.py      streaming chat via Ollama
    stt_whisper_cpp.py managed whisper-server child process
    tts_kokoro.py      Kokoro-82M in a worker thread
  personas/
    models.py          persona schema (Pydantic)
    store.py           file-based store with atomic writes
    prompt.py          persona -> LLM system prompt
  avatars.py           avatar library (data/avatars)
  meeting/
    meeting.py         Meeting, Participant (own LLM context), shared transcript
    pipeline.py        one reply: LLM -> sentences -> TTS, pipelined and cancellable
    transcripts.py     append-only transcript files
  api/library.py       persona + avatar routes
  api/conversation.py  meeting WebSocket + transcript routes
  text.py              streaming sentence splitter, markdown/emoji cleanup for speech
  smoke.py             end-to-end engine check
  main.py              FastAPI app
```
