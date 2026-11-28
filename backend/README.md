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
  text.py              streaming sentence splitter, markdown/emoji cleanup for speech
  smoke.py             end-to-end engine check
  main.py              FastAPI app
```
