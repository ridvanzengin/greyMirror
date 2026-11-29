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

### Avatar (MuseTalk 1.5)

MuseTalk runs in its own Python environment as a worker process (`workers/musetalk_worker.py`),
because it pins old diffusers/transformers versions. From the repo root:

```bash
git clone --depth 1 https://github.com/TMElyralab/MuseTalk vendor/MuseTalk
cd vendor/MuseTalk
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python torch torchvision "diffusers==0.30.2" "transformers==4.39.2" \
    "accelerate==0.28.0" "numpy<2" opencv-python soundfile librosa einops omegaconf face-alignment \
    "huggingface_hub<0.26" coremltools gdown
# weights (~3.7 GB)
.venv/bin/huggingface-cli download TMElyralab/MuseTalk --local-dir models \
    --include "musetalkV15/musetalk.json" "musetalkV15/unet.pth"
.venv/bin/huggingface-cli download stabilityai/sd-vae-ft-mse --local-dir models/sd-vae \
    --include config.json diffusion_pytorch_model.bin
.venv/bin/huggingface-cli download openai/whisper-tiny --local-dir models/whisper \
    --include config.json pytorch_model.bin preprocessor_config.json
mkdir -p models/face-parse-bisent
curl -L https://download.pytorch.org/models/resnet18-5c106cde.pth -o models/face-parse-bisent/resnet18-5c106cde.pth
.venv/bin/gdown 154JgKpzCPW82qINcVieuPH3fZ2e0P812 -O models/face-parse-bisent/79999_iter.pth
# re-save the (official PyTorch) ResNet weights in the current format so torch.load's safe mode accepts them
.venv/bin/python -c "import torch; p='models/face-parse-bisent/resnet18-5c106cde.pth'; torch.save(torch.load(p, weights_only=False), p)"
# convert the UNet to Core ML (runs on the Neural Engine; ~1 min)
.venv/bin/python ../../experiments/avatar_musetalk/coreml_unet.py 4
# lip transfer (real lip texture over MuseTalk's mouth): MediaPipe + its face landmarker model
uv pip install --python .venv/bin/python mediapipe==1.2.3
mkdir -p ../../models/mediapipe && curl -L -o ../../models/mediapipe/face_landmarker.task \
    https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
```

### Avatar engines

`config/models.yaml` defines several engines under `avatar_engines`; `avatar:` picks one, and
`GREYMIRROR_AVATAR=<name>` (or `make dev AVATAR=<name>`) overrides it:

| Name | What moves | Notes |
|---|---|---|
| `musetalk` (default) | lips, over the avatar's pre-rendered talking loop | setup below |
| `ampixa` (experimental) | whole face: lips, expression, head motion, speech-rhythm gestures, optional emotion | [Ampixa/talkinghead](https://github.com/Ampixa/talkinghead), Apache-2.0; animates the portrait |
| `none` | nothing (voice only) | |

Ampixa setup (from the repo root; weights, ~170 MB, download on first use):

```bash
git clone --depth 1 https://github.com/Ampixa/talkinghead vendor/ampixa/src
cd vendor/ampixa && uv venv --python 3.11 .venv && uv pip install --python .venv/bin/python ./src
```

Known Ampixa limitation: it animates from the still portrait with its own head motion, so the
crossfade back to the idle loop can briefly show a double image when the poses differ.

Avatar assets (`data/avatars/<id>/`) are made with `experiments/avatar_source/make_loops.py`
from one portrait:

| File | `avatar.json` key | Purpose |
|---|---|---|
| `portrait.png` | `portrait` | tiles, previews; Ampixa animates it |
| `listen.mp4` | `idle_video` | shown while listening: the still pose with the same blinks plus a few small nods / a glance, so switching to and from talking only changes the mouth |
| `still.mp4` | `talk_video` | MuseTalk's talking base: neutral pose, blinks only |
| `gestures.json` + `gestures/*.mp4` | `gestures` | speech-timed gesture library (below) |

**Bundled characters.** The seed personas (`backend/seed/personas/`) are Maya, Elena, Hana and
Claire. Each new bundled persona is copied into `data/personas/` once (`.seeded` remembers which,
so deleted or edited personas are left alone). Their avatars are not in git (`data/` is ignored);
build each one from its portrait (~12 min each), then add an `avatar.json` like Maya's:

| Avatar | Portrait | Voice |
|---|---|---|
| maya | `experiments/avatar_source/out/portrait_42_seed_42.png` | af_heart |
| elena | `.../portrait_11_seed_11.png` | af_bella |
| hana | `.../portrait_23_seed_23.png` | af_nicole |
| claire | `.../portrait_77_seed_77.png` | af_sarah |

```sh
cd vendor/LivePortrait
.venv/bin/python ../../experiments/avatar_source/make_loops.py --styles still,listen,gestures \
    --image ../../experiments/avatar_source/out/portrait_11_seed_11.png --out-dir ../../data/avatars/elena
```

A persona whose avatar is missing still works, voice only.

**Speech-timed gestures (MuseTalk).** The gesture clips (small nod, nod, double nod, eyebrow raise,
raise + nod, tilts, glances) all start and end at the still pose. For each sentence the backend
finds stressed syllables in the TTS audio (loudness peaks, `app/meeting/gestures.py`), picks
clips and places them so each clip's peak lands on a stress; MuseTalk renders the lips over the
still base with those clips spliced in. Without a `gestures` entry the lips are rendered over
`talk_video` as a plain loop (e.g. the older `speaking.mp4` with fixed gestures).

Avatars must be **prepared** once: the worker analyses the idle video (~90 s for 250 frames)
and caches the result in `data/avatars/<id>/.musetalk/`. The backend does this in the background
at startup; later starts load the cache in a few seconds. Set `avatar.provider: none` in
`config/models.yaml` to run voice-only.

Quality measures in the MuseTalk path: face boxes and blend masks are smoothed over time during
preparation (detector noise made the mouth patch shake; mean box jump 0.62 → 0.15 px), and
`latent_smoothing` (default 0.25) blends each frame with the previous one before decoding to
reduce teeth flicker. MuseTalk generates the face at 256 px, which limits teeth detail; a better
decoder does not help (measured identical sharpness with the full SD-VAE).

**Lip transfer.** MuseTalk's lips come out thinner, paler and blurrier than the avatar's own
(upper lip −27 %, lightness L 90 vs 79 in the idle video). With `lip_transfer.enabled`, the worker
tracks the lip contour on each rendered frame (MediaPipe Face Landmarker) and warps the base frame's
real lips onto it, keeping MuseTalk's teeth and timing (`workers/_lip_transfer.py`). Measured: lip
colour back to the idle value, upper lip 0.038 → 0.046 (idle 0.052), ~12 ms per frame in the
blend thread, rendering still ~24 fps. If the landmarker file is missing the worker runs without it.
Comparison tools: `experiments/lipsync_eval/`.

Rendering speed on an M3 Pro: ~24 fps while the LLM and TTS are also running, so talking frames
are rendered at 20 fps (`avatar.fps`) to keep headroom. Each reply waits `avatar.lead_ms` (600 ms)
before its first sentence plays so the first frames are ready in time.

## Run

```bash
cd backend
uv sync --extra kokoro --extra vad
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
PCM, scheduled to start at a wall-clock `start_at`. With an avatar, `video_frame` headers + JPEG
binary frames follow, each with the wall-clock time `at` it should be shown. While idle, the
client plays the avatar's idle loop at frame `floor((Date.now() - epoch_ms) / 1000 * fps) % frames`;
talking frames are rendered over exactly that idle frame, so switching is seamless. Sending a
new `user_text` (or `interrupt`) stops the reply; the client should stop its playback too. The
character only remembers what it actually said.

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
    avatar_musetalk.py client for the MuseTalk worker process
workers/
  musetalk_worker.py   MuseTalk in its own venv: prepare avatars, render talking frames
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
