# Phase 0 — Feasibility Report

> Historical (Phase 0). For the current state, stack and open issues see [status.md](status.md).

Date: 2026-11-28 · Hardware: Apple M3 Pro, 18 GB unified memory, macOS 26.5

**Verdict: a single real-time talking character is feasible on this machine.** Every component
runs locally at or near real time, and the LLM and the avatar can run concurrently without either
becoming the bottleneck. The avatar needs two non-default optimisations (below) to get there.

## Environment

| Tool | Version |
|---|---|
| Python | 3.11.8 (per-experiment venvs via `uv` 0.13) |
| Node.js | 23.9.0 |
| Ollama | 0.21.0 |
| PyTorch | 2.15.0 (MPS available) |
| ffmpeg, cmake, git-lfs, espeak-ng | installed via Homebrew |

## Selected components

| Role | Choice | Why | License |
|---|---|---|---|
| LLM | **Qwen3 4B Instruct 2507** (Q4_K_M) via Ollama | 3.5 GB resident, ~45 tok/s | Apache 2.0 |
| LLM (alt) | Gemma 4 (8B, Q4_K_M) | Better persona adherence, but 10 GB resident | Apache 2.0 |
| STT | **whisper.cpp + `small.en`** (Metal) | ~0.5 s for 10 s audio, accurate | MIT (code + weights) |
| TTS | **Kokoro-82M** on CPU | 0.32 s to first sentence, RTF 0.14 | Apache 2.0 |
| Avatar | **MuseTalk 1.5** with Core ML UNet + TAESD decoder | ~21 fps, 0.4 s to first frames | MIT (see risks) |

## Measurements

### LLM (Ollama, num_ctx 4096, persona system prompt)

| Model | Resident memory | Decode speed | Prompt eval (warm) | Cold load |
|---|---|---|---|---|
| qwen3:4b-instruct-2507 Q4_K_M | 3.5 GB | 44–45 tok/s | 0.02 s | 1.1 s |
| gemma4 8B Q4_K_M | 10 GB | 36 tok/s | 0.03 s | 4–6.5 s |

Qualitative: Gemma 4 followed "short, casual, no emojis" exactly. Qwen3 4B added emojis and
markdown emphasis despite instructions → the app must sanitise LLM output before TTS anyway.

### Speech recognition (whisper.cpp, Metal, wall time incl. model load)

| Model | 10 s human clip | 14 s synthetic clip | Accuracy |
|---|---|---|---|
| base.en | 0.26 s | 0.69 s | exact |
| small.en | 0.49 s | 0.73 s | exact |
| large-v3-turbo q5_0 (multilingual) | 1.03 s | 1.41 s | exact |

`large-v3-turbo` is the candidate when Turkish is added. whisper.cpp also ships Silero VAD
(useful for end-of-turn detection) and Parakeet support — not evaluated.

### TTS (3 sentences, synthesised sentence-by-sentence)

| Engine / voice | Device | First sentence | RTF |
|---|---|---|---|
| Kokoro af_heart | CPU | 0.32 s | 0.137 |
| Kokoro am_michael | CPU | 0.34 s | 0.139 |
| Kokoro | MPS | 0.68–0.81 s | 0.17–0.22 (slower than CPU) |
| Piper en_US-lessac-medium | CPU | 0.31 s | 0.045 |
| Piper en_US-ryan-high | CPU | 0.21 s | 0.155 |

Both are fast enough. **Voice quality has not been judged by a human yet** — samples are in
`experiments/tts/out/`. Kokoro on CPU is preferred because it keeps the GPU/ANE free for the avatar.

### Avatar (MuseTalk 1.5, 10 s audio → 250 frames @ 25 fps, sample video 576×768)

| Configuration | Throughput | Real-time factor | Time to first frames |
|---|---|---|---|
| Upstream: PyTorch MPS fp16 UNet + SD-VAE decoder | 5.1 fps | 0.20× | 1.0 s |
| PyTorch UNet + **TAESD** decoder | 14.2 fps | 0.57× | 0.6 s |
| **Core ML UNet (ANE+GPU)** + TAESD | **21.8 fps** | **0.87×** | **0.4 s** |
| Same, with LLM generating concurrently | 19.2 fps | 0.77× | 0.6 s |

Per-component (batch 8): SD-VAE decode 131 ms/frame → TAESD 8 ms/frame; UNet PyTorch MPS
58 ms/frame → Core ML (ALL) 33.5 ms/frame. Core ML fp16 output max-abs-diff vs PyTorch fp32 is
0.06 (output std 0.95) — no visible difference. TAESD vs SD-VAE output is visually
indistinguishable at this face size (`experiments/avatar_musetalk/out/cmp.png`).

The stages currently run sequentially. UNet (ANE), TAESD (GPU) and blending (CPU) use different
units, so a pipelined implementation should reach ~25–30 fps. Rendering at 20 fps is also an
acceptable fallback for a video call.

LLM under concurrent avatar rendering: 19–33 tok/s (vs 45 idle) — still ~10× faster than speech.

Avatar preparation (face detection, landmarks, masks, latents) is an offline step: ~45 s per
100 source frames. Done once per avatar.

### Memory

Observed while LLM + avatar ran together: system memory 62 % free. The benchmark process holds
unused models (PyTorch UNet, full SD-VAE) that a production build would not load, so the
integrated footprint is expected to be lower — to be re-measured in Phase 1.

## Estimated latency budget (end of user speech → character starts speaking)

| Step | Estimate |
|---|---|
| End-of-speech detection (VAD) | ~0.3–0.5 s |
| STT (small.en, short utterance) | ~0.3 s |
| LLM first sentence (~15 tokens) | ~0.4 s |
| TTS first sentence | ~0.3 s |
| Avatar first frames | ~0.4–0.6 s |
| **Total** | **~1.7–2.1 s** |

Reachable improvements: tighter VAD, sentence streaming, starting audio playback as soon as the
first frames exist, and short "acknowledgement" tricks (nod / "hmm") while the reply is generated.

## How the avatar works (and why it is cheap when idle)

MuseTalk regenerates only the lower face of a pre-recorded source video. When the character is
idle or listening we simply play the source loop — zero inference. This fits the multi-character
plan: non-speaking participants cost nothing.

## Avatar source pipeline (offline, once per avatar)

MuseTalk animates a short source *video*, so each avatar needs an idle loop. We produce one
entirely from open models, without any third-party footage:

| Step | Tool | License | Time on M3 Pro |
|---|---|---|---|
| 1. Portrait (1024×576, video-call framing) | FLUX.1-schnell, 4-bit, via mflux | Apache 2.0 | ~50 s/image, 14 GB peak (unload the LLM first) |
| 2. Face points | MediaPipe Face Landmarker | Apache 2.0 | instant |
| 3. Idle loop (head sway, breathing, blinks) | LivePortrait, driven by code (no driving video) | MIT (code + weights) | ~4 min per 10 s loop (1 fps) |
| 4. Lip-sync preparation | MuseTalk preprocessing | MIT | ~2 min per 250 frames |

* The motion is a sum of small sine waves with whole-number cycles over the loop length, so the
  loop is seamless. Blinks are irregular (every 2.5–5 s, ~0.2 s, cosine-shaped) via LivePortrait's
  eye retargeting module.
* InsightFace (non-commercial weights) is **not** used: MediaPipe gives 5 face points and
  LivePortrait's own landmark model refines them.
* Result: `experiments/avatar_source/out/portrait_42_seed_42_idle.mp4` (idle loop) and
  `experiments/avatar_source/out/talk/musetalk_coreml_taesd.mp4` (lip-synced to Kokoro).
  Lip-sync ran at 20.5 fps on this avatar, 0.43 s to first frames.
* Scripts: `experiments/avatar_source/make_loops.py` (renders the `idle` and `speaking` loops).

## Risks and open questions

1. ~~**Avatar source video.**~~ **Resolved** — see "Avatar source pipeline" below.
2. **MuseTalk weights licensing.** Code and weights are MIT, but the NOTICE says the weights were
   trained on HDTF plus private data and to "communicate with the HDTF owner about
   commercialization". Fine for personal use; a product would need legal review or a re-trained
   model.
3. **Upstream MuseTalk is CUDA-oriented.** We bypass its mmpose/DWPose preprocessing with the
   `face-alignment` package and patch device handling in our own code. We should wrap MuseTalk
   behind our `AvatarEngine` interface rather than run its scripts.
4. **Lip-sync quality was only checked by eye on stills.** Needs a human review of the videos.
5. **Piper voice licenses vary by dataset** (lessac in particular). Kokoro is Apache 2.0.
6. **Gemma 4 vs Qwen3** is a persona-quality vs memory trade-off; revisit once the full stack's
   memory is measured.
7. **Turkish**: not tested. Whisper large-v3-turbo and both LLMs are multilingual; Kokoro has no
   Turkish voice → TTS for Turkish is an open question.

## Proposed project structure

```
greyMirror/
├── backend/                 # FastAPI app
│   ├── app/
│   │   ├── api/             # HTTP + WebSocket routes
│   │   ├── meeting/         # Meeting, Participant, transcript events
│   │   ├── personas/        # persona schema + file-based store
│   │   ├── engines/         # interfaces + implementations
│   │   │   ├── llm/         #   ollama.py
│   │   │   ├── stt/         #   whisper_cpp.py
│   │   │   ├── tts/         #   kokoro.py, piper.py
│   │   │   └── avatar/      #   musetalk.py
│   │   └── pipeline.py      # sentence-level streaming: LLM → TTS → avatar
│   └── config/              # models.yaml (model names/paths live here only)
├── frontend/                # React + TypeScript + Vite
│   └── src/{meeting,personas,transcript,audio,avatar}/
├── data/                    # personas/*.json, avatars/<id>/ (gitignored assets)
├── experiments/             # Phase 0 benchmarks (kept for re-measurement)
├── vendor/                  # third-party checkouts (gitignored)
└── docs/
```

## Recommended next steps

1. Human review of `experiments/tts/out/*.wav` and
   `experiments/avatar_musetalk/out/musetalk_coreml_taesd.mp4`.
2. ~~Produce an AI-generated avatar source video~~ — done.
3. Start Phase 1: backend skeleton with the engine interfaces, then the end-to-end
   speak → reply → hear → see loop, then the UI.

## Reproducing

```bash
# Avatar
cd vendor/MuseTalk
.venv/bin/python ../../experiments/avatar_musetalk/microbench.py
.venv/bin/python ../../experiments/avatar_musetalk/coreml_unet.py 4
.venv/bin/python ../../experiments/avatar_musetalk/bench.py --video data/video/sun.mp4 \
    --audio data/audio/eng.wav --seconds 10 --decoder taesd --unet coreml
# TTS
cd experiments/tts && .venv/bin/python bench.py
```
