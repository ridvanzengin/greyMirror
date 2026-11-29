# greyMirror — status

Last updated: 2026-11-29. Roadmap as in `CLAUDE.md` (Phase 3 and 4 were swapped: advanced personas now come
before multi-character meetings).

## Roadmap

| Phase | Status |
|---|---|
| 0 – Repository and feasibility | ✅ Done (`docs/feasibility-report.md`, partly superseded by this file) |
| 1 – Single character | ✅ Done: persona library/editor, Teams-style UI, local LLM, STT, TTS, talking avatar, transcripts |
| 2 – Natural interaction | 🟡 In progress (below) |
| 3 – Advanced personas | ⬜ Not started |
| 4 – Multi-character meetings | ⬜ Not started; the architecture is ready (per-participant context, shared transcript, shared timeline, meeting object) |

### Phase 2 detail

| Item | Status |
|---|---|
| Interruption / barge-in (typed and spoken) | ✅ |
| Blinking, subtle movement, listening loop | ✅ |
| Speech-timed gestures (nods/brows/tilts on stressed words) | ✅ |
| Seamless idle ↔ talking transition | ✅ (listen loop shares the talking pose and blinks) |
| Lip sync | 🟡 timing good, **image quality limited by MuseTalk** (see below) |
| Audio streaming | 🟡 sentence by sentence; TTS itself not streamed |
| Response latency | ❌ ~2–2.8 s from end of user speech to first word (next big item) |
| Emotional expression | ❌ |

## Current stack (M3 Pro, 18 GB)

| Role | Choice | Notes |
|---|---|---|
| LLM | Qwen3 4B Instruct (Ollama) | 3.5 GB; verbose → reply capped at 5 sentences. Gemma 4 follows personas better but uses 10 GB |
| STT | whisper.cpp `small.en` + Silero VAD | 600 ms end-of-turn pause |
| TTS | Kokoro-82M on CPU | first sentence ~0.3–1 s |
| Avatar (default) | MuseTalk 1.5, Core ML UNet on the Neural Engine, TAESD decoder, 20 fps | lips over a LivePortrait still base + speech-timed gesture clips |
| Avatar (experimental) | Ampixa/talkinghead (`make dev AVATAR=ampixa`) | whole face, but soft, cannot blink cleanly, pose/colour mismatch with idle |

## Lip sync: observations and criteria for the next model search

What the user sees with MuseTalk (2026-11-29), after the render-quality fixes in PR #6:

- **Lip shape changes:** in idle the avatar has **full lips**, while speaking the **lips look thin**.
- **Lip colour changes:** the lips have a **different colour** in idle and while speaking.
- Teeth and inner mouth are soft / slightly wrong; overall the mouth does not look natural.
- Timing (sync) is good; the shake/flicker fixes in PR #6 did not make a visible difference.

Why: MuseTalk regenerates the lower face at 256 px from its training distribution (HDTF), so lip
thickness and colour drift away from the identity in the base video; a better decoder does not
help (measured identical sharpness with the full SD-VAE).

**Criteria for candidate models** (all measured on this machine, like the Ampixa spike):

1. Lips keep the identity's **shape (thickness) and colour** — idle and speaking must look like the same mouth.
2. Natural teeth / inner mouth; no smearing.
3. Real time on M3 Pro under load (≥ 20 fps with LLM + TTS running) or a credible path to it.
4. Fits the current pipeline (sentence-level rendering over our base frames, or a full-face model we can blend with idle).
5. License usable for a possible product (code **and** weights).

Tools for the comparison: `experiments/realtime_face/` (`skin_color.py`, `motion_stats.py`,
`gesture_alignment.py`, `bench_ampixa.py`) and the engine switch in `backend/config/models.yaml`.

## Open decisions / risks

- MuseTalk weights were trained on HDTF (+ private data): fine for personal use, needs legal review for a product.
- Qwen3 4B vs Gemma 4 (persona quality vs 6.5 GB more memory).
- Echo: barge-in relies on browser echo cancellation; headphones recommended.

## Next steps (agreed order)

1. Lip-sync model search (fresh session), against the criteria above.
2. Response latency: shorter end-of-turn detection, earlier LLM start, streaming TTS, voice before video.
3. Emotional expression (mood-tagged sentences → expression variants).
