"""Text-to-speech with Kokoro-82M (Apache 2.0), run in a worker thread."""
from __future__ import annotations

import asyncio
import logging
import time

import numpy as np

from ..config import KokoroConfig
from .base import AudioClip, EngineError, EngineStatus, TTSEngine, Voice

log = logging.getLogger(__name__)

# American / British English voices shipped with Kokoro-82M. Prefix: a/b = US/UK, f/m = female/male.
_VOICES = {
    "af_heart": "Heart (US, female)", "af_bella": "Bella (US, female)", "af_nicole": "Nicole (US, female)",
    "af_sarah": "Sarah (US, female)", "am_michael": "Michael (US, male)", "am_fenrir": "Fenrir (US, male)",
    "am_puck": "Puck (US, male)", "bf_emma": "Emma (UK, female)", "bm_george": "George (UK, male)",
    "bm_fable": "Fable (UK, male)",
}


class KokoroTTS(TTSEngine):
    name = "tts.kokoro"

    def __init__(self, cfg: KokoroConfig):
        self.cfg = cfg
        self._pipe = None
        self._lock = asyncio.Lock()  # one synthesis at a time; Kokoro is not re-entrant

    async def start(self) -> None:
        t = time.perf_counter()
        try:
            self._pipe = await asyncio.to_thread(self._load)
        except ImportError as e:
            raise EngineError("Kokoro is not installed: run `uv sync --extra kokoro`") from e
        except Exception as e:  # model download / load failure
            raise EngineError(f"Kokoro failed to load: {e}") from e
        await self.synthesize("Ready.")  # warm-up
        log.info("kokoro loaded in %.2fs on %s", time.perf_counter() - t, self.cfg.device)

    def _load(self):
        from kokoro import KPipeline
        return KPipeline(lang_code=self.cfg.lang_code, repo_id=self.cfg.repo_id, device=self.cfg.device)

    async def status(self) -> EngineStatus:
        return EngineStatus(self.name, self._pipe is not None,
                            f"Kokoro-82M on {self.cfg.device}" if self._pipe else "not loaded")

    def voices(self) -> list[Voice]:
        # Voices are tied to the pipeline's accent/G2P (first letter of the voice id).
        return [Voice(id=k, label=v, tags=["female" if k[1] == "f" else "male"])
                for k, v in _VOICES.items() if k[0] == self.cfg.lang_code]

    async def synthesize(self, text: str, voice: str | None = None) -> AudioClip:
        if self._pipe is None:
            raise EngineError("Kokoro is not loaded")
        voice = voice or self.cfg.default_voice
        t0 = time.perf_counter()
        async with self._lock:
            samples = await asyncio.to_thread(self._run, text, voice)
        clip = AudioClip(samples, self.cfg.sample_rate)
        log.info("tts chars=%d audio=%.2fs took=%.2fs", len(text), clip.duration_s, time.perf_counter() - t0)
        return clip

    def _run(self, text: str, voice: str) -> np.ndarray:
        chunks = [audio.numpy() for _, _, audio in self._pipe(text, voice=voice) if audio is not None]
        return np.concatenate(chunks).astype(np.float32) if chunks else np.zeros(0, np.float32)
