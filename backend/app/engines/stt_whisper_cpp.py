"""Speech-to-text via whisper.cpp's whisper-server, run as a managed child process.

The model stays loaded in the server between requests, so each transcription only pays
inference time.
"""
from __future__ import annotations

import asyncio
import io
import logging
import time

import httpx
import numpy as np
import soundfile as sf

from ..config import WhisperCppConfig, resolve_path
from .base import AudioClip, EngineError, EngineStatus, STTEngine
from .memory import process_tree_gb

log = logging.getLogger(__name__)
WHISPER_SR = 16000


class WhisperCppSTT(STTEngine):
    name = "stt.whisper_cpp"

    def __init__(self, cfg: WhisperCppConfig, transport: httpx.AsyncBaseTransport | None = None):
        self.cfg = cfg
        self._proc: asyncio.subprocess.Process | None = None
        self._client = httpx.AsyncClient(base_url=f"http://{cfg.host}:{cfg.port}", timeout=60,
                                         transport=transport)

    async def start(self) -> None:
        binary, model = resolve_path(self.cfg.server_binary), resolve_path(self.cfg.model_path)
        for p, what in ((binary, "whisper-server binary"), (model, "whisper model")):
            if not p.exists():
                raise EngineError(f"{what} not found at {p}")
        self._proc = await asyncio.create_subprocess_exec(
            str(binary), "-m", str(model), "--host", self.cfg.host, "--port", str(self.cfg.port),
            "-l", self.cfg.language, "-t", str(self.cfg.threads), "-nt",
            stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL,
        )
        deadline = time.monotonic() + self.cfg.startup_timeout_s
        while time.monotonic() < deadline:
            if self._proc.returncode is not None:
                raise EngineError(f"whisper-server exited with code {self._proc.returncode} "
                                  f"(port {self.cfg.port} in use?)")
            try:
                await self._client.get("/")
                log.info("whisper-server ready on port %d", self.cfg.port)
                return
            except httpx.HTTPError:
                await asyncio.sleep(0.2)
        await self.stop()
        raise EngineError("whisper-server did not start in time")

    async def stop(self) -> None:
        if self._proc and self._proc.returncode is None:
            self._proc.terminate()
            try:
                await asyncio.wait_for(self._proc.wait(), 5)
            except asyncio.TimeoutError:
                self._proc.kill()
        self._proc = None
        await self._client.aclose()

    async def status(self) -> EngineStatus:
        if not self._proc or self._proc.returncode is not None:
            return EngineStatus(self.name, False, "whisper-server not running")
        return EngineStatus(self.name, True, resolve_path(self.cfg.model_path).name,
                            memory_gb=process_tree_gb(self._proc.pid))

    async def transcribe(self, audio: AudioClip, language: str | None = None) -> str:
        t0 = time.perf_counter()
        wav = io.BytesIO()
        sf.write(wav, _to_16k(audio), WHISPER_SR, format="WAV", subtype="PCM_16")
        try:
            r = await self._client.post("/inference", files={"file": ("audio.wav", wav.getvalue())},
                                        data={"response_format": "json", "temperature": "0",
                                              "language": language or self.cfg.language})
            r.raise_for_status()
        except httpx.HTTPError as e:
            raise EngineError(f"whisper-server request failed: {e}") from e
        text = r.json().get("text", "").strip()
        log.info("stt audio=%.2fs took=%.2fs", audio.duration_s, time.perf_counter() - t0)
        return text


def _to_16k(audio: AudioClip) -> np.ndarray:
    x = np.asarray(audio.samples, dtype=np.float32)
    if audio.sample_rate == WHISPER_SR:
        return x
    # Linear resampling is adequate for speech recognition input.
    n = int(round(len(x) * WHISPER_SR / audio.sample_rate))
    return np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)
