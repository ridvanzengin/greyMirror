"""Build and manage engine instances from configuration."""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field

from ..config import AppConfig
from .base import AvatarEngine, Engine, EngineError, EngineStatus, LLMEngine, STTEngine, TTSEngine

log = logging.getLogger(__name__)


@dataclass
class Engines:
    llm: LLMEngine
    stt: STTEngine
    tts: TTSEngine
    avatar: AvatarEngine | None = None  # None = voice-only
    errors: dict[str, str] = field(default_factory=dict)

    def all(self) -> list[Engine]:
        return [e for e in (self.llm, self.stt, self.tts, self.avatar) if e is not None]

    def ready(self, engine: Engine | None) -> bool:
        return engine is not None and engine.name not in self.errors

    async def start(self) -> None:
        """Start every engine. A failing engine is recorded, not fatal, so the app can still
        start and report what is wrong."""
        async def _start(e: Engine):
            try:
                await e.start()
                self.errors.pop(e.name, None)
            except EngineError as err:
                log.error("%s failed to start: %s", e.name, err)
                self.errors[e.name] = str(err)
        await asyncio.gather(*(_start(e) for e in self.all()))

    async def stop(self) -> None:
        await asyncio.gather(*(e.stop() for e in self.all()), return_exceptions=True)

    async def statuses(self) -> list[EngineStatus]:
        out = []
        for e in self.all():
            s = await e.status()
            if e.name in self.errors:
                s = EngineStatus(e.name, False, self.errors[e.name])
            out.append(s)
        return out


def build_engines(cfg: AppConfig) -> Engines:
    # Imports are local so a missing optional dependency only affects the engine that needs it.
    if cfg.llm.provider == "ollama":
        from .llm_ollama import OllamaLLM
        llm = OllamaLLM(cfg.llm)
    if cfg.stt.provider == "whisper_cpp":
        from .stt_whisper_cpp import WhisperCppSTT
        stt = WhisperCppSTT(cfg.stt)
    if cfg.tts.provider == "kokoro":
        from .tts_kokoro import KokoroTTS
        tts = KokoroTTS(cfg.tts)
    avatar = None
    if cfg.avatar.provider == "musetalk":
        from .avatar_musetalk import MuseTalkAvatar
        avatar = MuseTalkAvatar(cfg.avatar)
    elif cfg.avatar.provider == "ampixa":
        from .avatar_ampixa import AmpixaAvatar
        avatar = AmpixaAvatar(cfg.avatar)
    return Engines(llm=llm, stt=stt, tts=tts, avatar=avatar)
