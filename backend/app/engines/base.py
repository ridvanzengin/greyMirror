"""Engine interfaces. Each AI component sits behind one of these so it can be replaced
without touching the rest of the application.

Cancellation: every long-running call is an `async` function or async generator, so callers
cancel by cancelling the asyncio task (or closing the generator). Implementations must stop
work promptly when that happens.
"""
from __future__ import annotations

import abc
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Literal

import numpy as np


class EngineError(RuntimeError):
    """An engine failed in a way the user should be told about (model missing, out of memory...)."""


@dataclass
class EngineStatus:
    name: str
    ready: bool
    detail: str = ""


@dataclass
class ChatMessage:
    role: Literal["system", "user", "assistant"]
    content: str


@dataclass
class AudioClip:
    samples: np.ndarray  # mono float32 in [-1, 1]
    sample_rate: int

    @property
    def duration_s(self) -> float:
        return len(self.samples) / self.sample_rate


@dataclass
class Voice:
    id: str
    label: str
    language: str = "en"
    tags: list[str] = field(default_factory=list)


class Engine(abc.ABC):
    name: str = "engine"

    async def start(self) -> None:
        """Load models / start helper processes. May raise EngineError."""

    async def stop(self) -> None:
        """Release resources."""

    @abc.abstractmethod
    async def status(self) -> EngineStatus: ...


class LLMEngine(Engine):
    @abc.abstractmethod
    def stream_chat(self, messages: list[ChatMessage]) -> AsyncIterator[str]:
        """Yield response text fragments as they are generated."""


class STTEngine(Engine):
    @abc.abstractmethod
    async def transcribe(self, audio: AudioClip, language: str | None = None) -> str: ...


class TTSEngine(Engine):
    @abc.abstractmethod
    async def synthesize(self, text: str, voice: str | None = None) -> AudioClip: ...

    @abc.abstractmethod
    def voices(self) -> list[Voice]: ...


class AvatarEngine(Engine):
    """Turns speech audio into video frames of a specific avatar.
    Implemented in Phase 1 step 4 (MuseTalk)."""

    @abc.abstractmethod
    def render(self, avatar_id: str, audio: AudioClip) -> AsyncIterator[np.ndarray]:
        """Yield BGR uint8 frames synchronised to `audio`."""
