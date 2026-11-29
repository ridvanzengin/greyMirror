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
from pathlib import Path
from typing import Literal

import numpy as np


class EngineError(RuntimeError):
    """An engine failed in a way the user should be told about (model missing, out of memory...)."""


@dataclass
class EngineStatus:
    name: str
    ready: bool
    detail: str = ""
    memory_gb: float | None = None  # resident memory of the engine's own process(es), if separate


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


@dataclass
class AvatarInfo:
    """A prepared avatar: its idle loop has `frames` frames played at `fps`."""
    avatar_id: str
    frames: int
    fps: float
    width: int
    height: int
    gestures: dict[str, dict] = field(default_factory=dict)  # clip name -> {"frames", "peak"}


@dataclass
class AvatarAssets:
    """Files of one avatar (see app/avatars.py)."""
    idle_video: Path
    talk_video: Path | None = None
    portrait: Path | None = None
    gesture_clips: list[dict] = field(default_factory=list)  # [{"name", "path", "peak"}]


@dataclass
class AvatarFrame:
    index: int        # frame number within the rendered clip (0 = first frame of the audio)
    idle_index: int   # idle-loop frame this one was rendered over (head pose / background)
    jpeg: bytes


class AvatarEngine(Engine):
    """Turns speech audio into talking video of a prepared avatar.

    Talking frames are rendered over the avatar's idle loop starting at `start_index`, so the
    caller can switch between idle video and talking frames without a visible jump.
    """

    @abc.abstractmethod
    async def prepare(self, avatar_id: str, assets: AvatarAssets, cache_dir: Path) -> AvatarInfo:
        """Get the avatar ready to render (may be slow the first time; cached on disk).
        Must be called before render(). The returned info describes the idle loop the client plays."""

    @abc.abstractmethod
    def render(self, avatar_id: str, audio: AudioClip, start_index: int, fps: float,
               gestures: list[tuple[int, str]] | None = None) -> AsyncIterator[AvatarFrame]:
        """Yield frames in order. Closing the iterator early cancels the rendering.
        `gestures`: optional [(start frame at the loop's fps, clip name)] to splice into the base."""
