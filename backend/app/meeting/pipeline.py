"""One spoken reply: LLM stream -> sentences -> TTS -> scheduled audio (+ avatar video).

Three stages run concurrently: the LLM keeps generating while earlier sentences are being
synthesised, and synthesised sentences are scheduled back to back on the meeting timeline while
their talking-head frames are rendered. Cancelling the task running `Reply.run()` stops every
stage (barge-in); the Reply object still tells the caller what was said up to that point.

Timing model: every sentence gets a wall-clock `start_at` (ms). The avatar is rendered over the
idle-loop frame the client will be showing at that moment, so idle video and talking frames line
up without a visible jump.
"""
from __future__ import annotations

import asyncio
import contextlib
import logging
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

import numpy as np

from ..engines.base import (AudioClip, AvatarEngine, AvatarFrame, AvatarInfo, ChatMessage, EngineError,
                            LLMEngine, TTSEngine)
from ..text import SentenceSplitter, clean_for_speech
from .gestures import Clip, plan_gestures
from .meeting import Participant

log = logging.getLogger(__name__)


def now_ms() -> float:
    return time.time() * 1000


@dataclass
class Timeline:
    """The meeting clock shared with the client: idle loops are played relative to `epoch_ms`."""
    epoch_ms: float = field(default_factory=now_ms)
    end_ms: float = 0.0  # when the last scheduled speech ends

    def reset(self) -> None:
        self.end_ms = 0.0


@dataclass
class AvatarTrack:
    engine: AvatarEngine
    info: AvatarInfo
    fps: float
    lead_ms: int
    tail_ms: int = 0
    base_blinks: set[int] = field(default_factory=set)  # talking-loop frames with a blink in progress

    def idle_index(self, at_ms: float, epoch_ms: float) -> int:
        return int((at_ms - epoch_ms) / 1000 * self.info.fps) % self.info.frames


@dataclass
class ReplyEvents:
    """Callbacks implemented by the transport (WebSocket)."""
    text_delta: Callable[[str, str], Awaitable[None]]                          # turn_id, delta
    sentence: Callable[[str, int, str, AudioClip, float], Awaitable[None]]    # turn_id, seq, text, audio, start_at
    frame: Callable[[str, int, AvatarFrame, float], Awaitable[None]] | None = None  # turn_id, seq, frame, at


class Reply:
    def __init__(self, participant: Participant, llm: LLMEngine, tts: TTSEngine, events: ReplyEvents,
                 timeline: Timeline | None = None, avatar: AvatarTrack | None = None,
                 max_sentences: int = 5):
        self.participant, self.llm, self.tts, self.events = participant, llm, tts, events
        self.timeline = timeline or Timeline()
        self.avatar = avatar
        self.max_sentences = max_sentences
        self.turn_id = uuid.uuid4().hex[:12]
        self.spoken: list[str] = []
        self.interrupted = False
        self.truncated = False
        self.timings: dict[str, float] = {}

    @property
    def text(self) -> str:
        """What the character said (sentences that were sent to the client as audio)."""
        return " ".join(self.spoken)

    async def run(self) -> None:
        messages = self.participant.llm_messages()
        sentences: asyncio.Queue[str | None] = asyncio.Queue()
        speech: asyncio.Queue[tuple[str, AudioClip] | None] = asyncio.Queue(maxsize=2)
        t0 = time.perf_counter()

        def mark(name: str) -> None:
            self.timings.setdefault(name, time.perf_counter() - t0)

        async def produce():
            splitter, queued = SentenceSplitter(), 0
            try:
                # aclosing: leaving early must close the stream now (stops Ollama generating),
                # not whenever the generator happens to be garbage-collected.
                async with contextlib.aclosing(self.llm.stream_chat(messages)) as stream:
                    async for frag in stream:
                        mark("first_token")
                        await self.events.text_delta(self.turn_id, frag)
                        for s in splitter.feed(frag):
                            await sentences.put(s)
                            queued += 1
                            if queued >= self.max_sentences:
                                self.truncated = True
                                return
                if rest := splitter.flush():
                    await sentences.put(rest)
            finally:
                await sentences.put(None)

        async def synthesize():
            try:
                while (sentence := await sentences.get()) is not None:
                    text = clean_for_speech(sentence)
                    if text:
                        clip = await self.tts.synthesize(text, self.participant.persona.voice_id)
                        mark("first_tts")
                        await speech.put((text, clip))
            finally:
                await speech.put(None)

        async def present(tg: asyncio.TaskGroup):
            while (item := await speech.get()) is not None:
                text, clip = item
                seq = len(self.spoken)
                lead = self.avatar.lead_ms if self.avatar else 0
                start_at = max(self.timeline.end_ms, now_ms() + lead)
                self.timeline.end_ms = start_at + clip.duration_s * 1000
                await self.events.sentence(self.turn_id, seq, text, clip, start_at)
                mark("first_audio")
                self.spoken.append(text)
                if self.avatar and self.events.frame:
                    # Rendering runs as its own task so the next sentence can be scheduled
                    # (and queued at the renderer) while this one is still streaming frames.
                    tg.create_task(self._stream_frames(seq, clip, start_at, mark))

        try:
            async with asyncio.TaskGroup() as tg:
                tg.create_task(produce())
                tg.create_task(synthesize())
                tg.create_task(present(tg))
        except asyncio.CancelledError:
            self.interrupted = True
            raise
        finally:
            self.timings["total"] = time.perf_counter() - t0
            # The character remembers only what it actually said.
            if self.spoken:
                self.participant.history.append(
                    ChatMessage("assistant", self.text + (" —" if self.interrupted else "")))
            log.info("reply %s persona=%s first_token=%.2fs first_tts=%.2fs first_audio=%.2fs "
                     "first_frame=%.2fs total=%.2fs sentences=%d%s",
                     self.turn_id, self.participant.id, *(self.timings.get(k, -1) for k in
                     ("first_token", "first_tts", "first_audio", "first_frame", "total")),
                     len(self.spoken),
                     " INTERRUPTED" if self.interrupted else " TRUNCATED" if self.truncated else "")

    async def _stream_frames(self, seq: int, clip: AudioClip, start_at: float, mark) -> None:
        av = self.avatar
        start_index = av.idle_index(start_at, self.timeline.epoch_ms)
        # Render a little silence after the sentence: MuseTalk then closes the mouth itself. If the
        # next sentence follows immediately, the client prefers its frames over this tail.
        tail = np.zeros(int(clip.sample_rate * av.tail_ms / 1000), np.float32)
        render_clip = AudioClip(np.concatenate([clip.samples, tail]), clip.sample_rate)
        gestures = self._plan_gestures(render_clip, start_index, seq)
        late = 0
        try:
            async with contextlib.aclosing(
                    av.engine.render(av.info.avatar_id, render_clip, start_index, av.fps, gestures)) as frames:
                async for f in frames:
                    at = start_at + f.index * 1000 / av.fps
                    if f.index == 0:
                        mark("first_frame")
                    late += at < now_ms()
                    await self.events.frame(self.turn_id, seq, f, at)
        except EngineError as e:
            # A broken avatar must not silence the character: the audio carries on without video.
            log.warning("avatar rendering failed for turn %s sentence %d: %s", self.turn_id, seq, e)
        if late:
            log.info("turn %s sentence %d: %d frames arrived after their play time", self.turn_id, seq, late)

    def _plan_gestures(self, clip: AudioClip, start_index: int, seq: int) -> list[tuple[int, str]] | None:
        """Gesture clips timed to this sentence's stressed syllables (None if the avatar has none)."""
        av = self.avatar
        if not av.info.gestures:
            return None
        fps = av.info.fps
        total = int(clip.duration_s * fps)
        blocked = {f for f in range(total) if (start_index + f) % av.info.frames in av.base_blinks}
        clips = {k: Clip(k, int(v["frames"]), int(v["peak"])) for k, v in av.info.gestures.items()}
        plan = plan_gestures(clip.samples, clip.sample_rate, clips, total, fps=fps,
                             seed=hash((self.turn_id, seq)) & 0xFFFF, blocked=blocked)
        if plan:
            log.info("turn %s sentence %d gestures: %s", self.turn_id, seq,
                     ", ".join(f"{g.name}@{(g.start + clips[g.name].peak) / fps:.2f}s" for g in plan))
        return [(g.start, g.name) for g in plan]
