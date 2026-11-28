"""One spoken reply: LLM stream -> sentences -> TTS, pipelined.

The LLM keeps generating while earlier sentences are being synthesised, so the first audio is
ready after one sentence instead of after the whole reply. Cancelling the task running
`Reply.run()` stops both the LLM stream and TTS (barge-in); the Reply object still tells the
caller what was said up to that point.
"""
from __future__ import annotations

import asyncio
import logging
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from ..engines.base import AudioClip, ChatMessage, LLMEngine, TTSEngine
from ..text import SentenceSplitter, clean_for_speech
from .meeting import Participant

log = logging.getLogger(__name__)


@dataclass
class ReplyEvents:
    """Callbacks implemented by the transport (WebSocket)."""
    text_delta: Callable[[str, str], Awaitable[None]]                 # turn_id, delta
    sentence: Callable[[str, int, str, AudioClip], Awaitable[None]]  # turn_id, seq, text, audio


class Reply:
    def __init__(self, participant: Participant, llm: LLMEngine, tts: TTSEngine, events: ReplyEvents):
        self.participant, self.llm, self.tts, self.events = participant, llm, tts, events
        self.turn_id = uuid.uuid4().hex[:12]
        self.spoken: list[str] = []
        self.interrupted = False
        self.timings: dict[str, float] = {}

    @property
    def text(self) -> str:
        """What the character actually said out loud (sentences sent as audio)."""
        return " ".join(self.spoken)

    async def run(self) -> None:
        messages = self.participant.llm_messages()
        queue: asyncio.Queue[str | None] = asyncio.Queue()
        t0 = time.perf_counter()

        async def produce():
            splitter = SentenceSplitter()
            try:
                async for frag in self.llm.stream_chat(messages):
                    self.timings.setdefault("first_token", time.perf_counter() - t0)
                    await self.events.text_delta(self.turn_id, frag)
                    for s in splitter.feed(frag):
                        await queue.put(s)
                if rest := splitter.flush():
                    await queue.put(rest)
            finally:
                await queue.put(None)

        async def consume():
            while (sentence := await queue.get()) is not None:
                speech = clean_for_speech(sentence)
                if not speech:
                    continue
                clip = await self.tts.synthesize(speech, self.participant.persona.voice_id)
                self.timings.setdefault("first_audio", time.perf_counter() - t0)
                await self.events.sentence(self.turn_id, len(self.spoken), speech, clip)
                self.spoken.append(speech)

        try:
            async with asyncio.TaskGroup() as tg:
                tg.create_task(produce())
                tg.create_task(consume())
        except asyncio.CancelledError:
            self.interrupted = True
            raise
        finally:
            self.timings["total"] = time.perf_counter() - t0
            # The character remembers only what it actually said.
            if self.spoken:
                self.participant.history.append(
                    ChatMessage("assistant", self.text + (" —" if self.interrupted else "")))
            log.info("reply %s persona=%s first_token=%.2fs first_audio=%.2fs total=%.2fs sentences=%d%s",
                     self.turn_id, self.participant.id, self.timings.get("first_token", -1),
                     self.timings.get("first_audio", -1), self.timings["total"], len(self.spoken),
                     " INTERRUPTED" if self.interrupted else "")
