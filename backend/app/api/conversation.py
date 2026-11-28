"""Meeting WebSocket and transcript routes.

WebSocket /ws/meeting protocol (JSON text frames, plus binary frames for audio)

client -> server
  {"type": "start", "persona_id": "maya"}          start a meeting with one character
  {"type": "user_text", "text": "..."}             say something (interrupts a reply in progress)
  {"type": "interrupt"}                            stop the current reply
  {"type": "end"}                                  end the meeting

server -> client
  {"type": "meeting_started", "meeting_id", "participants": [{id, name, voice_id, avatar_id}]}
  {"type": "transcript", "entry": TranscriptEntry}  a finished line of the shared transcript
  {"type": "reply_started", "turn_id", "speaker_id"}
  {"type": "reply_text", "turn_id", "delta"}       streamed LLM text (live captions)
  {"type": "audio", "turn_id", "seq", "text", "sample_rate", "format": "pcm_s16le", "bytes"}
      followed immediately by one binary frame with that many bytes of mono PCM
  {"type": "reply_done", "turn_id", "interrupted"}
  {"type": "error", "message"}
  {"type": "meeting_ended", "meeting_id"}
"""
from __future__ import annotations

import asyncio
import contextlib
import logging

import numpy as np
from fastapi import APIRouter, HTTPException, Request, WebSocket, WebSocketDisconnect

from ..engines.base import AudioClip, ChatMessage, EngineError
from ..meeting.meeting import USER_ID, Meeting, Participant, TranscriptEntry
from ..meeting.pipeline import Reply, ReplyEvents
from ..meeting.transcripts import TranscriptStore, TranscriptSummary
from ..personas.store import PersonaNotFound

log = logging.getLogger(__name__)
router = APIRouter()
MAX_USER_TEXT = 4000


class MeetingSession:
    def __init__(self, ws: WebSocket):
        self.ws = ws
        state = ws.app.state
        self.engines, self.personas = state.engines, state.personas
        self.transcripts: TranscriptStore = state.transcripts
        self.meeting: Meeting | None = None
        self.participant: Participant | None = None
        self._send_lock = asyncio.Lock()
        self._reply_task: asyncio.Task | None = None

    # ------------------------------------------------------------------ sending
    async def send(self, msg: dict, binary: bytes | None = None) -> None:
        # The JSON header and its binary payload must stay adjacent, so sends are serialised.
        async with self._send_lock:
            await self.ws.send_json(msg)
            if binary is not None:
                await self.ws.send_bytes(binary)

    async def _send_text_delta(self, turn_id: str, delta: str) -> None:
        await self.send({"type": "reply_text", "turn_id": turn_id, "delta": delta})

    async def _send_sentence(self, turn_id: str, seq: int, text: str, clip: AudioClip) -> None:
        pcm = (np.clip(clip.samples, -1, 1) * 32767).astype("<i2").tobytes()
        await self.send({"type": "audio", "turn_id": turn_id, "seq": seq, "text": text,
                         "sample_rate": clip.sample_rate, "format": "pcm_s16le", "bytes": len(pcm)}, pcm)

    async def error(self, message: str) -> None:
        await self.send({"type": "error", "message": message})

    # ------------------------------------------------------------------ transcript
    async def add_entry(self, entry: TranscriptEntry) -> None:
        self.meeting.transcript.append(entry)
        if self.participant.persona.history.persist:
            await asyncio.to_thread(self.transcripts.append, self.meeting, entry)
        await self.send({"type": "transcript", "entry": entry.model_dump(mode="json")})

    # ------------------------------------------------------------------ commands
    async def start(self, persona_id: str) -> None:
        if self.meeting:
            return await self.error("meeting already started")
        try:
            persona = self.personas.get(persona_id)
        except PersonaNotFound:
            return await self.error(f"persona '{persona_id}' not found")
        self.meeting = Meeting()
        self.participant = self.meeting.add_participant(persona)
        log.info("meeting %s started with %s", self.meeting.id, persona.id)
        await self.send({"type": "meeting_started", "meeting_id": self.meeting.id, "participants": [
            {"id": p.id, "name": p.persona.name, "voice_id": p.persona.voice_id,
             "avatar_id": p.persona.avatar_id} for p in self.meeting.participants.values()]})

    async def user_text(self, text: str) -> None:
        if not self.meeting:
            return await self.error("start a meeting first")
        text = text.strip()[:MAX_USER_TEXT]
        if not text:
            return
        await self.interrupt()
        await self.add_entry(TranscriptEntry(speaker_id=USER_ID, speaker_name="You", text=text))
        self.participant.history.append(ChatMessage("user", text))
        self._reply_task = asyncio.create_task(self._reply(self.participant))

    async def interrupt(self) -> None:
        task, self._reply_task = self._reply_task, None
        if task and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

    async def _reply(self, participant: Participant) -> None:
        reply = Reply(participant, self.engines.llm, self.engines.tts,
                      ReplyEvents(self._send_text_delta, self._send_sentence))
        await self.send({"type": "reply_started", "turn_id": reply.turn_id, "speaker_id": participant.id})
        try:
            await reply.run()
        except EngineError as e:
            log.error("reply failed: %s", e)
            await self.error(str(e))
        finally:
            if reply.text:
                await self.add_entry(TranscriptEntry(
                    speaker_id=participant.id, speaker_name=participant.persona.name,
                    text=reply.text, interrupted=reply.interrupted))
            await self.send({"type": "reply_done", "turn_id": reply.turn_id, "interrupted": reply.interrupted})

    async def end(self) -> None:
        await self.interrupt()
        if self.meeting:
            log.info("meeting %s ended (%d transcript entries)", self.meeting.id, len(self.meeting.transcript))
            await self.send({"type": "meeting_ended", "meeting_id": self.meeting.id})
        self.meeting = self.participant = None

    async def handle(self, msg: dict) -> None:
        match msg.get("type"):
            case "start":
                await self.start(str(msg.get("persona_id", "")))
            case "user_text":
                await self.user_text(str(msg.get("text", "")))
            case "interrupt":
                await self.interrupt()
            case "end":
                await self.end()
            case other:
                await self.error(f"unknown message type {other!r}")


@router.websocket("/ws/meeting")
async def meeting_ws(ws: WebSocket):
    await ws.accept()
    session = MeetingSession(ws)
    try:
        while True:
            try:
                msg = await ws.receive_json()
            except ValueError:
                await session.error("messages must be JSON")
                continue
            await session.handle(msg if isinstance(msg, dict) else {})
    except WebSocketDisconnect:
        pass
    finally:
        # Stop generation even if the browser tab closed mid-reply.
        task = session._reply_task
        if task and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task


# ---------------------------------------------------------------- transcripts
@router.get("/api/transcripts")
def list_transcripts(request: Request) -> list[TranscriptSummary]:
    return request.app.state.transcripts.list()


@router.get("/api/transcripts/{meeting_id}")
def get_transcript(meeting_id: str, request: Request) -> list[TranscriptEntry]:
    entries = request.app.state.transcripts.get(meeting_id)
    if entries is None:
        raise HTTPException(404, f"transcript '{meeting_id}' not found")
    return entries
