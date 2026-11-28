"""Meeting WebSocket and transcript routes.

WebSocket /ws/meeting protocol (JSON text frames, plus binary frames for audio and video)

client -> server
  {"type": "start", "persona_id": "maya"}          start a meeting with one character
  {"type": "mic", "on": true}                      start / stop listening to the microphone
  binary frames                                    microphone audio: 16 kHz mono PCM s16le
  {"type": "user_text", "text": "..."}             say something; interrupts the character, so the
                                                   client should stop any audio/video it is playing
  {"type": "interrupt"}                            stop the current reply
  {"type": "end"}                                  end the meeting

server -> client
  {"type": "meeting_started", "meeting_id", "clock": {"epoch_ms"},
   "participants": [{id, name, voice_id, avatar: Avatar | null}]}
      Avatar = {id, ready, frames, fps, talk_fps, width, height, idle_url, portrait_url}
      (fps = idle-loop frame rate, talk_fps = rate of the talking frames)
      While idle, show the idle video at frame floor((now_ms - epoch_ms) / 1000 * fps) % frames,
      where now_ms is wall-clock time (Date.now()).
  {"type": "avatar_ready", "participant_id", "avatar": Avatar}   avatar finished preparing
  {"type": "transcript", "entry": TranscriptEntry}  a finished line of the shared transcript
  {"type": "reply_started", "turn_id", "speaker_id"}
  {"type": "reply_text", "turn_id", "delta"}       streamed LLM text (live captions)
  {"type": "audio", "turn_id", "seq", "text", "start_at", "duration_ms", "sample_rate",
   "format": "pcm_s16le", "bytes"}
      followed immediately by one binary frame of mono PCM. Play it at wall-clock `start_at`
      (ms); if that moment has passed, play it immediately.
  {"type": "video_frame", "turn_id", "seq", "i", "at", "idle_index", "bytes"}
      followed by one binary JPEG frame, to be shown at wall-clock `at` (ms) in place of the
      idle video. Frames that arrive after `at` may be dropped. Each sentence's frames run a
      little past its audio (closing the mouth); where they overlap the next sentence's frames,
      show the newer sentence.
  {"type": "reply_done", "turn_id", "interrupted"}
  {"type": "user_speaking", "speaking": bool, "transcribing"?: bool}   microphone turn detection
  {"type": "barge_in"}                             the user talked over the character: stop playback
  {"type": "error", "message"}
  {"type": "meeting_ended", "meeting_id"}
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import logging

import numpy as np
from fastapi import APIRouter, HTTPException, Request, WebSocket, WebSocketDisconnect

from ..engines.base import AudioClip, AvatarAssets, AvatarFrame, AvatarInfo, ChatMessage, EngineError
from ..meeting.listener import ListenerConfig, VoiceListener, is_meaningful, silero_vad
from ..meeting.meeting import USER_ID, Meeting, Participant, TranscriptEntry
from ..meeting.pipeline import AvatarTrack, Reply, ReplyEvents, Timeline, now_ms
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
        self.avatars = getattr(state, "avatars", None)
        self.transcripts: TranscriptStore = state.transcripts
        self.cfg = getattr(state, "config", None)
        self.max_sentences = self.cfg.conversation.max_reply_sentences if self.cfg else 5
        self.meeting: Meeting | None = None
        self.participant: Participant | None = None
        self.timeline = Timeline()
        self.tracks: dict[str, AvatarTrack] = {}  # participant id -> ready avatar
        self._send_lock = asyncio.Lock()
        self._reply_task: asyncio.Task | None = None
        self._bg: set[asyncio.Task] = set()
        self.listener: VoiceListener | None = None

    # ------------------------------------------------------------------ sending
    async def send(self, msg: dict, binary: bytes | None = None) -> None:
        # The JSON header and its binary payload must stay adjacent, so sends are serialised.
        async with self._send_lock:
            await self.ws.send_json(msg)
            if binary is not None:
                await self.ws.send_bytes(binary)

    async def _send_text_delta(self, turn_id: str, delta: str) -> None:
        await self.send({"type": "reply_text", "turn_id": turn_id, "delta": delta})

    async def _send_sentence(self, turn_id: str, seq: int, text: str, clip: AudioClip, start_at: float) -> None:
        pcm = (np.clip(clip.samples, -1, 1) * 32767).astype("<i2").tobytes()
        await self.send({"type": "audio", "turn_id": turn_id, "seq": seq, "text": text,
                         "start_at": round(start_at), "duration_ms": round(clip.duration_s * 1000),
                         "sample_rate": clip.sample_rate, "format": "pcm_s16le", "bytes": len(pcm)}, pcm)

    async def _send_frame(self, turn_id: str, seq: int, frame: AvatarFrame, at: float) -> None:
        await self.send({"type": "video_frame", "turn_id": turn_id, "seq": seq, "i": frame.index,
                         "at": round(at), "idle_index": frame.idle_index, "bytes": len(frame.jpeg)}, frame.jpeg)

    async def error(self, message: str) -> None:
        await self.send({"type": "error", "message": message})

    # ------------------------------------------------------------------ transcript
    async def add_entry(self, entry: TranscriptEntry) -> None:
        self.meeting.transcript.append(entry)
        if self.participant.persona.history.persist:
            await asyncio.to_thread(self.transcripts.append, self.meeting, entry)
        await self.send({"type": "transcript", "entry": entry.model_dump(mode="json")})

    # ------------------------------------------------------------------ avatars
    def _avatar_json(self, avatar_id: str, info: AvatarInfo | None) -> dict:
        out = {"id": avatar_id, "ready": info is not None,
               "idle_url": f"/api/avatars/{avatar_id}/idle", "portrait_url": f"/api/avatars/{avatar_id}/portrait"}
        if info:
            out.update(frames=info.frames, fps=info.fps, width=info.width, height=info.height,
                       talk_fps=self.cfg.avatar.fps if self.cfg else info.fps)
        return out

    def _avatar_for(self, p: Participant) -> tuple[str, AvatarInfo | None] | None:
        """(avatar id, prepared info or None while preparing) if this participant has a usable avatar."""
        aid = p.persona.avatar_id
        if not aid or self.avatars is None or self.avatars.get(aid) is None:
            return None
        if not self.engines.ready(self.engines.avatar):
            return None
        return aid, self.engines.avatar.prepared(aid)

    def _attach(self, p: Participant, info: AvatarInfo) -> None:
        _, blinks = self.avatars.gestures(info.avatar_id) if self.avatars else ([], set())
        self.tracks[p.id] = AvatarTrack(self.engines.avatar, info, fps=self.cfg.avatar.fps,
                                        lead_ms=self.cfg.avatar.lead_ms, tail_ms=self.cfg.avatar.tail_ms,
                                        base_blinks=blinks)

    async def _prepare_in_background(self, p: Participant, avatar_id: str) -> None:
        try:
            info = await prepare_avatar(self.ws.app, avatar_id)
        except EngineError as e:
            log.error("avatar %s failed to prepare: %s", avatar_id, e)
            return await self.error(f"avatar unavailable, continuing with voice only: {e}")
        if self.meeting and p.id in self.meeting.participants:
            self._attach(p, info)
            await self.send({"type": "avatar_ready", "participant_id": p.id,
                             "avatar": self._avatar_json(avatar_id, info)})

    # ------------------------------------------------------------------ commands
    async def start(self, persona_id: str) -> None:
        if self.meeting:
            return await self.error("meeting already started")
        try:
            persona = self.personas.get(persona_id)
        except PersonaNotFound:
            return await self.error(f"persona '{persona_id}' not found")
        self.meeting = Meeting()
        self.timeline = Timeline()
        self.participant = self.meeting.add_participant(persona)
        participants = []
        for p in self.meeting.participants.values():
            avatar = None
            if found := self._avatar_for(p):
                aid, info = found
                avatar = self._avatar_json(aid, info)
                if info:
                    self._attach(p, info)
                else:
                    task = asyncio.create_task(self._prepare_in_background(p, aid))
                    self._bg.add(task)
                    task.add_done_callback(self._bg.discard)
            participants.append({"id": p.id, "name": p.persona.name, "voice_id": p.persona.voice_id,
                                 "avatar": avatar})
        log.info("meeting %s started with %s", self.meeting.id, persona.id)
        await self.send({"type": "meeting_started", "meeting_id": self.meeting.id,
                         "clock": {"epoch_ms": round(self.timeline.epoch_ms)}, "participants": participants})

    async def user_text(self, text: str) -> None:
        if not self.meeting:
            return await self.error("start a meeting first")
        text = text.strip()[:MAX_USER_TEXT]
        if not text:
            return
        await self.interrupt()
        # Speaking while the character's audio is still playing is a barge-in: the client stops
        # its playback when the user sends, so the new reply must not queue behind the old one.
        self.timeline.reset()
        await self.add_entry(TranscriptEntry(speaker_id=USER_ID, speaker_name="You", text=text))
        self.participant.history.append(ChatMessage("user", text))
        self._reply_task = asyncio.create_task(self._reply(self.participant))

    async def interrupt(self) -> None:
        task, self._reply_task = self._reply_task, None
        if task and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
            # The client stops playback on reply_done(interrupted), so nothing is queued anymore.
            self.timeline.reset()

    async def _reply(self, participant: Participant) -> None:
        reply = Reply(participant, self.engines.llm, self.engines.tts,
                      ReplyEvents(self._send_text_delta, self._send_sentence, self._send_frame),
                      timeline=self.timeline, avatar=self.tracks.get(participant.id),
                      max_sentences=self.max_sentences)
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
        self.listener = None
        self.tracks.clear()

    # ------------------------------------------------------------------ microphone
    def _spawn(self, coro) -> None:
        task = asyncio.create_task(coro)
        self._bg.add(task)
        task.add_done_callback(self._bg.discard)

    async def mic(self, on: bool) -> None:
        if not on:
            self.listener = None
            return
        if not self.engines.ready(self.engines.stt):
            return await self.error("speech recognition is not available (see /api/health)")
        try:
            vad = await asyncio.to_thread(self._vad_factory())
        except ImportError:
            return await self.error("voice detection is not installed: run `uv sync --extra vad`")
        settings = self.cfg.listening.model_dump() if self.cfg else {}
        self.listener = VoiceListener(vad, ListenerConfig(**settings))

    def _vad_factory(self):
        return getattr(self.ws.app.state, "vad_factory", silero_vad)

    def _character_busy(self) -> bool:
        reply_running = self._reply_task is not None and not self._reply_task.done()
        return reply_running or self.timeline.end_ms > now_ms()

    async def audio_in(self, data: bytes) -> None:
        if not self.listener or not self.meeting:
            return
        samples = np.frombuffer(data[: len(data) // 2 * 2], dtype="<i2").astype(np.float32) / 32768
        for ev in self.listener.feed(samples, character_busy=self._character_busy()):
            if ev.kind == "speech_start":
                await self.send({"type": "user_speaking", "speaking": True})
            elif ev.kind == "barge_in":
                await self.interrupt()
                self.timeline.reset()
                await self.send({"type": "barge_in"})
            elif ev.kind == "discarded":
                await self.send({"type": "user_speaking", "speaking": False})
            elif ev.kind == "speech_end":
                await self.send({"type": "user_speaking", "speaking": False, "transcribing": True})
                self._spawn(self._transcribe(ev.audio))

    async def _transcribe(self, audio: np.ndarray) -> None:
        try:
            text = await self.engines.stt.transcribe(AudioClip(audio, 16000))
        except EngineError as e:
            return await self.error(f"speech recognition failed: {e}")
        if is_meaningful(text) and self.meeting:
            await self.user_text(text)
        else:
            await self.send({"type": "user_speaking", "speaking": False, "transcribing": False})

    async def handle(self, msg: dict) -> None:
        match msg.get("type"):
            case "start":
                await self.start(str(msg.get("persona_id", "")))
            case "mic":
                await self.mic(bool(msg.get("on")))
            case "user_text":
                await self.user_text(str(msg.get("text", "")))
            case "interrupt":
                await self.interrupt()
            case "end":
                await self.end()
            case other:
                await self.error(f"unknown message type {other!r}")

    async def close(self) -> None:
        """Stop generation and background work even if the browser tab closed mid-reply."""
        tasks = [t for t in (self._reply_task, *self._bg) if t and not t.done()]
        for t in tasks:
            t.cancel()
        for t in tasks:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await t


async def prepare_avatar(app, avatar_id: str) -> AvatarInfo:
    """Prepare (or load from cache) an avatar from the library on the avatar engine."""
    lib = app.state.avatars
    idle = lib.file(avatar_id, "idle")
    if idle is None:
        raise EngineError(f"avatar '{avatar_id}' has no idle video")
    clips, _ = lib.gestures(avatar_id)
    assets = AvatarAssets(idle_video=idle, talk_video=lib.file(avatar_id, "talk"),
                          portrait=lib.file(avatar_id, "portrait"), gesture_clips=clips)
    engine = app.state.engines.avatar
    try:
        return await engine.prepare(avatar_id, assets, lib.root / avatar_id / f".{engine.name.split('.')[-1]}")
    except ValueError as e:
        raise EngineError(str(e)) from e


@router.websocket("/ws/meeting")
async def meeting_ws(ws: WebSocket):
    await ws.accept()
    session = MeetingSession(ws)
    try:
        while True:
            raw = await ws.receive()
            if raw["type"] == "websocket.disconnect":
                break
            if raw.get("bytes") is not None:
                await session.audio_in(raw["bytes"])
                continue
            try:
                msg = json.loads(raw.get("text") or "")
            except ValueError:
                await session.error("messages must be JSON")
                continue
            await session.handle(msg if isinstance(msg, dict) else {})
    except WebSocketDisconnect:
        pass
    finally:
        await session.close()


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
