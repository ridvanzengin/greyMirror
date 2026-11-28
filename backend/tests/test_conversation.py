import asyncio
import json
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.conversation import router
from app.avatars import AvatarLibrary
from app.config import load_config
from app.engines.base import (AudioClip, AvatarEngine, AvatarFrame, AvatarInfo, ChatMessage, EngineError,
                              LLMEngine, TTSEngine, Voice)
from app.meeting.meeting import Participant
from app.meeting.pipeline import AvatarTrack, Reply, ReplyEvents, Timeline, now_ms
from app.meeting.transcripts import TranscriptStore
from app.personas.models import HistorySettings, Persona, PersonaFields
from app.personas.store import PersonaStore


class FakeLLM(LLMEngine):
    def __init__(self, fragments, delay=0.0):
        self.fragments, self.delay, self.calls = fragments, delay, []
        self.closed = False

    async def status(self): ...

    async def stream_chat(self, messages):
        self.calls.append(messages)
        try:
            for f in self.fragments:
                await asyncio.sleep(self.delay)
                yield f
        finally:
            self.closed = True


class FakeTTS(TTSEngine):
    def __init__(self):
        self.said = []

    async def status(self): ...

    def voices(self):
        return [Voice("af_heart", "Heart")]

    async def synthesize(self, text, voice=None):
        self.said.append((text, voice))
        await asyncio.sleep(0)
        return AudioClip(np.full(2400, 0.5, np.float32), 24000)  # 100 ms


class FakeSTT:
    def __init__(self, text="What do you design?"):
        self.text, self.heard = text, []

    async def transcribe(self, audio, language=None):
        self.heard.append(audio.duration_s)
        return self.text


def mic_audio(pattern: str) -> bytes:
    """'s' = 100 ms of loud audio, '.' = 100 ms of silence, as 16 kHz PCM s16le."""
    chunks = [np.full(1600, 8000 if c == "s" else 0, "<i2") for c in pattern]
    return np.concatenate(chunks).tobytes()


class FakeAvatar(AvatarEngine):
    name = "avatar.fake"

    def __init__(self, fail=False):
        self.fail, self.renders, self.gestures = fail, [], []
        self.info = AvatarInfo("maya", frames=250, fps=25, width=64, height=36)

    async def status(self): ...

    async def prepare(self, avatar_id, assets, cache_dir):
        return self.info

    def prepared(self, avatar_id):
        return self.info

    async def render(self, avatar_id, audio, start_index, fps, gestures=None):
        self.renders.append(start_index)
        self.gestures.append(gestures)
        if self.fail:
            raise EngineError("renderer crashed")
        for i in range(int(audio.duration_s * fps)):
            await asyncio.sleep(0)
            yield AvatarFrame(i, (start_index + i) % 250, b"jpeg%d" % i)


REPLY = ["Hi there, nice to ", "meet you! ", "I design **apps** 😊 for a living. ", "What about you?"]


def participant(**kw) -> Participant:
    return Participant(Persona(id="maya", name="Maya", voice_id="af_heart", **kw))


def collector():
    events = []

    async def delta(turn_id, d):
        events.append(("delta", d))

    async def sentence(turn_id, seq, text, clip, start_at):
        events.append(("sentence", seq, text, start_at, clip.duration_s))

    async def frame(turn_id, seq, f, at):
        events.append(("frame", seq, f.index, at))
    return events, ReplyEvents(delta, sentence, frame)


async def test_reply_speaks_sentences_in_order_and_updates_history():
    p = participant()
    p.history.append(ChatMessage("user", "Hello"))
    tts = FakeTTS()
    events, cb = collector()
    reply = Reply(p, FakeLLM(REPLY), tts, cb)
    await reply.run()

    sentences = [e[2] for e in events if e[0] == "sentence"]
    assert sentences == ["Hi there, nice to meet you!", "I design apps for a living.", "What about you?"]
    assert [v for _, v in tts.said] == ["af_heart"] * 3
    assert p.history[-1] == ChatMessage("assistant", reply.text)
    assert not reply.interrupted and {"first_token", "first_audio", "total"} <= reply.timings.keys()


async def test_cancel_mid_reply_keeps_only_spoken_text():
    p = participant()
    p.history.append(ChatMessage("user", "Hello"))
    events, cb = collector()
    reply = Reply(p, FakeLLM(["First sentence is here. ", "Second one ", "never ", "finishes."], delay=0.05), FakeTTS(), cb)
    task = asyncio.create_task(reply.run())
    while not reply.spoken:
        await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert reply.interrupted and reply.spoken == ["First sentence is here."]
    assert p.history[-1].content == "First sentence is here. —"


def test_history_window_respects_max_turns_and_starts_with_user():
    p = participant(history=HistorySettings(max_turns=2))
    for i in range(5):
        p.history += [ChatMessage("user", f"u{i}"), ChatMessage("assistant", f"a{i}")]
    p.history.append(ChatMessage("user", "latest"))
    msgs = p.llm_messages()
    assert msgs[0].role == "system" and "You are Maya." in msgs[0].content
    assert [m.content for m in msgs[1:]] == ["u4", "a4", "latest"]


# ---------------------------------------------------------------- WebSocket
@pytest.fixture
def app(tmp_path):
    app = FastAPI()
    app.include_router(router)
    store = PersonaStore(tmp_path / "personas")
    persona = store.create(PersonaFields(name="Maya", voice_id="af_heart"))
    app.state.persona_id = persona.id
    app.state.personas = store
    app.state.transcripts = TranscriptStore(tmp_path / "transcripts")
    app.state.engines = SimpleNamespace(llm=FakeLLM(REPLY), tts=FakeTTS(), avatar=None, stt=FakeSTT(),
                                        ready=lambda e: e is not None)
    # VAD stand-in: loud windows are speech
    app.state.vad_factory = lambda: (lambda w: 1.0 if np.abs(w).mean() > 0.1 else 0.0)
    return app


def read_until(ws, kind):
    """Receive messages until one of `kind`; binary audio frames are returned as ('binary', bytes)."""
    out = []
    while True:
        msg = ws.receive()
        if msg.get("bytes") is not None:
            out.append({"type": "binary", "bytes": msg["bytes"]})
            continue
        m = json.loads(msg["text"])
        out.append(m)
        if m["type"] == kind:
            return out


def test_ws_full_turn(app):
    client = TestClient(app)
    with client.websocket_connect("/ws/meeting") as ws:
        ws.send_json({"type": "start", "persona_id": app.state.persona_id})
        started = ws.receive_json()
        assert started["type"] == "meeting_started" and started["participants"][0]["name"] == "Maya"

        ws.send_json({"type": "user_text", "text": "  Hello Maya  "})
        msgs = read_until(ws, "reply_done")
        types = [m["type"] for m in msgs]
        assert types[0] == "transcript" and msgs[0]["entry"]["text"] == "Hello Maya"
        assert types[1] == "reply_started"
        audio = [m for m in msgs if m["type"] == "audio"]
        assert [a["seq"] for a in audio] == [0, 1, 2]
        for i, m in enumerate(msgs):  # every audio header is followed by its PCM frame
            if m["type"] == "audio":
                assert msgs[i + 1]["type"] == "binary" and len(msgs[i + 1]["bytes"]) == m["bytes"] == 4800
        final = [m for m in msgs if m["type"] == "transcript"][-1]["entry"]
        assert final["speaker_name"] == "Maya" and final["text"].endswith("What about you?")
        assert msgs[-1]["interrupted"] is False
        meeting_id = started["meeting_id"]
        ws.send_json({"type": "end"})
        assert ws.receive_json()["type"] == "meeting_ended"

    entries = app.state.transcripts.get(meeting_id)
    assert [e.speaker_id for e in entries] == ["user", app.state.persona_id]


def test_ws_new_message_interrupts_running_reply(app):
    app.state.engines.llm = FakeLLM(["One complete sentence here. ", "Then a long ", "tail ", "of words."], delay=0.1)
    with TestClient(app).websocket_connect("/ws/meeting") as ws:
        ws.send_json({"type": "start", "persona_id": app.state.persona_id})
        ws.receive_json()
        ws.send_json({"type": "user_text", "text": "First"})
        read_until(ws, "audio")
        ws.send_json({"type": "user_text", "text": "Wait, second"})
        msgs = read_until(ws, "reply_done")
        assert msgs[-1]["interrupted"] is True
        partial = [m for m in msgs if m["type"] == "transcript"][-1]["entry"]
        assert partial["interrupted"] and partial["text"] == "One complete sentence here."
        nxt = read_until(ws, "transcript")[-1]["entry"]
        assert nxt["text"] == "Wait, second"


def test_ws_errors(app):
    with TestClient(app).websocket_connect("/ws/meeting") as ws:
        ws.send_json({"type": "user_text", "text": "hi"})
        assert "start a meeting" in ws.receive_json()["message"]
        ws.send_json({"type": "start", "persona_id": "ghost"})
        assert "not found" in ws.receive_json()["message"]
        ws.send_json({"type": "dance"})
        assert "unknown message type" in ws.receive_json()["message"]


def test_transcript_routes(app):
    with TestClient(app) as client:
        with client.websocket_connect("/ws/meeting") as ws:
            ws.send_json({"type": "start", "persona_id": app.state.persona_id})
            mid = ws.receive_json()["meeting_id"]
            ws.send_json({"type": "user_text", "text": "Hello"})
            read_until(ws, "reply_done")
        summary = client.get("/api/transcripts").json()
        assert summary[0]["meeting_id"] == mid and summary[0]["entries"] == 2
        assert len(client.get(f"/api/transcripts/{mid}").json()) == 2
        assert client.get("/api/transcripts/../../etc").status_code == 404


async def test_reply_is_capped_at_max_sentences():
    p = participant()
    p.history.append(ChatMessage("user", "Talk a lot"))
    llm = FakeLLM(["This is sentence number one. This is sentence number two. ",
                   *[f"This is sentence number {i}. " for i in range(3, 10)]])
    events, cb = collector()
    reply = Reply(p, llm, FakeTTS(), cb, max_sentences=3)
    await reply.run()
    assert len(reply.spoken) == 3 and reply.truncated and not reply.interrupted
    assert llm.closed  # the LLM stream was closed right away, not left generating


# ---------------------------------------------------------------- avatar
async def test_sentences_are_scheduled_back_to_back_with_frames():
    p = participant()
    p.history.append(ChatMessage("user", "Hello"))
    events, cb = collector()
    timeline = Timeline()
    av = FakeAvatar()
    track = AvatarTrack(av, av.info, fps=25, lead_ms=300)
    before = now_ms()
    await Reply(p, FakeLLM(REPLY), FakeTTS(), cb, timeline=timeline, avatar=track).run()

    sents = [e for e in events if e[0] == "sentence"]
    assert sents[0][3] >= before + 300                       # first sentence gets the render lead
    for a, b in zip(sents, sents[1:]):                       # the rest follow without gaps
        assert b[3] == pytest.approx(a[3] + a[4] * 1000)
    assert timeline.end_ms == pytest.approx(sents[-1][3] + 100)
    frames = [e for e in events if e[0] == "frame" and e[1] == 1]
    assert [f[2] for f in frames] == [0, 1]                  # 100 ms at 25 fps
    assert frames[1][3] == pytest.approx(sents[1][3] + 40)   # frame time = start_at + i / fps
    # rendering starts on the idle frame that will be showing at start_at
    assert av.renders[0] == track.idle_index(sents[0][3], timeline.epoch_ms)


async def test_avatar_failure_keeps_the_voice():
    p = participant()
    p.history.append(ChatMessage("user", "Hello"))
    events, cb = collector()
    av = FakeAvatar(fail=True)
    reply = Reply(p, FakeLLM(REPLY), FakeTTS(), cb, avatar=AvatarTrack(av, av.info, 25, 0))
    await reply.run()
    assert len(reply.spoken) == 3 and not [e for e in events if e[0] == "frame"]


def test_ws_streams_video_frames_after_their_header(app, tmp_path):
    av_dir = tmp_path / "avatars" / "maya"
    av_dir.mkdir(parents=True)
    for f in ("portrait.png", "idle.mp4"):
        (av_dir / f).write_bytes(b"x")
    (av_dir / "avatar.json").write_text(json.dumps(
        {"id": "maya", "name": "Maya", "portrait": "portrait.png", "idle_video": "idle.mp4"}))
    app.state.avatars = AvatarLibrary(tmp_path / "avatars")
    app.state.config = load_config()
    app.state.engines.avatar = FakeAvatar()
    store = app.state.personas
    pid = app.state.persona_id
    store.update(pid, PersonaFields(name="Maya", voice_id="af_heart", avatar_id="maya"))

    with TestClient(app).websocket_connect("/ws/meeting") as ws:
        ws.send_json({"type": "start", "persona_id": pid})
        started = ws.receive_json()
        avatar = started["participants"][0]["avatar"]
        assert avatar["ready"] and avatar["frames"] == 250 and avatar["idle_url"] == "/api/avatars/maya/idle"
        assert started["clock"]["epoch_ms"] > 0
        ws.send_json({"type": "user_text", "text": "Hello"})
        msgs = read_until(ws, "reply_done")
        frames = [i for i, m in enumerate(msgs) if m["type"] == "video_frame"]
        av_cfg = app.state.config.avatar
        assert len(frames) == 3 * int((0.1 + av_cfg.tail_ms / 1000) * av_cfg.fps)  # 100 ms speech + tail
        for i in frames:
            assert msgs[i + 1]["type"] == "binary" and len(msgs[i + 1]["bytes"]) == msgs[i]["bytes"]
        audio = [m for m in msgs if m["type"] == "audio"]
        assert all("start_at" in a and a["duration_ms"] == 100 for a in audio)


async def test_each_sentence_renders_a_silent_tail():
    p = participant()
    p.history.append(ChatMessage("user", "Hello"))
    events, cb = collector()
    av = FakeAvatar()
    track = AvatarTrack(av, av.info, fps=25, lead_ms=0, tail_ms=200)
    await Reply(p, FakeLLM(["Just one sentence here."]), FakeTTS(), cb, avatar=track).run()
    frames = [e for e in events if e[0] == "frame"]
    assert len(frames) == int((0.1 + 0.2) * 25)  # 100 ms of speech + 200 ms tail
    sent = [e for e in events if e[0] == "sentence"][0]
    assert frames[-1][3] > sent[3] + sent[4] * 1000  # tail frames run past the audio


# ---------------------------------------------------------------- microphone
def test_ws_microphone_turn_becomes_a_reply(app):
    with TestClient(app).websocket_connect("/ws/meeting") as ws:
        ws.send_json({"type": "start", "persona_id": app.state.persona_id})
        ws.receive_json()
        ws.send_json({"type": "mic", "on": True})
        ws.send_bytes(mic_audio("...sssssss........"))   # 0.7 s of speech, then 0.8 s silence
        msgs = read_until(ws, "reply_done")
        speaking = [m for m in msgs if m["type"] == "user_speaking"]
        assert speaking[0]["speaking"] is True and speaking[1] == {"type": "user_speaking", "speaking": False,
                                                                     "transcribing": True}
        user = [m for m in msgs if m["type"] == "transcript"][0]["entry"]
        assert user["speaker_id"] == "user" and user["text"] == "What do you design?"
        assert 0.7 <= app.state.engines.stt.heard[0] <= 1.6  # utterance incl. pre-roll and trailing pause


def test_ws_talking_over_the_character_barges_in(app):
    app.state.engines.llm = FakeLLM(["A long first sentence for you. ", "and then ", "more ", "words."], delay=0.3)
    with TestClient(app).websocket_connect("/ws/meeting") as ws:
        ws.send_json({"type": "start", "persona_id": app.state.persona_id})
        ws.receive_json()
        ws.send_json({"type": "mic", "on": True})
        ws.send_json({"type": "user_text", "text": "Tell me a story"})
        read_until(ws, "audio")
        ws.send_bytes(mic_audio("ssssss"))  # 600 ms of speech while the character talks
        msgs = read_until(ws, "barge_in")
        done = [m for m in msgs if m["type"] == "reply_done"]
        assert done and done[0]["interrupted"] is True


def test_ws_whisper_noise_is_ignored(app):
    app.state.engines.stt = FakeSTT("[BLANK_AUDIO]")
    with TestClient(app).websocket_connect("/ws/meeting") as ws:
        ws.send_json({"type": "start", "persona_id": app.state.persona_id})
        ws.receive_json()
        ws.send_json({"type": "mic", "on": True})
        ws.send_bytes(mic_audio("sssss........"))
        msgs = [ws.receive_json() for _ in range(3)]
        assert msgs[-1] == {"type": "user_speaking", "speaking": False, "transcribing": False}


async def test_gesture_plan_is_sent_when_the_avatar_has_a_library():
    p = participant()
    p.history.append(ChatMessage("user", "Hello"))
    events, cb = collector()
    av = FakeAvatar()
    av.info = AvatarInfo("maya", frames=250, fps=25, width=64, height=36,
                         gestures={"nod": {"frames": 15, "peak": 7}, "brow": {"frames": 20, "peak": 10}})

    class LoudTTS(FakeTTS):  # 4 s of quiet audio with two loud syllables
        async def synthesize(self, text, voice=None):
            x = np.random.default_rng(0).standard_normal(96000).astype(np.float32) * 0.02
            for t in (0.5, 2.6):
                x[int(t * 24000):int((t + 0.12) * 24000)] *= 10
            return AudioClip(x, 24000)

    await Reply(p, FakeLLM(["One sentence only."]), LoudTTS(), cb, avatar=AvatarTrack(av, av.info, 25, 0)).run()
    plan = av.gestures[0]
    assert plan and all(name in ("nod", "brow") for _, name in plan)
    peaks = sorted(s0 + av.info.gestures[name]["peak"] for s0, name in plan)
    assert len(plan) == 2  # 0.6 gestures per second at most
    assert abs(peaks[0] / 25 - 0.5) < 0.15 and abs(peaks[-1] / 25 - 2.6) < 0.15


async def test_no_gesture_plan_without_a_library():
    p = participant()
    p.history.append(ChatMessage("user", "Hello"))
    events, cb = collector()
    av = FakeAvatar()
    await Reply(p, FakeLLM(["One sentence only."]), FakeTTS(), cb, avatar=AvatarTrack(av, av.info, 25, 0)).run()
    assert av.gestures == [None]
