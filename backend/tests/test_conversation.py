import asyncio
import json
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.conversation import router
from app.engines.base import AudioClip, ChatMessage, LLMEngine, TTSEngine, Voice
from app.meeting.meeting import Participant
from app.meeting.pipeline import Reply, ReplyEvents
from app.meeting.transcripts import TranscriptStore
from app.personas.models import HistorySettings, Persona, PersonaFields
from app.personas.store import PersonaStore


class FakeLLM(LLMEngine):
    def __init__(self, fragments, delay=0.0):
        self.fragments, self.delay, self.calls = fragments, delay, []

    async def status(self): ...

    async def stream_chat(self, messages):
        self.calls.append(messages)
        for f in self.fragments:
            await asyncio.sleep(self.delay)
            yield f


class FakeTTS(TTSEngine):
    def __init__(self):
        self.said = []

    async def status(self): ...

    def voices(self):
        return [Voice("af_heart", "Heart")]

    async def synthesize(self, text, voice=None):
        self.said.append((text, voice))
        await asyncio.sleep(0)
        return AudioClip(np.full(240, 0.5, np.float32), 24000)


REPLY = ["Hi there, nice to ", "meet you! ", "I design **apps** 😊 for a living. ", "What about you?"]


def participant(**kw) -> Participant:
    return Participant(Persona(id="maya", name="Maya", voice_id="af_heart", **kw))


def collector():
    events = []

    async def delta(turn_id, d):
        events.append(("delta", d))

    async def sentence(turn_id, seq, text, clip):
        events.append(("sentence", seq, text))
    return events, ReplyEvents(delta, sentence)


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
    app.state.engines = SimpleNamespace(llm=FakeLLM(REPLY), tts=FakeTTS())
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
                assert msgs[i + 1]["type"] == "binary" and len(msgs[i + 1]["bytes"]) == m["bytes"] == 480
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
