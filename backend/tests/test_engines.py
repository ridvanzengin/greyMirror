import json

import httpx
import numpy as np
import pytest

from app.config import DEFAULT_CONFIG, OllamaConfig, WhisperCppConfig, load_config
from app.engines.base import AudioClip, ChatMessage, EngineError
from app.engines.llm_ollama import OllamaLLM
from app.engines.stt_whisper_cpp import WhisperCppSTT, _to_16k


def test_default_config_loads():
    cfg = load_config(DEFAULT_CONFIG)
    assert cfg.llm.model and cfg.stt.model_path and cfg.tts.default_voice


def ollama(handler) -> OllamaLLM:
    return OllamaLLM(OllamaConfig(model="test-model"), transport=httpx.MockTransport(handler))


async def test_ollama_streams_content_and_sends_messages():
    seen = {}

    def handler(req: httpx.Request):
        seen.update(json.loads(req.content))
        lines = [{"message": {"content": "Hel"}}, {"message": {"content": "lo."}},
                 {"message": {"content": ""}, "done": True, "eval_count": 2, "eval_duration": 1e8}]
        return httpx.Response(200, content="\n".join(json.dumps(x) for x in lines))

    out = [t async for t in ollama(handler).stream_chat([ChatMessage("user", "hi")])]
    assert out == ["Hel", "lo."]
    assert seen["model"] == "test-model" and seen["stream"] is True and seen["think"] is False
    assert seen["messages"] == [{"role": "user", "content": "hi"}]


async def test_ollama_reports_model_errors():
    def handler(req):
        return httpx.Response(404, json={"error": "model 'test-model' not found"})

    with pytest.raises(EngineError, match="not found"):
        async for _ in ollama(handler).stream_chat([ChatMessage("user", "hi")]):
            pass
    with pytest.raises(EngineError, match="could not load"):
        await ollama(handler).start()


async def test_ollama_unreachable_is_engine_error():
    def handler(req):
        raise httpx.ConnectError("refused")

    with pytest.raises(EngineError, match="Cannot reach"):
        await ollama(handler).start()


async def test_whisper_transcribe_posts_wav():
    def handler(req: httpx.Request):
        assert req.url.path == "/inference"
        assert b"RIFF" in req.content and b'name="language"' in req.content
        return httpx.Response(200, json={"text": " hello world \n"})

    stt = WhisperCppSTT(WhisperCppConfig(server_binary="x", model_path="y"),
                        transport=httpx.MockTransport(handler))
    clip = AudioClip(np.zeros(24000, np.float32), 24000)
    assert await stt.transcribe(clip) == "hello world"


def test_whisper_missing_binary_is_engine_error():
    import asyncio
    stt = WhisperCppSTT(WhisperCppConfig(server_binary="/nope/whisper-server", model_path="/nope/m.bin"))
    with pytest.raises(EngineError, match="not found"):
        asyncio.run(stt.start())


def test_resample_to_16k_length():
    assert len(_to_16k(AudioClip(np.zeros(24000, np.float32), 24000))) == 16000


def test_resolve_path_keeps_symlinks(tmp_path):
    from app.config import resolve_path
    target = tmp_path / "real_python"
    target.write_text("")
    link = tmp_path / "venv_python"
    link.symlink_to(target)
    assert resolve_path(link) == link
    assert resolve_path("a/../b").name == "b"
