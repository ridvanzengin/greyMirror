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


def test_avatar_provider_selects_engine(tmp_path):
    import yaml
    from pathlib import Path

    from app.engines.avatar_ampixa import AmpixaAvatar
    from app.engines.avatar_musetalk import MuseTalkAvatar
    from app.engines.base import AvatarAssets
    from app.engines.registry import build_engines

    base = yaml.safe_load(open(DEFAULT_CONFIG))
    assert base["avatar"] == "musetalk"  # MuseTalk stays the default
    assert isinstance(build_engines(load_config(DEFAULT_CONFIG)).avatar, MuseTalkAvatar)

    base.pop("avatar_engines")
    base["avatar"] = {"provider": "ampixa", "emotion": "happy"}
    cfg_file = tmp_path / "models.yaml"
    cfg_file.write_text(yaml.safe_dump(base))
    engine = build_engines(load_config(cfg_file)).avatar
    assert isinstance(engine, AmpixaAvatar) and engine.cfg.fps == 20
    cmd = engine.worker_command()
    assert "--emotion" in cmd and "happy" in cmd
    assert cmd[cmd.index("--head-motion") + 1] == "0.5" and cmd[cmd.index("--gesture-strength") + 1] == "0.4"
    assets = AvatarAssets(idle_video=Path("idle.mp4"), talk_video=Path("speaking.mp4"), portrait=Path("p.png"))
    assert engine.prepare_request("maya", assets, Path("cache")) == {
        "portrait": "p.png", "idle_video": "idle.mp4", "cache_dir": "cache"}

    base["avatar"] = {"provider": "none"}
    cfg_file.write_text(yaml.safe_dump(base))
    assert build_engines(load_config(cfg_file)).avatar is None


def test_avatar_engine_env_override(monkeypatch):
    import pytest as _pytest
    monkeypatch.setenv("GREYMIRROR_AVATAR", "ampixa")
    assert load_config(DEFAULT_CONFIG).avatar.provider == "ampixa"
    monkeypatch.setenv("GREYMIRROR_AVATAR", "none")
    assert load_config(DEFAULT_CONFIG).avatar.provider == "none"
    monkeypatch.setenv("GREYMIRROR_AVATAR", "bogus")
    with _pytest.raises(ValueError, match="not defined"):
        load_config(DEFAULT_CONFIG)


def test_musetalk_prepare_request_includes_gesture_clips():
    from pathlib import Path

    from app.engines.avatar_musetalk import MuseTalkAvatar
    from app.engines.base import AvatarAssets

    cfg = load_config(DEFAULT_CONFIG).avatar
    engine = MuseTalkAvatar(cfg)
    assets = AvatarAssets(idle_video=Path("idle.mp4"), talk_video=Path("still.mp4"),
                          gesture_clips=[{"name": "nod", "path": Path("g/nod.mp4"), "peak": 8}])
    req = engine.prepare_request("maya", assets, Path("c"))
    assert req == {"video": "still.mp4", "cache_dir": "c", "clips": [{"name": "nod", "path": "g/nod.mp4", "peak": 8}]}
    assert "clips" not in engine.prepare_request("maya", AvatarAssets(idle_video=Path("idle.mp4")), Path("c"))


def test_kokoro_cache_check(tmp_path, monkeypatch):
    from app.engines.tts_kokoro import cache_complete
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    snap = tmp_path / "models--hexgrad--Kokoro-82M" / "snapshots" / "abc"
    (snap / "voices").mkdir(parents=True)
    for f in ("config.json", "kokoro-v1_0.pth", "voices/af_heart.pt"):
        (snap / f).write_bytes(b"x")
    assert cache_complete("hexgrad/Kokoro-82M", ["af_heart"])
    assert not cache_complete("hexgrad/Kokoro-82M", ["af_heart", "am_michael"])  # a voice is missing
    assert not cache_complete("other/model", ["af_heart"])


def test_memory_accounting():
    import os

    from app.engines.memory import process_tree_gb, system_summary
    assert process_tree_gb(os.getpid()) > 0
    assert process_tree_gb(None) is None and process_tree_gb(999_999_9) is None
    m = system_summary()
    assert 0 < m["system_available_gb"] <= m["system_total_gb"] and m["backend_gb"] > 0
