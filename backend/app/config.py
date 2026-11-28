"""Load engine configuration from config/models.yaml."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field

BACKEND_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = BACKEND_DIR.parent
DEFAULT_CONFIG = BACKEND_DIR / "config" / "models.yaml"


def data_dir() -> Path:
    """User data (personas, avatars, transcripts). Override with GREYMIRROR_DATA_DIR."""
    return resolve_path(os.environ.get("GREYMIRROR_DATA_DIR", "data"))


def resolve_path(p: str | Path) -> Path:
    path = Path(p).expanduser()
    return path if path.is_absolute() else (REPO_ROOT / path).resolve()


class OllamaConfig(BaseModel):
    provider: Literal["ollama"] = "ollama"
    base_url: str = "http://127.0.0.1:11434"
    model: str
    keep_alive: str = "30m"
    request_timeout_s: float = 120
    options: dict[str, Any] = Field(default_factory=dict)


class WhisperCppConfig(BaseModel):
    provider: Literal["whisper_cpp"] = "whisper_cpp"
    server_binary: str
    model_path: str
    host: str = "127.0.0.1"
    port: int = 8178
    language: str = "en"
    threads: int = 4
    startup_timeout_s: float = 30


class KokoroConfig(BaseModel):
    provider: Literal["kokoro"] = "kokoro"
    device: str = "cpu"
    lang_code: str = "a"
    repo_id: str = "hexgrad/Kokoro-82M"
    default_voice: str = "af_heart"
    sample_rate: int = 24000


class NoAvatarConfig(BaseModel):
    provider: Literal["none"] = "none"


class AppConfig(BaseModel):
    llm: OllamaConfig
    stt: WhisperCppConfig
    tts: KokoroConfig
    avatar: NoAvatarConfig = NoAvatarConfig()


def load_config(path: str | Path | None = None) -> AppConfig:
    path = Path(path or os.environ.get("GREYMIRROR_CONFIG") or DEFAULT_CONFIG)
    with open(path) as f:
        return AppConfig.model_validate(yaml.safe_load(f))
