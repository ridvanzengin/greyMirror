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
    """Absolute path; relative paths are taken from the repo root. Symlinks are NOT followed:
    a venv's bin/python is a symlink, and resolving it would escape the venv."""
    path = Path(p).expanduser()
    return Path(os.path.normpath(path if path.is_absolute() else REPO_ROOT / path))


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


class LipTransferConfig(BaseModel):
    """Put the avatar's real lip texture back over MuseTalk's mouth (backend/workers/_lip_transfer.py)."""
    enabled: bool = False
    landmarker: str = "models/mediapipe/face_landmarker.task"  # MediaPipe Face Landmarker (Apache-2.0)
    thickness: float = Field(0.7, ge=0, le=1, description="0 = MuseTalk's lip thickness, 1 = the idle video's")
    point_smoothing: float = Field(0.5, ge=0, le=0.8, description="EMA on the tracked lip points (less jitter)")


class MuseTalkConfig(BaseModel):
    provider: Literal["musetalk"] = "musetalk"
    python: str                      # MuseTalk's own environment (pins old diffusers/transformers)
    musetalk_dir: str
    unet_coreml: str                 # produced by experiments/avatar_musetalk/coreml_unet.py
    unet_compute_units: Literal["CPU_AND_NE", "CPU_AND_GPU", "ALL"] = "CPU_AND_NE"
    fps: float = 25
    jpeg_quality: int = Field(85, ge=30, le=100)
    latent_smoothing: float = Field(0.25, ge=0, le=0.6, description="Blend each frame with the previous "
                                    "one before decoding: less teeth flicker, slightly softer motion")
    lead_ms: int = Field(500, ge=0, description="Head start given to rendering before a sentence plays")
    tail_ms: int = Field(300, ge=0, le=2000, description="Silence rendered after each sentence so the "
                         "mouth closes naturally instead of snapping shut")
    startup_timeout_s: float = 120
    lip_transfer: LipTransferConfig = Field(default_factory=lambda: LipTransferConfig())


class ConversationConfig(BaseModel):
    # Small models ignore "keep it short"; stop the reply after this many spoken pieces.
    max_reply_sentences: int = Field(5, ge=1, le=50)


class ListeningConfig(BaseModel):
    """Microphone turn detection (see app/meeting/listener.py)."""
    threshold: float = Field(0.5, ge=0, le=1)
    busy_threshold: float = Field(0.75, ge=0, le=1)
    min_speech_ms: int = 200
    end_silence_ms: int = 600
    pre_roll_ms: int = 300
    barge_in_ms: int = 400
    max_utterance_s: float = 30


class AmpixaConfig(BaseModel):
    """Experimental whole-face engine (Ampixa/talkinghead, Apache-2.0)."""
    provider: Literal["ampixa"] = "ampixa"
    python: str = "vendor/ampixa/.venv/bin/python"
    renderer: Literal["realtime", "full", "auto"] = "realtime"
    emotion: str | None = None       # angry, disgust, fear, happy, neutral, sad, surprise, contempt
    head_motion: float = Field(0.5, ge=0, le=2)
    gestures: bool = True            # nods / tilts from speech rhythm
    gesture_strength: float = Field(0.4, ge=0, le=2)
    fps: float = 20
    jpeg_quality: int = Field(85, ge=30, le=100)
    lead_ms: int = Field(1000, ge=0)  # Ampixa computes a sentence's motion before its first frame
    tail_ms: int = Field(300, ge=0, le=2000)
    startup_timeout_s: float = 120


class AppConfig(BaseModel):
    conversation: ConversationConfig = ConversationConfig()
    listening: ListeningConfig = ListeningConfig()
    llm: OllamaConfig
    stt: WhisperCppConfig
    tts: KokoroConfig
    avatar: NoAvatarConfig | MuseTalkConfig | AmpixaConfig = Field(default_factory=NoAvatarConfig,
                                                                   discriminator="provider")


def load_config(path: str | Path | None = None) -> AppConfig:
    path = Path(path or os.environ.get("GREYMIRROR_CONFIG") or DEFAULT_CONFIG)
    with open(path) as f:
        raw = yaml.safe_load(f)
    # `avatar` may name one of `avatar_engines`; GREYMIRROR_AVATAR overrides the choice.
    engines = raw.pop("avatar_engines", {}) or {}
    choice = os.environ.get("GREYMIRROR_AVATAR") or raw.get("avatar")
    if isinstance(choice, str):
        if choice not in engines:
            raise ValueError(f"avatar engine '{choice}' is not defined in avatar_engines ({', '.join(engines)})")
        raw["avatar"] = engines[choice]
    return AppConfig.model_validate(raw)
