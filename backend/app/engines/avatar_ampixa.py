"""Ampixa/talkinghead (backend/workers/ampixa_worker.py): the whole face is animated from the
portrait (lips, expression, head motion, speech-rhythm gestures, optional emotion). Experimental."""
from __future__ import annotations

from pathlib import Path

from ..config import AmpixaConfig, resolve_path
from .avatar_worker import WorkerAvatar
from .base import AvatarAssets


class AmpixaAvatar(WorkerAvatar):
    name = "avatar.ampixa"
    label = "Ampixa talking head"
    worker_script = "ampixa_worker.py"
    cfg: AmpixaConfig

    def required_paths(self):
        return [(resolve_path(self.cfg.python), "Ampixa Python environment (vendor/ampixa/.venv)")]

    def worker_command(self):
        return [str(resolve_path(self.cfg.python)),
                "--renderer", self.cfg.renderer,
                "--emotion", self.cfg.emotion or "",
                "--head-motion", str(self.cfg.head_motion),
                "--gestures", "auto" if self.cfg.gestures else "none",
                "--gesture-strength", str(self.cfg.gesture_strength),
                "--jpeg-quality", str(self.cfg.jpeg_quality)]

    def prepare_request(self, avatar_id: str, assets: AvatarAssets, cache_dir: Path) -> dict:
        if assets.portrait is None:
            raise ValueError(f"avatar {avatar_id} has no portrait")
        # Ampixa animates the still portrait; the idle loop is only measured (frames/fps for the player).
        return {"portrait": str(assets.portrait), "idle_video": str(assets.idle_video), "cache_dir": str(cache_dir)}
