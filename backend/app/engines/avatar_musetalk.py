"""MuseTalk 1.5 lip-sync (backend/workers/musetalk_worker.py): the mouth is regenerated over the
avatar's talking loop; head motion and gestures come from that pre-rendered loop."""
from __future__ import annotations

import logging
from pathlib import Path

from ..config import MuseTalkConfig, resolve_path
from .avatar_worker import WorkerAvatar
from .base import AvatarAssets

log = logging.getLogger(__name__)


class MuseTalkAvatar(WorkerAvatar):
    name = "avatar.musetalk"
    label = "MuseTalk 1.5"
    worker_script = "musetalk_worker.py"
    cfg: MuseTalkConfig

    def required_paths(self):
        return [(resolve_path(self.cfg.python), "MuseTalk Python environment"),
                (resolve_path(self.cfg.unet_coreml), "Core ML UNet"),
                (resolve_path(self.cfg.musetalk_dir), "MuseTalk checkout")]

    def worker_command(self):
        lips = self.cfg.lip_transfer
        lip_args = []
        if lips.enabled:
            path = resolve_path(lips.landmarker)
            if path.exists():
                lip_args = ["--lip-landmarker", str(path), "--lip-thickness", str(lips.thickness),
                            "--lip-smoothing", str(lips.point_smoothing)]
            else:
                log.warning("lip transfer disabled: %s not found", path)
        return [str(resolve_path(self.cfg.python)),
                "--musetalk-dir", str(resolve_path(self.cfg.musetalk_dir)),
                "--unet-coreml", str(resolve_path(self.cfg.unet_coreml)),
                "--unet-compute-units", self.cfg.unet_compute_units,
                "--jpeg-quality", str(self.cfg.jpeg_quality),
                "--latent-smoothing", str(self.cfg.latent_smoothing), *lip_args]

    def prepare_request(self, avatar_id: str, assets: AvatarAssets, cache_dir: Path) -> dict:
        # Lips are rendered over the talking loop (falls back to the idle loop).
        req = {"video": str(assets.talk_video or assets.idle_video), "cache_dir": str(cache_dir)}
        if assets.gesture_clips:  # speech-timed gestures: clips start and end at the talking loop's pose
            req["clips"] = [{"name": c["name"], "path": str(c["path"]), "peak": c["peak"]} for c in assets.gesture_clips]
        return req
