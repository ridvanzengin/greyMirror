"""Render a WAV with the app's current MuseTalk engine over Maya's talking base; save frames as mp4.
Run from backend/:  PYTHONPATH=. uv run python ../experiments/lipsync_eval/render_musetalk.py in.wav out.mp4 [avatar_id]
Also prepares (and caches) the avatar exactly as the app does, gesture clips included."""
import asyncio
import sys
from pathlib import Path

import subprocess
import tempfile

import soundfile as sf

from app.avatars import AvatarLibrary
from app.config import load_config
from app.engines.avatar_musetalk import MuseTalkAvatar
from app.engines.base import AudioClip, AvatarAssets


async def main(wav, out, avatar_id="maya"):
    cfg = load_config()
    eng = MuseTalkAvatar(cfg.avatar)
    await eng.start()
    lib = AvatarLibrary(Path("../data/avatars").resolve())  # absolute: the worker runs in vendor/MuseTalk
    clips, _ = lib.gestures(avatar_id)
    assets = AvatarAssets(idle_video=lib.file(avatar_id, "idle"), talk_video=lib.file(avatar_id, "talk"),
                          portrait=lib.file(avatar_id, "portrait"), gesture_clips=clips)
    info = await eng.prepare(avatar_id, assets, lib.root / avatar_id / ".musetalk")
    data, sr = sf.read(wav, dtype="float32", always_2d=True)
    fps = cfg.avatar.fps if hasattr(cfg.avatar, "fps") else 20
    tmp = Path(tempfile.mkdtemp())
    async for f in eng.render(avatar_id, AudioClip(data.mean(1), sr), 0, fps):
        (tmp / f"{f.index:05d}.jpg").write_bytes(f.jpeg)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", str(tmp / "%05d.jpg"),
                    "-i", wav, "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", "-shortest", out], check=True)
    await eng.stop()
    print("ok", info)

import logging; logging.basicConfig(level=logging.DEBUG)
asyncio.run(main(*sys.argv[1:4]))
