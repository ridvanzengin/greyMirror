"""Render a WAV with the app's current MuseTalk engine over Maya's talking base; save frames as mp4.
Run from backend/:  uv run python ../experiments/lipsync_eval/render_musetalk.py in.wav out.mp4"""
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


async def main(wav, out):
    cfg = load_config()
    eng = MuseTalkAvatar(cfg.avatar)
    await eng.start()
    lib = AvatarLibrary(Path("../data/avatars"))
    assets = AvatarAssets(idle_video=lib.file("maya", "idle"), talk_video=lib.file("maya", "talk"),
                          portrait=lib.file("maya", "portrait"))
    info = await eng.prepare("maya", assets, lib.root / "maya" / ".musetalk")
    data, sr = sf.read(wav, dtype="float32", always_2d=True)
    fps = cfg.avatar.fps if hasattr(cfg.avatar, "fps") else 20
    tmp = Path(tempfile.mkdtemp())
    async for f in eng.render("maya", AudioClip(data.mean(1), sr), 0, fps):
        (tmp / f"{f.index:05d}.jpg").write_bytes(f.jpeg)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", str(tmp / "%05d.jpg"),
                    "-i", wav, "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", "-shortest", out], check=True)
    await eng.stop()
    print("ok", info)

import logging; logging.basicConfig(level=logging.DEBUG)
asyncio.run(main(sys.argv[1], sys.argv[2]))
