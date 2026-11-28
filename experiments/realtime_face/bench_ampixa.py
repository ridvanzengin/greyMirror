"""Step 2 of the real-time face experiment: Ampixa/talkinghead (Ditto-derived, Core ML) on Maya.

Renders a Kokoro clip in a few variants, twice each (cold, warm), and reports speed and memory.
Run with Ampixa's own environment:
  vendor/ampixa/.venv/bin/python experiments/realtime_face/bench_ampixa.py
"""
import json
import os
import resource
import sys
import time
from pathlib import Path

import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "experiments/realtime_face/out"
OUT.mkdir(parents=True, exist_ok=True)
PORTRAIT = ROOT / "experiments/avatar_source/out/portrait_42_seed_42.png"
AUDIO = ROOT / "experiments/tts/out/kokoro_af_heart_cpu.wav"

t = time.perf_counter()
from ampixa_talkinghead import Avatar  # noqa: E402

avatar = Avatar(str(PORTRAIT))
print(f"[setup] Avatar() incl. weights/model load: {time.perf_counter() - t:.1f}s", flush=True)
seconds = sf.info(str(AUDIO)).duration

VARIANTS = {
    "default": {},
    "gestures": {"gestures": "auto", "head_motion": 1.2},
    "happy_gestures": {"emotion": "happy", "gestures": "auto", "head_motion": 1.2},
}
only = sys.argv[1:] or list(VARIANTS)
for name in only:
    for run in ("cold", "warm"):
        t = time.perf_counter()
        out = avatar.speak(str(AUDIO), OUT / f"ampixa_{name}.mp4", **VARIANTS[name])
        dt = time.perf_counter() - t
        stats = getattr(avatar, "last_stats", None)
        print(f"[{name}/{run}] {seconds:.1f}s of audio in {dt:.2f}s -> real-time factor {seconds / dt:.2f}x"
              f" | stats: {json.dumps(stats, default=str)[:400] if stats else '-'}", flush=True)
print(f"[mem] peak RSS of this process: {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30:.2f} GB")
print("[out]", *sorted(str(p) for p in OUT.glob("ampixa_*.mp4")), sep="\n  ")
