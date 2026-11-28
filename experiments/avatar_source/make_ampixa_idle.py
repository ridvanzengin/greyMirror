"""Render an idle/listening loop with Ampixa itself, so idle and talking frames come from the same
decoder (same colour and sharpness) and stay near the portrait's pose, which is where Ampixa's
speech starts and ends. The loop is played forward then backward, so it is seamless.

  vendor/ampixa/.venv/bin/python experiments/avatar_source/make_ampixa_idle.py \
      --portrait data/avatars/maya/portrait.png --out data/avatars/maya/idle_ampixa.mp4
"""
import argparse
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
from ampixa_talkinghead import Avatar

p = argparse.ArgumentParser()
p.add_argument("--portrait", required=True)
p.add_argument("--out", required=True)
p.add_argument("--seconds", type=float, default=5.0, help="half the loop (forward part)")
p.add_argument("--head-motion", type=float, default=0.35)
p.add_argument("--nods", type=int, default=1, help="small listening nods in the forward half")
p.add_argument("--seed", type=int, default=3)
args = p.parse_args()

rng = np.random.default_rng(args.seed)
with tempfile.TemporaryDirectory() as tmp:
    silence = Path(tmp) / "silence.wav"
    # near-silent room tone rather than digital zero, so the audio features look like listening
    sf.write(silence, (rng.standard_normal(int(16000 * args.seconds)) * 1e-4).astype(np.float32), 16000)
    gestures = [{"t": float(t), "type": "nod", "dur": 0.9, "amp": 2.5}
                for t in np.linspace(1.5, args.seconds - 1.5, args.nods)] if args.nods else None
    forward = Path(tmp) / "forward.mp4"
    Avatar(args.portrait).speak(silence, forward, head_motion=args.head_motion, gestures=gestures, seed=args.seed)
    # forward + reversed (minus the duplicated end frames) = a seamless loop
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(forward), "-filter_complex",
                    "[0:v]split[a][b];[b]reverse,trim=start_frame=1,setpts=PTS-STARTPTS[r];"
                    "[a]trim=end_frame=%d[f];[f][r]concat=n=2:v=1[v]" % (int(args.seconds * 25) - 1),
                    "-map", "[v]", "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16", args.out],
                   check=True)
print("[out]", args.out)
