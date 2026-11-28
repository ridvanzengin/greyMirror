"""How well do head movements line up with stressed syllables?
Reads a rebuilt call video (+ its .wav): tracks the nose per frame (MediaPipe), finds movement
peaks, finds stresses in the audio (same detector as the backend) and reports the offsets.
Usage: vendor/ampixa/.venv/bin/python experiments/realtime_face/gesture_alignment.py call.mp4"""
import sys
from pathlib import Path

import cv2
import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "backend"))
from app.meeting.gestures import stresses  # noqa: E402
from motion_stats import landmarks  # noqa: E402

video = sys.argv[1]
audio, sr = sf.read(video + ".wav", dtype="float32")
cap, nose = cv2.VideoCapture(video), []
while (r := cap.read())[0]:
    p = landmarks(r[1])
    nose.append(p[1] if p is not None else (np.nan, np.nan))
nose = np.array(nose)
speed = np.r_[0, np.linalg.norm(np.diff(nose, axis=0), axis=1)]  # px per frame at 25 fps
moving = [i for i in range(2, len(speed) - 2) if speed[i] == np.nanmax(speed[i - 2:i + 3]) and speed[i] > 1.2]
spoken = np.nonzero(np.abs(audio) > 0.02)[0]
seg = (spoken[0] / sr, spoken[-1] / sr) if len(spoken) else (0, 0)
st = [f / 25 for f in stresses(audio, sr)]
print(f"speech {seg[0]:.1f}-{seg[1]:.1f}s | {len(st)} stresses | {len(moving)} head-movement peaks "
      f"(during speech: {sum(seg[0] <= m / 25 <= seg[1] for m in moving)}, outside: {sum(not seg[0] <= m / 25 <= seg[1] for m in moving)})")
offs = [min((m / 25 - s for m in moving), key=abs) for s in st] if moving else []
for s, o in zip(st, offs):
    print(f"  stress at {s:5.2f}s -> nearest head movement {o * 1000:+5.0f} ms")
if offs:
    print(f"stresses with a head movement within ±250 ms: {sum(abs(o) <= 0.25 for o in offs)}/{len(offs)}")
