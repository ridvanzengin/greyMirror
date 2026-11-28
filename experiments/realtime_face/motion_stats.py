"""Head-motion amplitude, blink count, skin colour and start/end pose vs the portrait, per video.
Usage: vendor/ampixa/.venv/bin/python experiments/realtime_face/motion_stats.py video.mp4 [...]"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from skin_color import PORTRAIT, lm, mp, stats  # noqa: E402


def landmarks(bgr):
    h, w = bgr.shape[:2]
    r = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
    if not r.face_landmarks:
        return None
    return np.array([(p.x * w, p.y * h) for p in r.face_landmarks[0]])


def eye_open(pts):  # vertical eyelid gap / eye width, both eyes
    return np.mean([np.linalg.norm(pts[t] - pts[b]) / np.linalg.norm(pts[l] - pts[r])
                    for t, b, l, r in ((159, 145, 33, 133), (386, 374, 362, 263))])


ref_img = cv2.imread(PORTRAIT)
ref = landmarks(ref_img)
for path in sys.argv[1:]:
    cap, nose, eyes, skin = cv2.VideoCapture(path), [], [], []
    while (r := cap.read())[0]:
        pts = landmarks(r[1])
        if pts is None:
            continue
        nose.append(pts[1])
        eyes.append(eye_open(pts))
        skin.append(stats(r[1]))
    nose, eyes, skin = np.array(nose), np.array(eyes), np.array(skin)
    blinks = int(np.sum((eyes[1:] < 0.5 * np.median(eyes)) & (eyes[:-1] >= 0.5 * np.median(eyes))))
    dist = lambda p: np.linalg.norm(p - ref[1])  # noqa: E731
    print(f"{Path(path).name:<22} nose std x/y {nose.std(0).round(1)} px, max move {np.max([dist(p) for p in nose]):.0f} px | "
          f"start/end off portrait {dist(nose[0]):.1f}/{dist(nose[-1]):.1f} px | blinks {blinks} | "
          f"skin L std {skin[:, 0].std():.2f}, a/b mean {skin[:, 1].mean():.1f}/{skin[:, 2].mean():.1f}")
