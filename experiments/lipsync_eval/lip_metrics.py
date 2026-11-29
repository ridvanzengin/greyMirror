"""Lip thickness and lip colour per frame (MediaPipe face mesh), to compare idle vs speaking.
Usage: vendor/ampixa/.venv/bin/python experiments/lipsync_eval/lip_metrics.py video.mp4 [...]
Thickness = upper (0-13) and lower (14-17) lip height / face width (234-454).
Colour = mean LAB inside the lip ring (outer lip contour minus inner contour).
Rows also report mouth opening (13-14 / face width) so closed-mouth frames can be compared fairly."""
import sys
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

TASK = str(Path.home() / ".cache/ampixa_talkinghead/weights/common/face_landmarker.task")
OUTER = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146]
INNER = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95]
lm = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=TASK), num_faces=1))


def frame_metrics(bgr):
    h, w = bgr.shape[:2]
    r = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
    if not r.face_landmarks:
        return None
    p = np.array([(q.x * w, q.y * h) for q in r.face_landmarks[0]])
    fw = np.linalg.norm(p[234] - p[454])
    d = lambda a, b: np.linalg.norm(p[a] - p[b]) / fw
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [p[OUTER].astype(np.int32)], 255)
    cv2.fillPoly(mask, [p[INNER].astype(np.int32)], 0)
    mask = cv2.erode(mask, np.ones((3, 3), np.uint8))
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)[mask > 0]
    return [d(0, 13), d(14, 17), d(13, 14), *lab.mean(0)]


def video(path):
    cap, rows = cv2.VideoCapture(path), []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if (m := frame_metrics(f)) is not None:
            rows.append(m)
    return np.array(rows)


if __name__ == "__main__":
    print(f"{'video':38s} {'frames':>6s} {'upper':>6s} {'lower':>6s} {'open':>6s} {'L':>6s} {'a':>6s} {'b':>6s}   (closed: upper lower L a b)")
    for v in sys.argv[1:]:
        a = video(v)
        med = np.median(a, 0)
        closed = a[a[:, 2] < 0.02]
        cm = np.median(closed, 0) if len(closed) else [np.nan] * 6
        print(f"{Path(v).name:38s} {len(a):6d} " + " ".join(f"{x:6.3f}" if i < 3 else f"{x:6.1f}" for i, x in enumerate(med))
              + f"   n={len(closed):3d} {cm[0]:.3f} {cm[1]:.3f} {cm[3]:.1f} {cm[4]:.1f} {cm[5]:.1f}")
