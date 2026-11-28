"""Measure skin colour (LAB) on face-tracked cheek/forehead patches, per frame, vs the portrait.
Usage: vendor/ampixa/.venv/bin/python experiments/realtime_face/skin_color.py video.mp4 [...]"""
import sys
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

PORTRAIT = "experiments/avatar_source/out/portrait_42_seed_42.png"
TASK = str(Path.home() / ".cache/ampixa_talkinghead/weights/common/face_landmarker.task")
# MediaPipe face-mesh landmarks at the centre of each patch: left cheek, right cheek, forehead
CENTRES, R = (205, 425, 151), 9
lm = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=TASK), num_faces=1))


def stats(bgr):
    h, w = bgr.shape[:2]
    res = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
    if not res.face_landmarks:
        return None
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    pts = [(int(res.face_landmarks[0][i].x * w), int(res.face_landmarks[0][i].y * h)) for i in CENTRES]
    return np.array([lab[y - R:y + R, x - R:x + R].reshape(-1, 3).mean(0) for x, y in pts]).mean(0)


def video(path):
    cap, out = cv2.VideoCapture(path), []
    while (r := cap.read())[0]:
        if (s := stats(r[1])) is not None:
            out.append(s)
    return np.array(out)


if __name__ == "__main__":
    ref = stats(cv2.imread(PORTRAIT))
    print(f"portrait L,a,b {ref.round(1)}")
    for path in sys.argv[1:]:
        s = video(path)
        d = s - ref
        print(f"{Path(path).name:<28} offset L,a,b {d.mean(0).round(1)}  std {s.std(0).round(2)}  "
              f"L range {s[:, 0].min():.0f}-{s[:, 0].max():.0f}  ({len(s)} frames)")
