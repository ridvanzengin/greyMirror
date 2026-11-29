"""Mouth crops, same box for every frame: idle frame, then speaking frames at given indices.
Usage: python mouth_tiles.py idle.mp4 talk.mp4 out.png i1 i2 ..."""
import sys
import cv2
import numpy as np
from lip_metrics import lm, mp

def frames(path, idx):
    cap, out, i = cv2.VideoCapture(path), {}, 0
    while True:
        ok, f = cap.read()
        if not ok: break
        if i in idx: out[i] = f
        i += 1
    return out

idle = frames(sys.argv[1], {0})[0]
idx = [int(x) for x in sys.argv[4:]]
talk = frames(sys.argv[2], set(idx))
h, w = idle.shape[:2]
r = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(idle, cv2.COLOR_BGR2RGB)))
p = np.array([(q.x * w, q.y * h) for q in r.face_landmarks[0]])
cx, cy = p[[61, 291, 0, 17]].mean(0); s = int(np.linalg.norm(p[61] - p[291]) * 1.0)
box = lambda f: cv2.resize(f[int(cy - s * .6):int(cy + s * .6), int(cx - s):int(cx + s)], (400, 240), interpolation=cv2.INTER_CUBIC)
tiles = [cv2.putText(box(idle).copy(), "idle", (8, 26), 0, .8, (255, 255, 255), 2)]
tiles += [cv2.putText(box(talk[i]).copy(), f"speaking #{i}", (8, 26), 0, .8, (255, 255, 255), 2) for i in idx]
rows = [np.hstack(tiles[k:k + 3] + [np.zeros_like(tiles[0])] * (3 - len(tiles[k:k + 3]))) for k in range(0, len(tiles), 3)]
cv2.imwrite(sys.argv[3], np.vstack(rows))
