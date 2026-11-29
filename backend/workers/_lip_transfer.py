"""Real-lip texture transfer: keep the identity's own lips on top of a lip-sync model's mouth.

MuseTalk regenerates the lower face at 256 px from its training data, so while speaking the lips
come out thinner, paler and blurrier than the avatar's real lips. This post-pass keeps MuseTalk's
mouth *shape* and teeth, but takes the lip *texture* (colour, gloss, edges) from the base frame:

1. Face-mesh landmarks on the rendered frame (per frame) and on its base frame (cached per bank frame).
2. The lip ring (outer contour -> inner contour) plus a skin margin around it is warped triangle by
   triangle from the base frame onto the rendered lip shape.
3. Feather-blend it in; inside the inner contour (teeth, tongue) the rendered pixels are kept.

`thickness` (0-1) pushes the rendered outer contour back toward the base frame's lip thickness
(only ever thicker). `point_smoothing` (0-0.8) is an EMA on the rendered lip points, against jitter.
Measured in experiments/lipsync_eval/: ~9 ms per frame on an M3 Pro (7 ms of it the landmarker).
"""
from __future__ import annotations

import cv2
import numpy as np

# MediaPipe face-mesh indices; OUTER[k] and INNER[k] face each other across the lip.
OUTER = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146]
INNER = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95]
_N = len(OUTER)
# Triangles over the points [inner, outer, margin]: two rings of quads, each split in two.
_TRIS = []
for _a in range(_N):
    _b = (_a + 1) % _N
    _TRIS += [(_a, _b, _N + _b), (_a, _N + _b, _N + _a),
              (_N + _a, _N + _b, 2 * _N + _b), (_N + _a, 2 * _N + _b, 2 * _N + _a)]
MARGIN = 1.25   # skin margin ring, relative to the outer contour around its centre
FEATHER = 0.35  # how far into the margin the blend stays fully opaque


class LipTransfer:
    def __init__(self, landmarker_path: str, thickness: float = 0.7, point_smoothing: float = 0.5):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self._mp = mp
        self._lm = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=landmarker_path), num_faces=1))
        self.thickness = thickness
        self.point_smoothing = point_smoothing

    def lips(self, bgr: np.ndarray) -> np.ndarray | None:
        """Outer and inner lip contours as a (2, N, 2) float32 array in pixels, or None."""
        h, w = bgr.shape[:2]
        res = self._lm.detect(self._mp.Image(image_format=self._mp.ImageFormat.SRGB,
                                             data=np.ascontiguousarray(bgr[..., ::-1])))
        if not res.face_landmarks:
            return None
        p = res.face_landmarks[0]
        return np.array([[(p[i].x * w, p[i].y * h) for i in idx] for idx in (OUTER, INNER)], np.float32)

    def apply(self, base: np.ndarray, base_lips: np.ndarray | None, frame: np.ndarray,
              prev_lips: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray | None]:
        """Returns (frame with the base frame's lips, the smoothed lip points to pass as prev_lips)."""
        lips = self.lips(frame)
        if lips is None or base_lips is None:
            return frame, prev_lips
        if prev_lips is not None and self.point_smoothing > 0:
            lips = self.point_smoothing * prev_lips + (1 - self.point_smoothing) * lips
        pts = np.vstack([base_lips.reshape(-1, 2), lips.reshape(-1, 2)])
        c = pts.mean(0)
        r = int(np.ptp(pts, 0).max()) + 8
        H, W = frame.shape[:2]
        x0, y0 = max(int(c[0]) - r, 0), max(int(c[1]) - r, 0)
        x1, y1 = min(int(c[0]) + r, W), min(int(c[1]) + r, H)
        off = np.float32([x0, y0])
        out = frame.copy()
        out[y0:y1, x0:x1] = self._blend(base[y0:y1, x0:x1], frame[y0:y1, x0:x1], base_lips - off, lips - off)
        return out, lips

    # ------------------------------------------------------------------ internals
    def _rings(self, lips, ref=None):
        o, i = lips[0].copy(), lips[1]
        if ref is not None and self.thickness > 0:
            d, dr = o - i, ref[0] - ref[1]
            ratio = np.linalg.norm(dr, axis=1) / np.maximum(np.linalg.norm(d, axis=1), 1e-3)
            o = i + d * (1 + self.thickness * (np.clip(ratio, 1, 1.6) - 1))[:, None]
        c = o.mean(0)
        return o, i, c + (o - c) * MARGIN

    def _blend(self, base, frame, base_lips, lips):
        ob, ib, mb = self._rings(base_lips)
        ot, it, mt = self._rings(lips, base_lips)
        src, dst = np.vstack([ib, ob, mb]), np.vstack([it, ot, mt])
        basef, warped = base.astype(np.float32), frame.astype(np.float32)
        for tri in _TRIS:
            _warp_triangle(basef, warped, src[list(tri)], dst[list(tri)])
        h, w = frame.shape[:2]
        m = np.zeros((h, w), np.float32)
        cv2.fillPoly(m, [np.int32(ot + (mt - ot) * FEATHER)], 1.0, cv2.LINE_AA)
        cv2.fillPoly(m, [np.int32(it)], 0.0, cv2.LINE_AA)
        k = max(3, int(np.linalg.norm(ot[0] - ot[_N // 2]) * 0.06) | 1)
        m = cv2.GaussianBlur(m, (k, k), 0)[..., None]
        return np.clip(frame * (1 - m) + warped * m, 0, 255).astype(np.uint8)


def _warp_triangle(src, dst, s, d):
    x, y, w, h = cv2.boundingRect(np.float32([d]))
    sx, sy, sw, sh = cv2.boundingRect(np.float32([s]))
    patch = src[max(sy, 0):sy + sh, max(sx, 0):sx + sw]
    if w <= 0 or h <= 0 or patch.size == 0:
        return
    M = cv2.getAffineTransform(np.float32(s - [max(sx, 0), max(sy, 0)]), np.float32(d - [x, y]))
    warped = cv2.warpAffine(patch, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)
    mask = np.zeros((h, w), np.float32)
    cv2.fillConvexPoly(mask, np.int32(d - [x, y]), 1.0, cv2.LINE_AA)
    H, W = dst.shape[:2]
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
    if x1 <= x0 or y1 <= y0:
        return
    mm = mask[y0 - y:y1 - y, x0 - x:x1 - x, None]
    dst[y0:y1, x0:x1] = dst[y0:y1, x0:x1] * (1 - mm) + warped[y0 - y:y1 - y, x0 - x:x1 - x] * mm
