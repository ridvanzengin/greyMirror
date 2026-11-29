"""Prototype: put the identity's real lips (from the base/idle frame) onto MuseTalk's mouth shape.

Per talking frame: face-mesh landmarks on the talking frame and on its base frame; the lip ring
(outer contour -> inner contour) plus a skin margin around it is warped triangle by triangle from the
base frame onto the talking frame's lip shape, then feather-blended in. MuseTalk's teeth / inner mouth
(inside the inner contour) are kept. Optional `thick` pushes the talking upper/lower outer contour
back toward the base frame's lip thickness.

Usage: python lip_transfer.py base.mp4 base_fps talk.mp4 talk_fps out.mp4 [thick 0..1]"""
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
from lip_metrics import INNER, OUTER, lm, mp


def landmarks(bgr):
    h, w = bgr.shape[:2]
    r = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
    return None if not r.face_landmarks else np.array([(q.x * w, q.y * h) for q in r.face_landmarks[0]], np.float32)


def rings(p, thick_ref=None, thick=0.0):
    o, i = p[OUTER].copy(), p[INNER].copy()
    if thick_ref is not None and thick > 0:
        # outer point k sits "above/below" inner point k: scale that distance toward the reference ratio
        d, dr = o - i, thick_ref[0] - thick_ref[1]
        r = np.linalg.norm(dr, axis=1) / np.maximum(np.linalg.norm(d, axis=1), 1e-3)
        r = 1 + thick * (np.clip(r, 1, 1.6) - 1)          # only thicken, never thin
        o = i + d * r[:, None]
    c = o.mean(0)
    m = c + (o - c) * 1.25                                  # skin margin ring for a soft edge
    return o, i, m


def triangles(n=20):
    t = []
    for k in range(n):
        a, b = k, (k + 1) % n
        # indices into concat([inner, outer, margin])
        t += [(a, b, n + b), (a, n + b, n + a), (n + a, n + b, 2 * n + b), (n + a, 2 * n + b, 2 * n + a)]
    return t


def warp_tri(src, dst, s, d):
    r = cv2.boundingRect(np.float32([d]))
    x, y, w, h = r
    if w <= 0 or h <= 0:
        return
    rs = cv2.boundingRect(np.float32([s]))
    sx, sy, sw, sh = rs
    patch = src[sy:sy + sh, sx:sx + sw]
    if patch.size == 0:
        return
    M = cv2.getAffineTransform(np.float32(s - [sx, sy]), np.float32(d - [x, y]))
    out = cv2.warpAffine(patch, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)
    mask = np.zeros((h, w), np.float32)
    cv2.fillConvexPoly(mask, np.int32(d - [x, y]), 1.0, cv2.LINE_AA)
    H, W = dst.shape[:2]
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
    if x1 <= x0 or y1 <= y0:
        return
    mm = mask[y0 - y:y1 - y, x0 - x:x1 - x, None]
    dst[y0:y1, x0:x1] = dst[y0:y1, x0:x1] * (1 - mm) + out[y0 - y:y1 - y, x0 - x:x1 - x] * mm


def transfer(base, talk, thick=0.0, pb=None, pt=None):
    pb = landmarks(base) if pb is None else pb
    pt = landmarks(talk) if pt is None else pt
    if pb is None or pt is None:
        return talk
    # work on a mouth crop only
    allp = np.vstack([pb[OUTER], pt[OUTER]]); c = allp.mean(0)
    r = int(np.ptp(allp, 0).max() * 1.0) + 8
    x0, y0 = max(int(c[0]) - r, 0), max(int(c[1]) - r, 0)
    x1, y1 = min(int(c[0]) + r, talk.shape[1]), min(int(c[1]) + r, talk.shape[0])
    off = np.float32([x0, y0])
    out = talk.copy()
    out[y0:y1, x0:x1] = _transfer(base[y0:y1, x0:x1], talk[y0:y1, x0:x1], thick, pb - off, pt - off)
    return out


def _transfer(base, talk, thick, pb, pt):
    ob, ib, mb = rings(pb)
    ot, it, mt = rings(pt, (ob, ib), thick)
    S, D = np.vstack([ib, ob, mb]), np.vstack([it, ot, mt])
    acc = talk.astype(np.float32).copy()
    warped = acc.copy()
    basef = base.astype(np.float32)
    for tri in triangles():
        warp_tri(basef, warped, S[list(tri)], D[list(tri)])
    # blend mask: 1 on the lip ring, fading to 0 at the margin ring; 0 inside the mouth (keep teeth)
    h, w = talk.shape[:2]
    m = np.zeros((h, w), np.float32)
    cv2.fillPoly(m, [np.int32(ot + (mt - ot) * 0.35)], 1.0, cv2.LINE_AA)
    cv2.fillPoly(m, [np.int32(it)], 0.0, cv2.LINE_AA)
    k = max(3, int(np.linalg.norm(pt[61] - pt[291]) * 0.06) | 1)
    m = cv2.GaussianBlur(m, (k, k), 0)[..., None]
    return np.clip(acc * (1 - m) + warped * m, 0, 255).astype(np.uint8)


def read(path):
    cap, fs = cv2.VideoCapture(path), []
    while (r := cap.read())[0]:
        fs.append(r[1])
    return fs


if __name__ == "__main__":
    base, bfps, talk, tfps, out = read(sys.argv[1]), float(sys.argv[2]), read(sys.argv[3]), float(sys.argv[4]), sys.argv[5]
    thick = float(sys.argv[6]) if len(sys.argv) > 6 else 0.0
    tmp = Path(tempfile.mkdtemp())
    smooth = float(sys.argv[8]) if len(sys.argv) > 8 else 0.0
    bl = {}
    prev = None
    for i, f in enumerate(talk):
        bi = int(round(i * bfps / tfps)) % len(base)
        if bi not in bl:
            bl[bi] = landmarks(base[bi])
        pt = landmarks(f)
        if pt is not None and prev is not None and smooth > 0:
            pt = smooth * prev + (1 - smooth) * pt   # EMA on the lip points (causal, works per sentence)
        prev = pt if pt is not None else prev
        cv2.imwrite(str(tmp / f"{i:05d}.png"), transfer(base[bi], f, thick, bl[bi], pt))
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(tfps), "-i", str(tmp / "%05d.png"),
                    "-i", talk_audio if (talk_audio := (sys.argv[7] if len(sys.argv) > 7 else "")) else sys.argv[3],
                    "-map", "0:v", "-map", "1:a?", "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", "-shortest", out], check=True)
