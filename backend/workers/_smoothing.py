"""Temporal smoothing for avatar preparation (numpy only, shared by workers and tests).

Face boxes and blend masks are detected independently on every base frame, so detector noise
makes the generated mouth patch jitter even when the head is still. Smoothing them over time
removes that shake. The bank is split into segments: the talking loop first (smoothed as a loop),
then gesture clips (smoothed along the clip, with their first/last frames pinned to the loop's
pose, because clips start and end at that pose and are spliced into it).
"""
from __future__ import annotations

import numpy as np

Segment = tuple[int, int, bool]  # (start, length, is_loop)


def _gauss(sigma: float) -> np.ndarray:
    r = max(1, int(round(3 * sigma)))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    return k / k.sum()


def _smooth(x: np.ndarray, sigma: float, loop: bool) -> np.ndarray:
    """Gaussian smoothing along axis 0 (circular for loops, edge-padded otherwise)."""
    k = _gauss(sigma)
    r = len(k) // 2
    padded = np.concatenate([x[-r:], x, x[:r]]) if loop and len(x) > r else np.pad(x, ((r, r), (0, 0)), mode="edge")
    return np.stack([np.convolve(padded[:, j], k, mode="valid") for j in range(x.shape[1])], axis=1)


def smooth_boxes(coords, segments: list[Segment], sigma: float = 2.0, pin: int = 4) -> list[list[int]]:
    """Smoothed (x1, y1, x2, y2) boxes. The first segment must be the loop the clips return to."""
    c = np.asarray(coords, dtype=np.float64)
    out = c.copy()
    ref = None
    for start, length, loop in segments:
        seg = _smooth(c[start:start + length], sigma, loop)
        if ref is None:
            ref = np.median(seg, axis=0)  # the loop's resting pose
        elif pin > 0:
            i = np.arange(length)
            edge = np.minimum(i, length - 1 - i)
            w = np.clip(1 - edge / pin, 0, 1)[:, None]  # 1 at the clip's ends, 0 from `pin` frames in
            seg = w * ref + (1 - w) * seg
        out[start:start + length] = seg
    return [[int(round(v)) for v in row] for row in out]


def smooth_masks(masks: list[np.ndarray], segments: list[Segment], radius: int = 2) -> list[np.ndarray]:
    """Average each blend mask with its neighbours in the same segment (resized to its own size)."""
    import cv2

    out = list(masks)
    for start, length, loop in segments:
        for i in range(length):
            m = masks[start + i]
            h, w = m.shape[:2]
            acc = np.zeros(m.shape, np.float32)
            n = 0
            for d in range(-radius, radius + 1):
                j = i + d
                if loop:
                    j %= length
                elif not 0 <= j < length:
                    continue
                nb = masks[start + j]
                acc += (cv2.resize(nb, (w, h), interpolation=cv2.INTER_LINEAR) if nb.shape[:2] != (h, w) else nb)
                n += 1
            out[start + i] = (acc / n).astype(m.dtype)
    return out
