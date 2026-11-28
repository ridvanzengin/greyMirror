import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "workers"))
from _smoothing import smooth_boxes  # noqa: E402


def test_detector_noise_on_a_still_loop_is_removed():
    rng = np.random.default_rng(0)
    true = np.array([380, 160, 650, 475], float)
    noisy = true + rng.normal(0, 2.5, (250, 4))
    out = np.array(smooth_boxes(noisy, [(0, 250, True)]), float)
    assert np.abs(np.diff(out, axis=0)).mean() < 0.4 * np.abs(np.diff(noisy, axis=0)).mean()
    assert np.abs(out - true).std() < 1.2  # residual error well below the detector noise (2.5)


def test_real_motion_is_kept():
    t = np.arange(100)
    moving = np.stack([400 + 20 * np.sin(2 * np.pi * t / 50)] * 4, axis=1)  # periodic over the loop
    out = np.array(smooth_boxes(moving, [(0, 100, True)]), float)
    assert np.abs(out - moving).max() < 2.5  # a slow nod survives smoothing


def test_clip_ends_are_pinned_to_the_loop_pose():
    rng = np.random.default_rng(1)
    loop = np.array([380, 160, 650, 475], float) + rng.normal(0, 2, (50, 4))
    clip = np.array([386, 166, 656, 481], float) + rng.normal(0, 2, (20, 4))  # detector offset on the clip
    out = np.array(smooth_boxes(np.vstack([loop, clip]), [(0, 50, True), (50, 20, False)]), float)
    ref = np.median(out[:50], axis=0)
    assert np.abs(out[50] - ref).max() <= 1 and np.abs(out[69] - ref).max() <= 1


def test_segments_are_smoothed_independently():
    a = np.full((30, 4), 100.0)
    b = np.full((30, 4), 200.0)
    out = np.array(smooth_boxes(np.vstack([a, b]), [(0, 30, True), (30, 30, False)], pin=0), float)
    assert out[:30].max() == pytest.approx(100) and out[30:].min() == pytest.approx(200)
