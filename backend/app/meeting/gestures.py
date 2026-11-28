"""Speech-timed gestures: decide where in a sentence the avatar nods, raises its eyebrows, tilts or
glances, so movement lands on stressed words instead of following a fixed loop.

Stress is read from the audio alone (no model): local loudness peaks that stand out from the
sentence's median, at least `min_gap_s` apart. Nods and eyebrow raises go on stresses; a tilt or
glance sometimes marks the end of the sentence. Each chosen clip is placed so that its own peak
frame lands on the stress.

Frames here are at the gesture library's frame rate (25 fps).
"""
from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Clip:
    name: str
    frames: int
    peak: int          # frame of the clip's strongest movement


@dataclass(frozen=True)
class PlannedGesture:
    start: int         # first frame of the clip within the sentence
    name: str


EMPHASIS = ("nod_small", "nod", "brow", "brow_nod", "double_nod")
PHRASE_END = ("tilt_left", "tilt_right", "glance_left", "glance_right")


def loudness_db(audio: np.ndarray, sr: int, fps: float) -> np.ndarray:
    """RMS loudness per frame in dB relative to the loudest frame."""
    hop = max(1, int(round(sr / fps)))
    n = max(1, len(audio) // hop)
    frames = audio[: n * hop].astype(np.float64).reshape(n, hop)
    rms = np.sqrt((frames ** 2).mean(axis=1)) + 1e-9
    return 20 * np.log10(rms / rms.max())


def stresses(audio: np.ndarray, sr: int, fps: float = 25, min_rise_db: float = 6.0,
             min_gap_s: float = 1.1) -> list[int]:
    """Frames of stressed syllables: loudness maxima >= min_rise_db above the sentence median."""
    db = loudness_db(audio, sr, fps)
    if len(db) < 5:
        return []
    floor = np.median(db)
    peaks = [i for i in range(2, len(db) - 2)
             if db[i] == db[i - 2:i + 3].max() and db[i] >= floor + min_rise_db]
    chosen: list[int] = []
    for i in sorted(peaks, key=lambda i: -db[i]):  # strongest first, keep them apart
        if all(abs(i - j) >= min_gap_s * fps for j in chosen):
            chosen.append(i)
    return sorted(chosen)


def plan_gestures(audio: np.ndarray, sr: int, clips: dict[str, Clip], total_frames: int,
                  fps: float = 25, seed: int | None = None, max_per_second: float = 0.6,
                  end_gesture_prob: float = 0.35, blocked: set[int] | None = None) -> list[PlannedGesture]:
    """Gestures for one sentence. `total_frames` is the rendered length (speech + tail);
    `blocked` frames (e.g. blinks of the base loop) must not be covered by a clip's first/last frame."""
    rng = random.Random(seed)
    blocked = blocked or set()
    emphasis = [c for c in EMPHASIS if c in clips]
    ends = [c for c in PHRASE_END if c in clips]
    plan: list[PlannedGesture] = []
    taken: list[tuple[int, int]] = []

    def place(name: str, at: int) -> bool:
        clip = clips[name]
        for shift in (0, -1, 1, -2, 2, -3, 3):  # nudge slightly to dodge a blink
            s = at - clip.peak + shift
            e = s + clip.frames
            if s < 0 or e > total_frames:
                continue
            if s in blocked or e - 1 in blocked:
                continue
            if any(s < b and a < e for a, b in taken):
                continue
            taken.append((s, e))
            plan.append(PlannedGesture(s, name))
            return True
        return False

    budget = max(1, int(total_frames / fps * max_per_second))
    last = None
    for f in stresses(audio, sr, fps):
        if len(plan) >= budget or not emphasis:
            break
        name = rng.choice([c for c in emphasis if c != last] or emphasis)
        if place(name, f):
            last = name
    if ends and rng.random() < end_gesture_prob:
        speech = np.nonzero(loudness_db(audio, sr, fps) > -30)[0]
        if len(speech):  # peak near the last word
            place(rng.choice(ends), int(speech[-1]) - int(0.2 * fps))
    return sorted(plan, key=lambda g: g.start)
