import numpy as np

from app.meeting.gestures import Clip, plan_gestures, stresses

SR = 16000
CLIPS = {name: Clip(name, frames=17, peak=8) for name in
         ("nod_small", "nod", "brow", "brow_nod", "double_nod", "tilt_left", "tilt_right", "glance_left")}


def speech(syllables: list[tuple[float, float]], seconds: float = 4.0) -> np.ndarray:
    """Quiet speech-like noise with louder bursts (start s, loudness) to act as stressed syllables."""
    rng = np.random.default_rng(0)
    x = rng.standard_normal(int(SR * seconds)) * 0.02
    for t, amp in syllables:
        i = int(t * SR)
        x[i:i + int(0.12 * SR)] *= amp
    return x.astype(np.float32)


def test_stresses_found_at_loud_syllables():
    s = stresses(speech([(0.8, 8), (2.2, 10), (3.5, 6)]), SR)
    assert len(s) == 3
    for f, t in zip(s, (0.8, 2.2, 3.5)):
        assert t <= f / 25 <= t + 0.12  # within the 120 ms burst


def test_close_stresses_keep_the_stronger_one():
    s = stresses(speech([(1.0, 6), (1.4, 10)]), SR)
    assert len(s) == 1 and abs(s[0] / 25 - 1.45) < 0.1


def test_flat_audio_has_no_stresses():
    assert stresses(speech([]), SR) == []


def test_clip_peaks_land_on_stresses():
    audio = speech([(0.8, 8), (2.4, 10)])
    plan = plan_gestures(audio, SR, CLIPS, total_frames=100, seed=1, end_gesture_prob=0)
    peaks = sorted(g.start + CLIPS[g.name].peak for g in plan)
    assert len(plan) == 2
    for p, t in zip(peaks, (0.8, 2.4)):
        assert abs(p / 25 - t) <= 0.12


def test_clips_never_overlap_or_leave_the_sentence():
    audio = speech([(t, 9) for t in np.arange(0.3, 3.9, 0.5)])
    plan = plan_gestures(audio, SR, CLIPS, total_frames=100, seed=3, max_per_second=5)
    spans = sorted((g.start, g.start + CLIPS[g.name].frames) for g in plan)
    assert all(a[1] <= b[0] for a, b in zip(spans, spans[1:]))
    assert spans[0][0] >= 0 and spans[-1][1] <= 100


def test_blink_frames_are_avoided_at_clip_edges():
    audio = speech([(1.0, 9)])
    natural = plan_gestures(audio, SR, CLIPS, total_frames=100, seed=1, end_gesture_prob=0)[0]
    blocked = {natural.start}
    moved = plan_gestures(audio, SR, CLIPS, total_frames=100, seed=1, end_gesture_prob=0, blocked=blocked)[0]
    assert moved.start != natural.start and abs(moved.start - natural.start) <= 3


def test_same_gesture_is_not_repeated_back_to_back():
    audio = speech([(t, 9) for t in (0.5, 1.7, 2.9)])
    names = [g.name for g in plan_gestures(audio, SR, CLIPS, total_frames=100, seed=7, end_gesture_prob=0)]
    assert all(a != b for a, b in zip(names, names[1:]))
