import numpy as np

from app.meeting.listener import WINDOW, ListenerConfig, VoiceListener, is_meaningful


def windows(pattern: str) -> np.ndarray:
    """'s' = a speech window, '.' = a silent window; speech windows carry 1.0, silence 0.0."""
    return np.concatenate([np.full(WINDOW, 1.0 if c == "s" else 0.0, np.float32) for c in pattern])


def vad(w: np.ndarray) -> float:
    return float(w.mean())


CFG = ListenerConfig(min_speech_ms=64, end_silence_ms=96, pre_roll_ms=64, barge_in_ms=128)


def kinds(events):
    return [e.kind for e in events]


def test_utterance_start_and_end_with_pre_roll():
    lis = VoiceListener(vad, CFG)
    ev = lis.feed(windows("..ss"))
    assert kinds(ev) == ["speech_start"]
    ev = lis.feed(windows("ss..."))
    assert kinds(ev) == ["speech_end"]
    # pre-roll (2 windows incl. the first speech window) + rest of speech + trailing silence
    assert len(ev[0].audio) == WINDOW * (2 + 2 + 3)


def test_short_blips_are_ignored():
    lis = VoiceListener(vad, CFG)
    assert lis.feed(windows("s.s.s.s.")) == []


def test_brief_pause_does_not_end_the_utterance():
    lis = VoiceListener(vad, CFG)
    ev = lis.feed(windows("ss..ss..."))
    assert kinds(ev) == ["speech_start", "speech_end"]


def test_barge_in_while_character_talks():
    lis = VoiceListener(vad, CFG)
    ev = lis.feed(windows("ssssss..."), character_busy=True)
    assert kinds(ev) == ["speech_start", "barge_in", "speech_end"]


def test_short_speech_during_character_is_discarded_as_echo():
    lis = VoiceListener(vad, CFG)
    ev = lis.feed(windows("ss..."), character_busy=True)
    assert kinds(ev) == ["speech_start", "discarded"]


def test_busy_threshold_is_stricter():
    lis = VoiceListener(lambda w: 0.6, CFG)  # above threshold 0.5, below busy threshold 0.75
    assert lis.feed(windows("ssss"), character_busy=True) == []
    assert kinds(lis.feed(windows("ssss"))) == ["speech_start"]


def test_feed_handles_odd_chunk_sizes():
    lis = VoiceListener(vad, CFG)
    audio = windows("..sss....")
    events = []
    for i in range(0, len(audio), 300):
        events += lis.feed(audio[i:i + 300])
    assert kinds(events) == ["speech_start", "speech_end"]


def test_whisper_noise_is_not_meaningful():
    assert not is_meaningful("[BLANK_AUDIO]")
    assert not is_meaningful(" (music) ")
    assert not is_meaningful("you")
    assert is_meaningful("What do you think about onboarding?")
