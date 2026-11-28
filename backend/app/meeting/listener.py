"""Turn detection for microphone input: decides when the user starts and stops talking.

Audio arrives as 16 kHz mono chunks. A voice-activity model scores each 32 ms window; the
listener turns those scores into events:

  speech_start   the user has been talking for `min_speech_ms`
  barge_in       the user kept talking for `barge_in_ms` while the character was speaking
  speech_end     `end_silence_ms` of silence after speech; carries the utterance audio
  discarded      speech that started while the character talked but never became a barge-in
                 (usually the character's own voice leaking into the mic)

Pure logic: the VAD is injected, so this is testable without models or audio devices.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

SR = 16000
WINDOW = 512  # Silero VAD's window at 16 kHz (32 ms)
WINDOW_MS = WINDOW * 1000 / SR


@dataclass
class ListenerConfig:
    threshold: float = 0.5               # speech probability to count a window as speech
    busy_threshold: float = 0.75         # stricter while the character is talking (echo guard)
    min_speech_ms: int = 200             # this much speech before we say the user started
    end_silence_ms: int = 600            # this much silence ends the utterance
    pre_roll_ms: int = 300               # audio kept from before the detected start
    barge_in_ms: int = 400               # sustained speech that interrupts the character
    max_utterance_s: float = 30.0


@dataclass
class ListenerEvent:
    kind: str                            # speech_start | barge_in | speech_end | discarded
    audio: np.ndarray | None = None      # utterance samples for speech_end


class VoiceListener:
    def __init__(self, vad: Callable[[np.ndarray], float], cfg: ListenerConfig | None = None):
        self.vad, self.cfg = vad, cfg or ListenerConfig()
        self._pending = np.zeros(0, np.float32)
        self._pre = deque(maxlen=max(1, int(self.cfg.pre_roll_ms / WINDOW_MS)))
        self._speech: list[np.ndarray] = []
        self._in_speech = False      # inside an utterance (after speech_start)
        self._voiced_ms = 0.0        # consecutive voiced time while not yet started
        self._silence_ms = 0.0
        self._talk_ms = 0.0          # voiced time inside the utterance
        self._started_while_busy = False
        self._barged = False

    def reset(self) -> None:
        self.__init__(self.vad, self.cfg)

    def feed(self, samples: np.ndarray, character_busy: bool = False) -> list[ListenerEvent]:
        """Feed float32 samples at 16 kHz. `character_busy` = the character is currently audible."""
        self._pending = np.concatenate([self._pending, samples.astype(np.float32)])
        events: list[ListenerEvent] = []
        while len(self._pending) >= WINDOW:
            window, self._pending = self._pending[:WINDOW], self._pending[WINDOW:]
            events += self._window(window, character_busy)
        return events

    def _window(self, w: np.ndarray, busy: bool) -> list[ListenerEvent]:
        cfg = self.cfg
        voiced = self.vad(w) >= (cfg.busy_threshold if busy else cfg.threshold)
        out: list[ListenerEvent] = []
        if not self._in_speech:
            self._pre.append(w)
            self._voiced_ms = self._voiced_ms + WINDOW_MS if voiced else 0.0
            if self._voiced_ms >= cfg.min_speech_ms:
                self._in_speech, self._silence_ms, self._talk_ms = True, 0.0, self._voiced_ms
                self._speech = list(self._pre)
                self._started_while_busy, self._barged = busy, False
                out.append(ListenerEvent("speech_start"))
            return out

        self._speech.append(w)
        if voiced:
            self._silence_ms = 0.0
            self._talk_ms += WINDOW_MS
        else:
            self._silence_ms += WINDOW_MS
        if self._started_while_busy and not self._barged and self._talk_ms >= cfg.barge_in_ms:
            self._barged = True
            out.append(ListenerEvent("barge_in"))
        too_long = len(self._speech) * WINDOW_MS >= cfg.max_utterance_s * 1000
        if self._silence_ms >= cfg.end_silence_ms or too_long:
            audio = np.concatenate(self._speech)
            if self._started_while_busy and not self._barged:
                out.append(ListenerEvent("discarded"))
            else:
                out.append(ListenerEvent("speech_end", audio))
            self._in_speech, self._voiced_ms, self._speech = False, 0.0, []
            self._pre.clear()
        return out


def silero_vad() -> Callable[[np.ndarray], float]:
    """Silero VAD (MIT), ~0.5 ms per 32 ms window on CPU. Stateful: one instance per stream."""
    import torch
    from silero_vad import load_silero_vad

    model = load_silero_vad()

    def prob(w: np.ndarray) -> float:
        with torch.no_grad():
            return float(model(torch.from_numpy(w), SR).item())
    return prob


# Whisper invents text for silence and noise; never treat these as something the user said.
_NOISE = {"", "you", "thank you.", "thanks for watching!", "bye.", "."}


def is_meaningful(text: str) -> bool:
    t = text.strip()
    if t.startswith(("[", "(")) and t.endswith(("]", ")")):  # [BLANK_AUDIO], (music), ...
        return False
    return t.lower() not in _NOISE
