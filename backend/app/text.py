"""Text helpers between the LLM and TTS: incremental sentence splitting and speech cleanup."""
from __future__ import annotations

import re

_ABBREVIATIONS = {"mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc", "e.g", "i.e", "approx"}
_SENTENCE_END = re.compile(r'([.!?…]+["\')\]]*)(\s+)')
_CLAUSE_BREAK = re.compile(r"([,;:]|\s[—–-])\s+|—")

_EMOJI = re.compile(
    "[\U0001F000-\U0001FAFF\U00002600-\U000027BF\U0001F1E6-\U0001F1FF\U00002300-\U000023FF"
    "\U00002B00-\U00002BFF\uFE0F\u200D]+"
)
_MD_LINK = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_MD_MARKS = re.compile(r"(\*\*|__|\*|_|~~|`+)")
_MD_LINE_PREFIX = re.compile(r"^\s*(#{1,6}\s+|[-*+]\s+|\d+[.)]\s+|>\s*)", re.MULTILINE)


class SentenceSplitter:
    """Feed streamed text fragments; get back complete sentences as soon as they end.

    Short fragments are merged into the next sentence so TTS does not receive "Oh." alone
    unless the reply really is that short. A sentence that grows past `max_chars` without
    ending is cut at its last clause break (comma, dash...) so speech can start sooner. The
    first piece uses a lower limit (`first_max_chars`) because it decides when the character
    starts talking; later pieces stay longer for more natural prosody.
    """

    def __init__(self, min_chars: int = 12, max_chars: int = 80, first_max_chars: int = 40):
        self.min_chars = min_chars
        self.max_chars = max_chars
        self.first_max_chars = first_max_chars
        self._emitted = False
        self._buf = ""

    def feed(self, fragment: str) -> list[str]:
        self._buf += fragment
        out: list[str] = []
        start = 0
        for m in _SENTENCE_END.finditer(self._buf):
            end = m.end(1)
            candidate = self._buf[start:end].strip()
            last_word = re.split(r"\s+", candidate)[-1].rstrip(".").lower() if candidate else ""
            if last_word in _ABBREVIATIONS or len(candidate) < self.min_chars:
                continue
            out.append(candidate)
            start = m.end()
        # Paragraph breaks also end a sentence (lists, line-separated replies).
        rest = self._buf[start:]
        if "\n\n" in rest:
            head, _, tail = rest.rpartition("\n\n")
            if head.strip():
                out.append(head.strip())
            rest = tail
        limit = self.max_chars if (self._emitted or out) else self.first_max_chars
        if len(rest) > limit:
            cut = None
            for m in _CLAUSE_BREAK.finditer(rest):
                if m.end() >= self.min_chars * 2:
                    cut = m
            if cut is not None:
                out.append(rest[:cut.end()].strip())
                rest = rest[cut.end():]
        self._buf = rest
        self._emitted = self._emitted or bool(out)
        return out

    def flush(self) -> str | None:
        rest, self._buf = self._buf.strip(), ""
        return rest or None


def clean_for_speech(text: str) -> str:
    """Strip markdown and emojis that LLMs add and TTS would read aloud or mispronounce."""
    text = _MD_LINK.sub(r"\1", text)
    text = _MD_LINE_PREFIX.sub("", text)
    text = _MD_MARKS.sub("", text)
    text = _EMOJI.sub("", text)
    return re.sub(r"\s+", " ", text).strip()
