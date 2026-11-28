"""End-to-end smoke test of the engines without the web app:
optional audio file -> STT -> LLM (streamed, split into sentences) -> TTS -> WAV file.

  uv run python -m app.smoke "What makes a good onboarding flow?"
  uv run python -m app.smoke --audio question.wav
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import time

import numpy as np
import soundfile as sf

from .config import load_config
from .engines.base import AudioClip, ChatMessage
from .engines.registry import build_engines
from .text import SentenceSplitter, clean_for_speech

SYSTEM = ("You are Maya, a warm, witty product designer on a video call. Speak casually in "
          "1-3 short sentences. No lists, markdown or emojis.")


async def main(args) -> None:
    engines = build_engines(load_config())
    await engines.start()
    try:
        for s in await engines.statuses():
            print(f"  {'OK ' if s.ready else 'ERR'} {s.name}: {s.detail}")
        if engines.errors:
            return
        t0 = time.perf_counter()
        if args.audio:
            data, sr = sf.read(args.audio, dtype="float32", always_2d=True)
            text = await engines.stt.transcribe(AudioClip(data.mean(axis=1), sr))
            print(f"[stt {time.perf_counter()-t0:.2f}s] {text}")
        else:
            text = args.text
        t1 = time.perf_counter()
        splitter, clips, first_audio = SentenceSplitter(), [], None
        msgs = [ChatMessage("system", SYSTEM), ChatMessage("user", text)]

        async def speak(sentence: str):
            nonlocal first_audio
            clip = await engines.tts.synthesize(clean_for_speech(sentence))
            first_audio = first_audio or time.perf_counter() - t1
            clips.append(clip)
            print(f"[sentence] {sentence}")

        async for frag in engines.llm.stream_chat(msgs):
            for sentence in splitter.feed(frag):
                await speak(sentence)
        if rest := splitter.flush():
            await speak(rest)
        audio = np.concatenate([c.samples for c in clips])
        sf.write(args.out, audio, clips[0].sample_rate)
        print(f"[done] first audio ready {first_audio:.2f}s after the question; "
              f"{len(audio)/clips[0].sample_rate:.1f}s of speech -> {args.out}")
    finally:
        await engines.stop()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("text", nargs="?", default="Hey Maya, what makes a good onboarding flow?")
    p.add_argument("--audio")
    p.add_argument("--out", default="smoke_reply.wav")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    asyncio.run(main(p.parse_args()))
