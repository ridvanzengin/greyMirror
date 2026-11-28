"""Compare Kokoro and Piper: time-to-first-audio, real-time factor, memory.
Usage: .venv/bin/python bench.py"""
import os
import time
import wave

import numpy as np
import psutil
import soundfile as sf

OUT = os.path.join(os.path.dirname(__file__), "out")
os.makedirs(OUT, exist_ok=True)
proc = psutil.Process()

TEXT = [
    "Oh, that's a great question.",
    "Honestly, a good onboarding flow should feel like a helpful friend, not a test.",
    "Get people to their first small win quickly, and then let them explore at their own pace.",
]


def report(name, first, total, audio_s):
    print(f"{name:<28} first_sentence={first:5.2f}s  total={total:5.2f}s  audio={audio_s:5.2f}s  "
          f"RTF={total/audio_s:5.3f}  rss={proc.memory_info().rss/2**30:.2f}GB")


# ---------------------------------------------------------------- Kokoro
from kokoro import KPipeline  # noqa: E402

for device in ("cpu", "mps"):
    pipe = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M", device=device)
    for voice in ("af_heart", "am_michael"):
        list(pipe("Warm up.", voice=voice))
        t = time.time()
        first, chunks = None, []
        for sent in TEXT:  # sentence-by-sentence, as the real pipeline would do
            for _, _, audio in pipe(sent, voice=voice):
                chunks.append(audio.numpy())
            first = first or time.time() - t
        total = time.time() - t
        wav = np.concatenate(chunks)
        sf.write(f"{OUT}/kokoro_{voice}_{device}.wav", wav, 24000)
        report(f"kokoro {voice} {device}", first, total, len(wav) / 24000)
    del pipe

# ---------------------------------------------------------------- Piper
from piper import PiperVoice  # noqa: E402

for vname in ("en_US-lessac-medium", "en_US-ryan-high"):
    path = os.path.join(os.path.dirname(__file__), "voices", vname + ".onnx")
    voice = PiperVoice.load(path)
    t = time.time()
    first, chunks, sr = None, [], voice.config.sample_rate
    for sent in TEXT:
        for c in voice.synthesize(sent):
            chunks.append(c.audio_float_array)
        first = first or time.time() - t
    total = time.time() - t
    wav = np.concatenate(chunks)
    sf.write(f"{OUT}/piper_{vname}.wav", wav, sr)
    report(f"piper {vname}", first, total, len(wav) / sr)
