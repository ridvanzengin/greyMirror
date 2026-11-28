"""Step 1 of the real-time face experiment: where does LivePortrait spend its time per frame?

Times the per-frame networks (warping module incl. its dense-motion part, SPADE generator) on
MPS and CPU, fp16 and fp32, and lists ops that fall back from MPS to the CPU.
Run from vendor/LivePortrait:  .venv/bin/python ../../experiments/realtime_face/profile_liveportrait.py
"""
import os
import sys
import time
import warnings

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import torch  # noqa: E402

sys.path.insert(0, os.getcwd())
from src.config.inference_config import InferenceConfig  # noqa: E402
from src.live_portrait_wrapper import LivePortraitWrapper  # noqa: E402

fallbacks = set()
_orig = warnings.showwarning


def _catch(message, category, filename, lineno, file=None, line=None):
    text = str(message)
    if "fall back" in text.lower() or "not currently supported on the MPS" in text:
        fallbacks.add(text.split("\n")[0][:160])
    else:
        _orig(message, category, filename, lineno, file, line)


warnings.showwarning = _catch
warnings.simplefilter("always")

cfg = InferenceConfig()
lp = LivePortraitWrapper(inference_cfg=cfg)
W, G = lp.warping_module, lp.spade_generator
dm = W.dense_motion_network
N = 8


def bench(name, fn, dev):
    with torch.no_grad():
        fn()
        if dev == "mps":
            torch.mps.synchronize()
        t = time.perf_counter()
        for _ in range(N):
            out = fn()
        if dev == "mps":
            torch.mps.synchronize()
    ms = (time.perf_counter() - t) / N * 1000
    print(f"  {name:<34} {ms:8.1f} ms")
    return out


for dev in ("mps", "cpu"):
    for dtype in ((torch.float16, torch.float32) if dev == "mps" else (torch.float32,)):
        W.to(dev, dtype)
        G.to(dev, dtype)
        f_s = torch.randn(1, 32, 16, 64, 64, device=dev, dtype=dtype)
        kp_s = torch.randn(1, 21, 3, device=dev, dtype=dtype) * 0.3
        kp_d = kp_s + 0.01
        print(f"{dev} {dtype}:")
        fallbacks.clear()
        bench("dense motion (part of warping)", lambda: dm(feature=f_s, kp_driving=kp_d, kp_source=kp_s), dev)
        out = bench("warping module (total)", lambda: W(f_s, kp_driving=kp_d, kp_source=kp_s), dev)
        feat = out["out"]
        bench("spade generator", lambda: G(feature=feat), dev)
        if fallbacks:
            print("  CPU fallbacks:", *sorted(fallbacks), sep="\n    ")
