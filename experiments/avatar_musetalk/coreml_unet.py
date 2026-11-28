"""Convert MuseTalk's UNet to Core ML and time it on CPU+GPU / CPU+ANE / ALL.
Run from vendor/MuseTalk."""
import os
import sys
import time

import coremltools as ct
import numpy as np
import torch

sys.path.insert(0, os.getcwd())
from musetalk.utils.utils import load_all_model  # noqa: E402

B = int(sys.argv[1]) if len(sys.argv) > 1 else 4
OUT = f"models/musetalkV15/unet_b{B}.mlpackage"


class Wrap(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, latents, audio):
        ts = torch.zeros(1, dtype=torch.long)
        return self.m(latents, ts, encoder_hidden_states=audio, return_dict=False)[0]


if not os.path.exists(OUT):
    _, unet, _ = load_all_model(unet_model_path="models/musetalkV15/unet.pth",
                                unet_config="models/musetalkV15/musetalk.json", device="cpu")
    m = Wrap(unet.model.float().eval())
    lat = torch.randn(B, 8, 32, 32)
    aud = torch.randn(B, 50, 384)
    t = time.time()
    with torch.no_grad():
        ref = m(lat, aud)
        traced = torch.jit.trace(m, (lat, aud))
    mlm = ct.convert(traced, inputs=[ct.TensorType("latents", lat.shape), ct.TensorType("audio", aud.shape)],
                     outputs=[ct.TensorType("out")], compute_precision=ct.precision.FLOAT16,
                     minimum_deployment_target=ct.target.macOS14)
    mlm.save(OUT)
    print(f"converted in {time.time()-t:.0f}s")
    np.save(OUT + ".ref.npy", np.stack([lat.numpy().ravel()[:10]]))

lat = np.random.randn(B, 8, 32, 32).astype(np.float32)
aud = np.random.randn(B, 50, 384).astype(np.float32)
for name, cu in [("CPU_AND_GPU", ct.ComputeUnit.CPU_AND_GPU), ("CPU_AND_NE", ct.ComputeUnit.CPU_AND_NE),
                 ("ALL", ct.ComputeUnit.ALL)]:
    t = time.time()
    mlm = ct.models.MLModel(OUT, compute_units=cu)
    load = time.time() - t
    mlm.predict({"latents": lat, "audio": aud})
    t = time.time()
    n = 8
    for _ in range(n):
        mlm.predict({"latents": lat, "audio": aud})
    ms = (time.time() - t) / n / B * 1000
    print(f"coreml {name:<12} load={load:5.1f}s  {ms:6.1f} ms/frame ({1000/ms:5.1f} fps)")

# numeric check vs torch fp32 on cpu
_, unet, _ = load_all_model(unet_model_path="models/musetalkV15/unet.pth",
                            unet_config="models/musetalkV15/musetalk.json", device="cpu")
with torch.no_grad():
    ref = Wrap(unet.model.float().eval())(torch.from_numpy(lat), torch.from_numpy(aud)).numpy()
out = ct.models.MLModel(OUT, compute_units=ct.ComputeUnit.ALL).predict({"latents": lat, "audio": aud})["out"]
print("max abs diff vs torch:", float(np.abs(out - ref).max()), "ref std:", float(ref.std()))
