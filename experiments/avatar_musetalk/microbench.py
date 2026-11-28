"""Per-component speed of MuseTalk's UNet and VAE decoder on MPS under different settings.
Run from vendor/MuseTalk."""
import os
import sys
import time

import torch

sys.path.insert(0, os.getcwd())
from diffusers import AutoencoderKL, AutoencoderTiny  # noqa: E402
from musetalk.utils.utils import load_all_model  # noqa: E402

dev = torch.device("mps")
B = 8


def bench(name, fn, n=6):
    fn(); torch.mps.synchronize()
    t = time.time()
    for _ in range(n):
        fn()
    torch.mps.synchronize()
    ms = (time.time() - t) / n / B * 1000
    print(f"{name:<40} {ms:6.1f} ms/frame  ({1000/ms:5.1f} fps)")


vae_k, unet, pe = load_all_model(unet_model_path="models/musetalkV15/unet.pth",
                                 unet_config="models/musetalkV15/musetalk.json", device=dev)
del vae_k
with torch.no_grad():
    for dtype in (torch.float16, torch.float32):
        for cl in (False, True):
            m = unet.model.to(dev, dtype)
            m = m.to(memory_format=torch.channels_last if cl else torch.contiguous_format)
            lat = torch.randn(B, 8, 32, 32, device=dev, dtype=dtype)
            aud = torch.randn(B, 50, 384, device=dev, dtype=dtype)
            ts = torch.tensor([0], device=dev)
            bench(f"unet {dtype} channels_last={cl}", lambda: m(lat, ts, encoder_hidden_states=aud).sample)

    for dtype in (torch.float16, torch.float32):
        for cl in (False, True):
            vae = AutoencoderKL.from_pretrained("models/sd-vae").to(dev, dtype)
            if cl:
                vae = vae.to(memory_format=torch.channels_last)
            z = torch.randn(B, 4, 32, 32, device=dev, dtype=dtype)
            bench(f"sd-vae decode {dtype} channels_last={cl}", lambda: vae.decode(z).sample)
            del vae

    for dtype in (torch.float16, torch.float32):
        taesd = AutoencoderTiny.from_pretrained("madebyollin/taesd").to(dev, dtype)
        z = torch.randn(B, 4, 32, 32, device=dev, dtype=dtype)
        bench(f"taesd decode {dtype}", lambda: taesd.decode(z).sample)
