"""MuseTalk 1.5 feasibility benchmark on Apple Silicon (MPS).

Mirrors scripts/realtime_inference.py from MuseTalk but:
  * runs on MPS (fp16) instead of CUDA,
  * replaces DWPose/mmpose landmarks with the `face-alignment` package (68 pts),
  * times each stage of the hot path (whisper, UNet, VAE decode, CPU blend).

Run from the MuseTalk checkout so its relative model paths resolve:
  cd vendor/MuseTalk && .venv/bin/python ../../experiments/avatar_musetalk/bench.py \
      --video data/video/sun.mp4 --audio data/audio/eng.wav --seconds 10
"""
import argparse
import os
import subprocess
import sys
import time

import cv2
import numpy as np
import psutil
import torch

sys.path.insert(0, os.getcwd())
from transformers import WhisperModel  # noqa: E402

from musetalk.utils.audio_processor import AudioProcessor  # noqa: E402
from musetalk.utils.blending import get_image_blending, get_image_prepare_material  # noqa: E402
from musetalk.utils.face_parsing import FaceParsing  # noqa: E402
from musetalk.utils.utils import load_all_model  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--video", required=True)
p.add_argument("--audio", required=True)
p.add_argument("--seconds", type=float, default=10.0, help="audio length to synthesize")
p.add_argument("--max_frames", type=int, default=100, help="avatar loop frames to prepare")
p.add_argument("--batch_sizes", default="4,8,16")
p.add_argument("--extra_margin", type=int, default=10)
p.add_argument("--out", default="../../experiments/avatar_musetalk/out")
p.add_argument("--decoder", default="sd-vae", choices=["sd-vae", "taesd"])
p.add_argument("--skip_sweep", action="store_true")
p.add_argument("--unet", default="torch", choices=["torch", "coreml"])
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)

dev = torch.device("mps")
dtype = torch.float16
proc = psutil.Process()


def sync():
    torch.mps.synchronize()


def mem(tag):
    print(f"[mem] {tag}: rss={proc.memory_info().rss/2**30:.2f} GB "
          f"mps_driver={torch.mps.driver_allocated_memory()/2**30:.2f} GB")


# ---------------------------------------------------------------- load models
t = time.time()
vae, unet, pe = load_all_model(
    unet_model_path="models/musetalkV15/unet.pth",
    unet_config="models/musetalkV15/musetalk.json",
    device=dev,
)
vae.vae = vae.vae.half().to(dev)
unet.model = unet.model.half().to(dev)
pe = pe.half().to(dev)
audio_processor = AudioProcessor(feature_extractor_path="models/whisper")
whisper = WhisperModel.from_pretrained("models/whisper").to(dev, dtype).eval()
if args.decoder == "taesd":
    from diffusers import AutoencoderTiny
    taesd = AutoencoderTiny.from_pretrained("madebyollin/taesd").to(dev, dtype).eval()

    def _decode(latents):
        # TAESD takes SD-scaled latents directly and returns [-1, 1]
        img = taesd.decode(latents.to(dtype)).sample
        img = (img / 2 + 0.5).clamp(0, 1).cpu().permute(0, 2, 3, 1).float().numpy()
        return (img * 255).round().astype("uint8")[..., ::-1]
    vae.decode_latents = _decode
if args.unet == "coreml":
    import coremltools as ct
    _ml = ct.models.MLModel("models/musetalkV15/unet_b4.mlpackage", compute_units=ct.ComputeUnit.ALL)

    def unet_fn(lat, aud, ts):
        outs = []
        for j in range(0, lat.shape[0], 4):  # model is traced at batch 4
            l, a = lat[j:j + 4], aud[j:j + 4]
            n = l.shape[0]
            if n < 4:
                l = torch.cat([l, l[-1:].expand(4 - n, -1, -1, -1)])
                a = torch.cat([a, a[-1:].expand(4 - n, -1, -1)])
            o = _ml.predict({"latents": l.float().cpu().numpy(), "audio": a.float().cpu().numpy()})["out"]
            outs.append(torch.from_numpy(o[:n]))
        return torch.cat(outs).to(dev, dtype)
else:
    def unet_fn(lat, aud, ts):
        return unet.model(lat, ts, encoder_hidden_states=aud).sample
fp = FaceParsing(left_cheek_width=90, right_cheek_width=90)
print(f"[time] model load: {time.time()-t:.1f}s")
mem("after load")

# ---------------------------------------------------------------- prepare avatar (offline step)
import face_alignment  # noqa: E402

t = time.time()
cap = cv2.VideoCapture(args.video)
frames = []
while len(frames) < args.max_frames:
    ok, f = cap.read()
    if not ok:
        break
    frames.append(f)
fa = face_alignment.FaceAlignment(face_alignment.LandmarksType.TWO_D, device="mps", flip_input=False)
coords = []
for f in frames:
    lm = fa.get_landmarks_from_image(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))[0].astype(np.int32)
    # MuseTalk's bbox rule (preprocessing.py), using 68-pt face landmarks.
    half_face_y = lm[29][1]
    half_face_dist = lm[:, 1].max() - half_face_y
    y1 = max(0, half_face_y - half_face_dist)
    x1, x2, y2 = lm[:, 0].min(), lm[:, 0].max(), lm[:, 1].max()
    y2 = min(y2 + args.extra_margin, f.shape[0])
    coords.append([int(x1), int(y1), int(x2), int(y2)])
del fa
latents = []
for f, (x1, y1, x2, y2) in zip(frames, coords):
    crop = cv2.resize(f[y1:y2, x1:x2], (256, 256), interpolation=cv2.INTER_LANCZOS4)
    latents.append(vae.get_latents_for_unet(crop))
# ping-pong loop, same as upstream
frames_c = frames + frames[::-1]
coords_c = coords + coords[::-1]
latents_c = latents + latents[::-1]
masks, mask_boxes = [], []
for f, box in zip(frames_c, coords_c):
    m, cb = get_image_prepare_material(f, box, fp=fp, mode="jaw")
    masks.append(m)
    mask_boxes.append(cb)
print(f"[time] avatar preparation ({len(frames)} frames): {time.time()-t:.1f}s")
mem("after prep")

# ---------------------------------------------------------------- audio clip
clip = os.path.join(args.out, "clip.wav")
subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", args.audio, "-t", str(args.seconds),
                "-ar", "16000", "-ac", "1", clip], check=True)


@torch.no_grad()
def run(batch_size, save=False):
    timings = {"whisper": 0.0, "unet": 0.0, "vae": 0.0, "blend": 0.0}
    t0 = time.time()
    feats, length = audio_processor.get_audio_feature(clip, weight_dtype=dtype)
    chunks = audio_processor.get_whisper_chunk(feats, dev, dtype, whisper, length, fps=25,
                                               audio_padding_length_left=2, audio_padding_length_right=2)
    sync()
    timings["whisper"] = time.time() - t0
    n = len(chunks)
    out_frames = []
    ts = torch.tensor([0], device=dev)
    first_frame_latency = None
    for i in range(0, n, batch_size):
        wb = chunks[i:i + batch_size]
        lb = torch.cat([latents_c[(i + k) % len(latents_c)] for k in range(len(wb))], 0)
        t1 = time.time()
        a = pe(wb.to(dev))
        pred = unet_fn(lb.to(dev, dtype), a, ts)
        sync()
        t2 = time.time()
        recon = vae.decode_latents(pred)  # includes .cpu() so it syncs
        t3 = time.time()
        timings["unet"] += t2 - t1
        timings["vae"] += t3 - t2
        for k, rf in enumerate(recon):
            idx = i + k
            x1, y1, x2, y2 = coords_c[idx % len(coords_c)]
            rf = cv2.resize(rf.astype(np.uint8), (x2 - x1, y2 - y1))
            frame = get_image_blending(frames_c[idx % len(frames_c)].copy(), rf, [x1, y1, x2, y2],
                                       masks[idx % len(masks)], mask_boxes[idx % len(mask_boxes)])
            if save:
                out_frames.append(frame)
        timings["blend"] += time.time() - t3
        if first_frame_latency is None:
            first_frame_latency = time.time() - t0
    total = time.time() - t0
    fps = n / total
    print(f"[bench] batch={batch_size:>2} frames={n} total={total:.2f}s -> {fps:.1f} fps "
          f"(realtime factor {fps/25:.2f}x) first_batch_ready={first_frame_latency:.2f}s | "
          + " ".join(f"{k}={v:.2f}s" for k, v in timings.items()))
    return out_frames


run(4)  # warmup (MPS kernel compilation)
for bs in ([] if args.skip_sweep else [int(b) for b in args.batch_sizes.split(",")]):
    run(bs)
mem("after inference")

frames_out = run(8, save=True)
h, w = frames_out[0].shape[:2]
raw = os.path.join(args.out, "raw.mp4")
vw = cv2.VideoWriter(raw, cv2.VideoWriter_fourcc(*"mp4v"), 25, (w, h))
for f in frames_out:
    vw.write(f)
vw.release()
final = os.path.join(args.out, f"musetalk_{args.unet}_{args.decoder}.mp4")
subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", raw, "-i", clip, "-c:v", "libx264",
                "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", final], check=True)
print(f"[out] {os.path.abspath(final)}")
