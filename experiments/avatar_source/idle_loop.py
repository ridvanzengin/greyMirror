"""Turn a still portrait into a seamless idle-loop video (subtle head sway, breathing, blinks).

Uses LivePortrait's MIT-licensed models, driven procedurally (no driving video), with
MediaPipe (Apache 2.0) for face detection instead of InsightFace (non-commercial weights).

Run from vendor/LivePortrait:
  .venv/bin/python ../../experiments/avatar_source/idle_loop.py \
      --image ../../experiments/avatar_source/out/portrait_42_seed_42.png --seconds 10
"""
import argparse
import math
import os
import subprocess
import sys
import time

import cv2
import numpy as np
import torch

sys.path.insert(0, os.getcwd())
import mediapipe as mp  # noqa: E402
from mediapipe.tasks.python import BaseOptions, vision  # noqa: E402

from src.config.inference_config import InferenceConfig  # noqa: E402
from src.live_portrait_wrapper import LivePortraitWrapper  # noqa: E402
from src.utils.camera import get_rotation_matrix  # noqa: E402
from src.utils.crop import crop_image, paste_back, prepare_paste_back  # noqa: E402
from src.utils.human_landmark_runner import LandmarkRunner  # noqa: E402
from src.utils.retargeting_utils import calc_eye_close_ratio  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--image", required=True)
p.add_argument("--seconds", type=float, default=10.0, help="loop length")
p.add_argument("--fps", type=int, default=25)
p.add_argument("--sway", type=float, default=1.0, help="head-motion amplitude multiplier")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--out", default=None)
args = p.parse_args()
out_path = args.out or os.path.splitext(args.image)[0] + "_idle.mp4"
rng = np.random.default_rng(args.seed)

img_rgb = cv2.cvtColor(cv2.imread(args.image), cv2.COLOR_BGR2RGB)
H, W = img_rgb.shape[:2]

# ---------------------------------------------------------------- face points (MediaPipe)
landmarker = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="pretrained_weights/face_landmarker.task"), num_faces=1))
res = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb))
assert res.face_landmarks, "no face found"
mpl = np.array([[q.x * W, q.y * H] for q in res.face_landmarks[0]], dtype=np.float32)
# 5 points in InsightFace order: eye(img-left), eye(img-right), nose, mouth(img-left), mouth(img-right)
pt5 = np.stack([(mpl[33] + mpl[133]) / 2, (mpl[362] + mpl[263]) / 2, mpl[1], mpl[61], mpl[291]])

# LivePortrait's own landmark model (MIT) refines to 203 points
lmk_runner = LandmarkRunner(ckpt_path="pretrained_weights/liveportrait/landmark.onnx", onnx_provider="cpu")
lmk203 = lmk_runner.run(img_rgb, pt5)

cfg = InferenceConfig()
crop = crop_image(img_rgb, lmk203, dsize=512, scale=2.3, vy_ratio=-0.125, flag_do_rot=True)
crop256 = cv2.resize(crop["img_crop"], (256, 256), interpolation=cv2.INTER_AREA)
mask_ori = prepare_paste_back(cfg.mask_crop, crop["M_c2o"], dsize=(W, H))

# ---------------------------------------------------------------- source keypoints
lp = LivePortraitWrapper(inference_cfg=cfg)
dev = lp.device
x_in = lp.prepare_source(crop256)
info = lp.get_kp_info(x_in)
f_s = lp.extract_feature_3d(x_in)
x_s = lp.transform_keypoint(info)
c_s_eyes = calc_eye_close_ratio(lmk203[None])  # 1x2
eye_open = float(c_s_eyes.mean())
print(f"device={dev} source pose pitch={info['pitch'].item():.1f} yaw={info['yaw'].item():.1f} "
      f"roll={info['roll'].item():.1f} eye_open_ratio={eye_open:.3f}")


def eyes_delta(ratio):
    comb = torch.tensor(np.concatenate([c_s_eyes, [[ratio]]], axis=1), dtype=torch.float32, device=dev)
    return lp.retarget_eye(x_s, comb)


delta_open = eyes_delta(eye_open)

# ---------------------------------------------------------------- procedural motion (periodic over the loop)
N = int(args.seconds * args.fps)
T = np.arange(N) / N  # 0..1 over the loop, so every term below is seamless


def wave(t, *terms):
    return sum(a * math.sin(2 * math.pi * k * t + ph) for a, k, ph in terms)


ph = rng.uniform(0, 2 * math.pi, 12)
s = args.sway
yaw = [wave(t, (1.6 * s, 1, ph[0]), (0.6 * s, 3, ph[1]), (0.25 * s, 7, ph[2])) for t in T]
pitch = [wave(t, (1.0 * s, 2, ph[3]), (0.4 * s, 5, ph[4])) for t in T]
roll = [wave(t, (0.7 * s, 1, ph[5]), (0.3 * s, 4, ph[6])) for t in T]
breath = [wave(t, (0.004, round(args.seconds / 4), ph[7])) for t in T]  # ~4 s breathing cycle

# blinks: irregular, ~every 2.5–5 s, 0.2 s long, cosine-shaped
blink = np.zeros(N)
t_b = rng.uniform(0.6, 1.5)
while t_b < args.seconds - 0.4:
    c, half = t_b * args.fps, 0.1 * args.fps
    for i in range(N):
        d = abs(i - c)
        if d < half:
            blink[i] = max(blink[i], 0.5 * (1 + math.cos(math.pi * d / half)))
    t_b += rng.uniform(2.5, 5.0)

print("blink peak frames:", [i for i in range(1, N - 1) if blink[i] == 1.0 or (blink[i] > 0.9 and blink[i] >= blink[i-1] and blink[i] >= blink[i+1])])
if os.environ.get("EYE_TEST"):
    with torch.no_grad():
        tiles = []
        for r in [eye_open, 0.25, 0.1, 0.0, -0.1]:
            x_d = lp.stitching(x_s, x_s + eyes_delta(r) - delta_open)
            o = lp.parse_output(lp.warp_decode(f_s, x_s, x_d)["out"])[0]
            tiles.append(o[150:330, 100:420])
            print(f"eye ratio {r:.2f}: |delta|={float((eyes_delta(r) - delta_open).abs().max()):.4f}")
        cv2.imwrite(os.path.join(os.path.dirname(out_path), "eye_test.png"), cv2.cvtColor(np.hstack(tiles), cv2.COLOR_RGB2BGR))
    sys.exit()
# ---------------------------------------------------------------- render
x_c_s, exp_s, t_s, sc_s = info["kp"], info["exp"], info["t"].clone(), info["scale"]
t_s[..., 2] = 0
frames = []
t0 = time.time()
with torch.no_grad():
    for i in range(N):
        R = get_rotation_matrix(info["pitch"] + pitch[i], info["yaw"] + yaw[i], info["roll"] + roll[i])
        x_d = sc_s * (1 + breath[i]) * (x_c_s @ R + exp_s) + t_s
        x_d = x_d + (eyes_delta(eye_open * (1 - blink[i])) - delta_open)
        x_d = lp.stitching(x_s, x_d)
        out = lp.warp_decode(f_s, x_s, x_d)["out"]
        crop_out = lp.parse_output(out)[0]
        frames.append(paste_back(crop_out, crop["M_c2o"], img_rgb, mask_ori))
dt = time.time() - t0
print(f"rendered {N} frames in {dt:.1f}s ({N/dt:.1f} fps)")

raw = out_path + ".raw.mp4"
vw = cv2.VideoWriter(raw, cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (W, H))
for f in frames:
    vw.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
vw.release()
subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", raw, "-c:v", "libx264", "-pix_fmt", "yuv420p",
                "-crf", "16", out_path], check=True)
os.remove(raw)
print(f"[out] {os.path.abspath(out_path)}")
