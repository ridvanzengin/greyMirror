"""Turn a still portrait into seamless base loops for an avatar.

  idle      listening / idle: subtle head sway, breathing, blinks, an occasional small nod
  speaking  the same base motion plus talking gestures (emphasis nods, eyebrow raises, a glance
            aside, head tilts) on a fixed schedule (used when no gesture library exists).
  still     the neutral pose, blinks only: the talking base for speech-timed gestures
  listen    idle loop on the still pose (same blinks) with a few small nods / a glance, so idle and
            talking switch seamlessly
  gestures  a library of short clips (nods, eyebrow raises, tilts, glances) that start and end at
            the still pose, plus gestures.json; the backend splices them in at stressed words

Both loops share the base motion (same seed) and have the same length, so the player can
crossfade between them at any frame without a visible jump.

Uses LivePortrait's MIT-licensed models, driven procedurally (no driving video), with
MediaPipe (Apache 2.0) for face detection instead of InsightFace (non-commercial weights).

Run from vendor/LivePortrait:
  .venv/bin/python ../../experiments/avatar_source/make_loops.py \
      --image ../../experiments/avatar_source/out/portrait_42_seed_42.png --out-dir ../../data/avatars/maya
"""
import argparse
import json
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
p.add_argument("--out-dir", required=True)
p.add_argument("--styles", default="idle,still,gestures")
args = p.parse_args()
os.makedirs(args.out_dir, exist_ok=True)
out_path = os.path.join(args.out_dir, "idle.mp4")  # used by EYE_TEST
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
# ---------------------------------------------------------------- gestures
def bump(n_frames: int, centre: float, width: float) -> np.ndarray:
    """Raised-cosine bump (0..1) centred at `centre` seconds, `width` seconds wide."""
    i = np.arange(n_frames) / args.fps
    d = np.abs(i - centre) / (width / 2)
    return np.where(d < 1, 0.5 * (1 + np.cos(np.pi * np.minimum(d, 1))), 0.0)


def gestures(style: str):
    """Extra motion on top of the shared base: pitch/yaw/roll (deg), eyebrow and gaze tracks."""
    g = {k: np.zeros(N) for k in ("pitch", "yaw", "roll", "brow", "gaze_x", "gaze_y")}
    grng = np.random.default_rng(args.seed + (1 if style == "speaking" else 2))
    if style == "idle":
        t = grng.uniform(1.5, 3.0)
        while t < args.seconds - 1.0:  # occasional small listening nod
            g["pitch"] += 1.2 * bump(N, t, 0.7)
            t += grng.uniform(3.0, 4.5)
        return g
    t = grng.uniform(0.4, 0.9)
    while t < args.seconds - 1.0:  # talking gestures, every ~0.9-1.8 s
        kind = grng.choice(["nod", "nod", "brow", "brow_nod", "glance", "tilt"])
        if kind in ("nod", "brow_nod"):
            g["pitch"] += grng.uniform(1.8, 3.0) * bump(N, t, grng.uniform(0.45, 0.7))
        if kind in ("brow", "brow_nod"):
            g["brow"] += grng.uniform(13, 18) * bump(N, t, grng.uniform(0.6, 1.0))
        if kind == "glance":
            side = grng.choice([-1, 1])
            b = bump(N, t + 0.4, 1.1)
            g["gaze_x"] += side * 9 * b
            g["gaze_y"] += 3 * b
            g["yaw"] += side * 1.5 * b
        if kind == "tilt":
            g["roll"] += grng.choice([-1, 1]) * grng.uniform(1.5, 2.5) * bump(N, t + 0.3, 1.2)
        t += grng.uniform(0.9, 1.8)
    # talking people move a little more overall
    g["yaw"] += 0.4 * np.asarray(yaw)
    g["pitch"] += 0.3 * np.asarray(pitch)
    return g


def expression(brow: float, gaze_x: float, gaze_y: float) -> torch.Tensor:
    """Expression offsets on LivePortrait's implicit keypoints (from its gradio retargeting)."""
    d = torch.zeros_like(info["exp"])
    if brow > 0:
        d[0, 1, 1] += brow * 0.001
        d[0, 2, 1] += brow * -0.001
    if gaze_x or gaze_y:
        k = 0.0007 if gaze_x > 0 else 0.001
        d[0, 11, 0] += gaze_x * k
        d[0, 15, 0] += gaze_x * (0.001 if gaze_x > 0 else 0.0007)
        d[0, 11, 1] += gaze_y * -0.001
        d[0, 15, 1] += gaze_y * -0.001
    return d


# ---------------------------------------------------------------- talking base + gesture library
# The still base holds the neutral pose (blinks only). Every gesture clip starts and ends exactly at
# that pose, so the runtime can splice clips into the base at any frame, timed to the speech.
GESTURE_CLIPS = {  # name: (width s, tracks as {track: amplitude}, extra bumps [(offset s, track, amp)])
    "nod_small": (0.5, {"pitch": 1.8}, []),
    "nod": (0.6, {"pitch": 2.8}, []),
    "double_nod": (0.4, {"pitch": 1.6}, [(0.35, "pitch", 1.4)]),
    "brow": (0.8, {"brow": 15}, []),
    "brow_nod": (0.7, {"brow": 14, "pitch": 2.0}, []),
    "tilt_left": (1.0, {"roll": -2.0}, []),
    "tilt_right": (1.0, {"roll": 2.0}, []),
    "glance_left": (1.0, {"gaze_x": -9, "gaze_y": 3, "yaw": -1.5}, []),
    "glance_right": (1.0, {"gaze_x": 9, "gaze_y": 3, "yaw": 1.5}, []),
}
TRACKS = ("pitch", "yaw", "roll", "brow", "gaze_x", "gaze_y")


def still_tracks():
    z = np.zeros(N)
    return {**{k: z.copy() for k in TRACKS}, "base_pitch": z, "base_yaw": z, "base_roll": z, "breath": z, "blink": blink}


def listen_tracks():
    """Idle/listening loop on the still pose: same blinks as the talking base, plus a few small
    nods and one glance that return to the still pose. Idle and talking then share pose and eye
    state at every moment, so switching between them only changes the mouth."""
    tr = still_tracks()
    tr = {k: np.array(v, dtype=float) for k, v in tr.items()}
    lrng = np.random.default_rng(args.seed + 7)
    t = lrng.uniform(1.0, 1.8)
    while t < args.seconds - 1.0:
        if lrng.random() < 0.75:
            tr["pitch"] += lrng.uniform(1.0, 1.6) * bump(N, t, lrng.uniform(0.6, 0.9))
        else:
            side = lrng.choice([-1, 1])
            b = bump(N, t, 1.2)
            tr["gaze_x"] += side * 6 * b
            tr["yaw"] += side * 0.8 * b
        t += lrng.uniform(2.2, 3.5)
    return tr


def gesture_clip(width, amps, extra):
    """Frames from neutral to neutral: a raised-cosine bump per track, padded by one frame each side."""
    peak = width / 2 + 1 / args.fps
    last = max([peak + width / 2] + [peak + o + width / 2 for o, _, _ in extra])
    n = int(round((last + 1 / args.fps) * args.fps)) + 1
    tr = {k: np.zeros(n) for k in TRACKS}
    for k, a in amps.items():
        tr[k] += a * bump(n, peak, width)
    for o, k, a in extra:
        tr[k] += a * bump(n, peak + o, width)
    z = np.zeros(n)
    tr.update(base_pitch=z, base_yaw=z, base_roll=z, breath=z, blink=z)
    return tr, int(round(peak * args.fps))


x_c_s, exp_s, t_s, sc_s = info["kp"], info["exp"], info["t"].clone(), info["scale"]
t_s[..., 2] = 0


def render_tracks(tr, path):
    n = len(tr["pitch"])
    frames = []
    with torch.no_grad():
        for i in range(n):
            R = get_rotation_matrix(info["pitch"] + tr["base_pitch"][i] + tr["pitch"][i],
                                    info["yaw"] + tr["base_yaw"][i] + tr["yaw"][i],
                                    info["roll"] + tr["base_roll"][i] + tr["roll"][i])
            exp = exp_s + expression(tr["brow"][i], tr["gaze_x"][i], tr["gaze_y"][i])
            x_d = sc_s * (1 + tr["breath"][i]) * (x_c_s @ R + exp) + t_s
            x_d = x_d + (eyes_delta(eye_open * (1 - tr["blink"][i])) - delta_open)
            x_d = lp.stitching(x_s, x_d)
            out = lp.warp_decode(f_s, x_s, x_d)["out"]
            frames.append(paste_back(lp.parse_output(out)[0], crop["M_c2o"], img_rgb, mask_ori))
    raw = path + ".raw.mp4"
    vw = cv2.VideoWriter(raw, cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (W, H))
    for f in frames:
        vw.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    vw.release()
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", raw, "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-crf", "16", path], check=True)
    os.remove(raw)
    return path


def render(style: str) -> str:
    t0 = time.time()
    if style == "still":
        path = render_tracks(still_tracks(), os.path.join(args.out_dir, "still.mp4"))
    elif style == "listen":
        path = render_tracks(listen_tracks(), os.path.join(args.out_dir, "listen.mp4"))
    elif style == "gestures":
        gdir = os.path.join(args.out_dir, "gestures")
        os.makedirs(gdir, exist_ok=True)
        meta = {}
        for name, (width, amps, extra) in GESTURE_CLIPS.items():
            tr, peak = gesture_clip(width, amps, extra)
            render_tracks(tr, os.path.join(gdir, f"{name}.mp4"))
            meta[name] = {"file": f"gestures/{name}.mp4", "frames": len(tr["pitch"]), "peak": peak}
        path = os.path.join(args.out_dir, "gestures.json")
        with open(path, "w") as f:
            # blink frames of the still base, so the runtime never starts/ends a clip mid-blink
            json.dump({"fps": args.fps, "clips": meta, "still_blinks": [int(i) for i in np.nonzero(blink > 0)[0]]},
                      f, indent=2)
    else:
        g = gestures(style)
        tr = {**g, "base_pitch": pitch, "base_yaw": yaw, "base_roll": roll, "breath": breath, "blink": blink}
        path = render_tracks(tr, os.path.join(args.out_dir, f"{style}.mp4"))
    print(f"{style}: rendered in {time.time() - t0:.1f}s")
    return path


if os.environ.get("GESTURE_TEST"):  # render only gesture peaks of the speaking loop, as one tile
    g = gestures("speaking")
    picks = [0] + [int(np.argmax(np.abs(g[k]))) for k in ("brow", "gaze_x", "pitch", "roll")]
    tiles = []
    with torch.no_grad():
        for i in picks:
            R = get_rotation_matrix(info["pitch"] + pitch[i] + g["pitch"][i], info["yaw"] + yaw[i] + g["yaw"][i],
                                    info["roll"] + roll[i] + g["roll"][i])
            x_d = sc_s * (x_c_s @ R + exp_s + expression(g["brow"][i], g["gaze_x"][i], g["gaze_y"][i])) + t_s
            o = lp.parse_output(lp.warp_decode(f_s, x_s, lp.stitching(x_s, x_d))["out"])[0]
            tiles.append(cv2.resize(o[40:400, 80:440], (240, 240)))
    print("picked frames", picks, {k: round(float(g[k][i]), 1) for k, i in zip(("brow", "gaze_x", "pitch", "roll"), picks[1:])})
    cv2.imwrite(os.path.join(args.out_dir, "gesture_test.png"), cv2.cvtColor(np.hstack(tiles), cv2.COLOR_RGB2BGR))
    sys.exit()

for style in args.styles.split(","):
    print(f"[out] {os.path.abspath(render(style.strip()))}")
