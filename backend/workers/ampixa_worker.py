"""Ampixa avatar worker: whole-face talking head (lips, expression, head motion, gestures) from
one portrait, using Ampixa/talkinghead (Apache-2.0, distilled from Ditto + LivePortrait).

Runs in Ampixa's own environment (vendor/ampixa/.venv), started by app/engines/avatar_worker.py.
Same protocol as musetalk_worker.py (see _protocol.py):

requests
  {"op": "prepare", "avatar_id", "portrait": path, "idle_video": path, "cache_dir": path}
  {"op": "render", "id", "avatar_id", "start_index", "fps", "emotion"?, "head_motion"?, "gestures"?}
      payload: float32 mono PCM @ 16 kHz
  {"op": "cancel", "id"} | {"op": "shutdown"}
responses
  {"op": "ready"} | {"op": "prepared", "avatar_id", "frames", "fps", "width", "height"}
  {"op": "frame", "id", "i", "idle_index"} + JPEG | {"op": "done", "id", "frames", "cancelled", "seconds"}
  {"op": "error", "id"?, "avatar_id"?, "message"}

Ampixa animates from the still portrait with its own head motion, so the talking frames do not
follow the idle loop's pose exactly; the player crossfades between them. `prepared` reports the
idle loop's frame count / fps because that is what the client plays while the avatar listens.
"""
from __future__ import annotations

import argparse
import logging
import math
import os
import queue
import sys
import tempfile
import threading
import time

import cv2
import numpy as np

from _protocol import Channel  # same directory; workers run as scripts

log = logging.getLogger("ampixa_worker")
AMPIXA_FPS, SR = 25, 16000


class Worker:
    def __init__(self, args, ch: Channel):
        self.args, self.ch = args, ch
        self.avatars: dict = {}
        self.cancelled: set[str] = set()
        self.jobs: queue.Queue = queue.Queue()

    # ------------------------------------------------------------ prepare
    def prepare(self, req: dict) -> dict:
        from ampixa_talkinghead import Avatar

        t = time.time()
        av = Avatar(req["portrait"], renderer=self.args.renderer)
        self._ensure_renderer(av)
        cap = cv2.VideoCapture(req["idle_video"])
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        if frames <= 0:
            raise RuntimeError(f"cannot read the idle loop {req['idle_video']}")
        self.avatars[req["avatar_id"]] = av
        log.info("avatar %s registered in %.1fs (renderer %s)", req["avatar_id"], time.time() - t, av.backend)
        # Warm up: the first render compiles Core ML models and creates ONNX sessions (tens of seconds).
        t = time.time()
        self.render({"id": "warmup", "avatar_id": req["avatar_id"], "fps": 20},
                    np.zeros(SR, np.float32).tobytes(), emit=lambda *a: None)
        log.info("warm-up render for %s took %.1fs", req["avatar_id"], time.time() - t)
        return {"frames": frames, "fps": fps, "width": w, "height": h}

    @staticmethod
    def _ensure_renderer(av) -> None:
        """Create the renderer and stitching network the way Avatar._render_video does."""
        from ampixa_talkinghead import renderers

        if av._render is None:
            av._render, av.backend = renderers.create(av.renderer_choice)
            if av.network_backend != "onnx":
                raise RuntimeError("this worker supports Ampixa's ONNX network backend (Apple silicon default)")
            av._stitch = av._onnx_networks().stitch

    # ------------------------------------------------------------ render
    def render(self, req: dict, pcm: bytes, emit=None) -> None:
        from ampixa_talkinghead.avatar import _emotion, _seed
        from ampixa_talkinghead.gestures import auto_gestures, gesture_offsets
        from ampixa_talkinghead.onnx_runtime import OneStepMotion
        from ampixa_talkinghead.ops.motion_stitch import MotionStitch
        from ampixa_talkinghead._compositor import PutBack

        emit = emit or self.ch.send
        rid, av = req["id"], self.avatars.get(req["avatar_id"])
        if av is None:
            raise RuntimeError(f"avatar {req['avatar_id']} not prepared")
        t0 = time.time()
        wav = np.frombuffer(pcm, dtype=np.float32).copy()
        out_fps = float(req.get("fps") or AMPIXA_FPS)
        n25 = max(1, math.ceil(len(wav) / SR * AMPIXA_FPS))

        # Audio -> motion (fast: ~0.3 s for 12 s of speech).
        seed = int(req.get("seed", 1))
        feat = av._audio_features(wav, n25)
        _seed(seed)
        rng = np.random.default_rng(seed)
        av._noise = lambda: rng.standard_normal((1, 80, 265), dtype=np.float32)
        if av._motion is None:
            av._motion = OneStepMotion(av._onnx_networks(), lambda: av._noise())
        emotion = req.get("emotion", self.args.emotion)
        motion = av._motion_seq(feat, _emotion(emotion or None, av.kw["emo"]))

        gestures = req.get("gestures", self.args.gestures)
        spec = []
        if gestures == "auto" and len(wav) > SR // 2:
            with tempfile.NamedTemporaryFile(suffix=".wav") as f:  # auto_gestures reads a file
                import soundfile as sf
                sf.write(f.name, wav, SR)
                spec = auto_gestures(f.name, self.args.gesture_strength, seed=seed)
        gest = gesture_offsets(spec, len(motion))

        kw, info = av.kw, av.info
        ctrl = dict(kw["overall_ctrl_info"])
        head_motion = float(req.get("head_motion", self.args.head_motion))
        if head_motion != 1.0:
            ctrl["pose_gain"] = head_motion
        ms = MotionStitch(av._stitch)
        ms.setup(N_d=kw["N_d"], use_d_keys=kw["use_d_keys"], relative_d=kw["relative_d"], drive_eye=kw["drive_eye"],
                 delta_eye_arr=kw["delta_eye_arr"], delta_eye_open_n=kw["delta_eye_open_n"],
                 fade_out_keys=tuple(kw["fade_out_keys"]), fade_type=kw["fade_type"],
                 flag_stitching=kw["flag_stitching"], is_image_flag=True, x_s_info=info["x_s_info_lst"][0], d0=None,
                 ch_info=kw["ch_info"], overall_ctrl_info=ctrl)
        ms.set_Nd(n25)

        # Render only the frames we output (e.g. 20 of every 25), so it keeps up under load.
        n_out = max(1, math.floor(len(wav) / SR * out_fps))
        picks = [min(len(motion) - 1, round(i * AMPIXA_FPS / out_fps)) for i in range(n_out)]
        # MotionStitch smooths over time, so it must see every 25 fps frame in order.
        kps = [ms(info["x_s_info_lst"][0], motion[i], **gest[i]) for i in range(len(motion))]
        photo, M_c2o = info["img_rgb_lst"][0], info["M_c2o_lst"][0]
        f_s = info["f_s_lst"][0]
        put = PutBack()
        render = av._render
        quality = [cv2.IMWRITE_JPEG_QUALITY, self.args.jpeg_quality]
        start_index = int(req.get("start_index", 0))
        out_q: queue.Queue = queue.Queue(maxsize=8)

        def finish():  # paste-back + JPEG overlap with the next render batch (OpenCV/numpy release the GIL)
            while (item := out_q.get()) is not None:
                i, img = item
                if rid in self.cancelled:
                    continue
                frame = put(photo, put.to_hwc(img), M_c2o)
                jpg = cv2.imencode(".jpg", cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), quality)[1]
                emit({"op": "frame", "id": rid, "i": i, "idle_index": start_index}, jpg.tobytes())

        th = threading.Thread(target=finish, daemon=True)
        th.start()
        cancelled = False
        try:
            for first in range(0, n_out, render.batch):
                if rid in self.cancelled:
                    cancelled = True
                    break
                ids = list(range(first, min(first + render.batch, n_out)))
                kp = [kps[picks[i]] for i in ids]
                imgs = render([f_s] * len(ids), np.concatenate([k[0] for k in kp]).astype(np.float32),
                              np.concatenate([k[1] for k in kp]).astype(np.float32))
                for i, img in zip(ids, imgs):
                    out_q.put((i, img))
        finally:
            out_q.put(None)
            th.join()
        cancelled = cancelled or rid in self.cancelled
        self.cancelled.discard(rid)
        dt = time.time() - t0
        log.info("render %s: %d frames in %.2fs (%.1f fps)%s", rid, n_out, dt, n_out / dt if dt else 0,
                 " CANCELLED" if cancelled else "")
        emit({"op": "done", "id": rid, "frames": n_out, "cancelled": cancelled, "seconds": dt})

    # ------------------------------------------------------------ loop
    def job_loop(self):
        while (job := self.jobs.get()) is not None:
            header, payload = job
            try:
                if header["op"] == "prepare":
                    meta = self.prepare(header)
                    self.ch.send({"op": "prepared", "avatar_id": header["avatar_id"], **meta})
                elif header["op"] == "render":
                    self.render(header, payload)
            except Exception as e:  # report and keep serving
                log.exception("%s failed", header["op"])
                self.cancelled.discard(header.get("id"))
                self.ch.send({"op": "error", "id": header.get("id"), "avatar_id": header.get("avatar_id"),
                              "message": f"{type(e).__name__}: {e}"})

    def serve(self):
        self.ch.send({"op": "ready"})  # models load lazily per avatar in prepare()
        threading.Thread(target=self.job_loop, daemon=True).start()
        while True:  # reader: cancellations must arrive while a render is running
            try:
                header, payload = self.ch.recv()
            except EOFError:
                break
            if header["op"] == "cancel":
                self.cancelled.add(header["id"])
            elif header["op"] == "shutdown":
                break
            else:
                self.jobs.put((header, payload))
        self.jobs.put(None)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--renderer", default="realtime", choices=["realtime", "full", "auto"])
    p.add_argument("--emotion", default="", help="default emotion: angry, disgust, fear, happy, neutral, sad, "
                                                  "surprise, contempt; empty = Ampixa's default expression")
    p.add_argument("--head-motion", type=float, default=0.5)
    p.add_argument("--gestures", default="auto", choices=["auto", "none"])
    p.add_argument("--gesture-strength", type=float, default=0.4, help="scale of the automatic nods / tilts")
    p.add_argument("--jpeg-quality", type=int, default=85)
    args = p.parse_args()
    if args.gestures == "none":
        args.gestures = None
    logging.basicConfig(level=logging.INFO, stream=sys.stderr,
                        format="%(asctime)s %(levelname)s ampixa_worker: %(message)s")
    ch = Channel()  # first, before any library can print
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    Worker(args, ch).serve()


if __name__ == "__main__":
    main()
