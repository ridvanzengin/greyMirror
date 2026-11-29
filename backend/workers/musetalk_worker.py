"""MuseTalk avatar worker: a separate process with its own Python environment.

MuseTalk pins old diffusers/transformers versions that clash with the backend, so it runs
here, started by app/engines/avatar_musetalk.py with vendor/MuseTalk/.venv/bin/python.

Protocol (stdin -> requests, stdout -> responses). Every message is
    uint32 BE header length | JSON header | uint32 BE payload length | payload bytes

requests
  {"op": "prepare", "avatar_id", "video": path, "cache_dir": path, "clips"?: [{"name", "path", "peak"}]}
  {"op": "render", "id", "avatar_id", "start_index", "fps", "gestures"?: [[start_frame, clip_name], ...]}
      payload: float32 mono PCM @ 16 kHz; gesture start frames are at the loop's fps (25)
  {"op": "cancel", "id"}
  {"op": "shutdown"}
responses
  {"op": "ready"}                                             models loaded
  {"op": "prepared", "avatar_id", "frames", "fps", "width", "height", "gestures": {name: {frames, peak}}}
  {"op": "frame", "id", "i", "idle_index"}                    payload: JPEG
  {"op": "done", "id", "frames", "cancelled", "seconds"}
  {"op": "error", "id"?, "avatar_id"?, "message"}

Lips: with --lip-landmarker, the avatar's real lip texture is put back over MuseTalk's mouth
shape after blending (_lip_transfer.py), so lip colour and thickness match the idle video.

Speed: the UNet runs through Core ML on the Neural Engine, in a child process because
`MLModel.predict` holds the Python GIL for its whole duration. The decoder is TAESD on the GPU;
decoding, blending and JPEG encoding overlap with the next UNet batch.
"""
from __future__ import annotations

import argparse
import json
import logging
import multiprocessing as mp
import os
import queue
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from _protocol import Channel  # same directory; workers run as scripts
from _lip_transfer import LipTransfer
from _smoothing import smooth_boxes, smooth_masks

log = logging.getLogger("musetalk_worker")
CACHE_VERSION = 2  # 2: temporally smoothed face boxes and blend masks
BATCH = 4  # the Core ML UNet is traced at batch 4


# ---------------------------------------------------------------- UNet process
def _unet_process(path: str, compute_units: str, conn) -> None:
    import coremltools as ct
    model = ct.models.MLModel(path, compute_units=getattr(ct.ComputeUnit, compute_units))
    conn.send("ready")
    while (inputs := conn.recv()) is not None:
        conn.send(model.predict(inputs)["out"])


class UNetProcess:
    """Core ML UNet in a child process, so its GIL-holding predict() cannot stall our threads."""

    def __init__(self, path: str, compute_units: str):
        ctx = mp.get_context("spawn")
        self._conn, child = ctx.Pipe()
        self._proc = ctx.Process(target=_unet_process, args=(path, compute_units, child), daemon=True)
        self._proc.start()
        if self._conn.recv() != "ready":
            raise RuntimeError("UNet process failed to start")

    def submit(self, inputs: dict) -> None:
        self._conn.send(inputs)

    def result(self) -> np.ndarray:
        """Results come back in submission order."""
        return self._conn.recv()

    def close(self) -> None:
        try:
            self._conn.send(None)
        except OSError:
            pass
        self._proc.join(5)


# ---------------------------------------------------------------- avatar data
class PreparedAvatar:
    """A bank of base frames: the talking loop first (`base_len` frames), then each gesture clip."""

    def __init__(self, frames_jpg, coords, latents, masks, mask_boxes, fps, size, base_len, clips):
        self.frames_jpg, self.coords, self.latents = frames_jpg, coords, latents
        self.masks, self.mask_boxes, self.fps, self.size = masks, mask_boxes, fps, size
        self.base_len = base_len
        self.lips: list = []  # lip contours of each bank frame, for the lip transfer (or empty)
        self.clips = clips  # name -> (offset in bank, frames, peak frame)

    def __len__(self):
        return self.base_len


class Worker:
    def __init__(self, args, ch: Channel):
        self.args, self.ch = args, ch
        self.dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        self.dtype = torch.float16
        self.avatars: dict[str, PreparedAvatar] = {}
        self.cancelled: set[str] = set()
        self.jobs: queue.Queue = queue.Queue()

    # ------------------------------------------------------------ models
    def load(self):
        t = time.time()
        from diffusers import AutoencoderTiny
        from transformers import AutoFeatureExtractor, WhisperModel

        from musetalk.models.unet import PositionalEncoding

        # CPU_AND_NE keeps the GPU free for TAESD.
        self.unet = UNetProcess(self.args.unet_coreml, self.args.unet_compute_units)
        self.taesd = AutoencoderTiny.from_pretrained(self.args.taesd).to(self.dev, self.dtype).eval()
        self.feat = AutoFeatureExtractor.from_pretrained("models/whisper")
        self.whisper = WhisperModel.from_pretrained("models/whisper").to(self.dev, self.dtype).eval()
        self.pe = PositionalEncoding(d_model=384).to(self.dev, self.dtype)
        self.lip_transfer = None
        if self.args.lip_landmarker:
            self.lip_transfer = LipTransfer(self.args.lip_landmarker, self.args.lip_thickness,
                                            self.args.lip_smoothing)
        log.info("models loaded in %.1fs on %s", time.time() - t, self.dev)

    # ------------------------------------------------------------ prepare
    def prepare(self, avatar_id: str, video: str, cache_dir: str, clips: list | None = None) -> PreparedAvatar:
        """`clips`: optional gesture clips [{"name", "path", "peak"}] that start and end at the
        talking loop's pose; they are prepared into the same bank and spliced in at render time."""
        cache = Path(cache_dir)
        stamp = {"version": CACHE_VERSION, "video_mtime": os.path.getmtime(video),
                 "video_size": os.path.getsize(video)}
        frames, fps = self._read_video(video)
        base_len, layout = len(frames), {}
        for c in clips or []:
            clip_frames, _ = self._read_video(c["path"])
            layout[c["name"]] = (len(frames), len(clip_frames), int(c["peak"]))
            frames += clip_frames
        if clips:
            stamp["clips"] = [[c["name"], os.path.getmtime(c["path"]), os.path.getsize(c["path"])] for c in clips]
        meta_path = cache / "meta.json"
        if meta_path.exists() and json.loads(meta_path.read_text()).get("stamp") == stamp:
            data = torch.load(cache / "prepared.pt", weights_only=False)
            log.info("avatar %s loaded from cache (%d frames)", avatar_id, len(frames))
        else:
            segments = [(0, base_len, True)] + [(o, n, False) for o, n, _ in layout.values()]
            data = self._compute(frames, segments)
            cache.mkdir(parents=True, exist_ok=True)
            torch.save(data, cache / "prepared.pt")
            meta_path.write_text(json.dumps({"stamp": stamp, "frames": len(frames), "fps": fps}))
        h, w = frames[0].shape[:2]
        jpgs = [cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes() for f in frames]
        av = PreparedAvatar(jpgs, data["coords"], data["latents"].float().numpy(),
                            data["masks"], data["mask_boxes"], fps, (w, h), base_len, layout)
        if self.lip_transfer is not None:
            t = time.time()
            av.lips = [self.lip_transfer.lips(f) for f in frames]
            log.info("lip contours of %d bank frames in %.1fs (%d without a face)", len(frames),
                     time.time() - t, sum(x is None for x in av.lips))
        self.avatars[avatar_id] = av
        self._warm_up(avatar_id)
        return av

    def _warm_up(self, avatar_id: str) -> None:
        """Render one second of silence so GPU kernels are compiled before the first real reply
        (the first render is otherwise ~1 s slower to its first frame)."""
        t = time.time()
        rid = f"warmup-{avatar_id}"
        self.cancelled.discard(rid)
        self.render({"id": rid, "avatar_id": avatar_id, "start_index": 0, "fps": 20},
                    np.zeros(16000, np.float32).tobytes(), emit=lambda *a: None)
        log.info("warm-up render for %s took %.1fs", avatar_id, time.time() - t)

    @staticmethod
    def _read_video(path):
        cap = cv2.VideoCapture(path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        frames = []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            frames.append(f)
        if not frames:
            raise RuntimeError(f"no frames in {path}")
        return frames, fps

    def _compute(self, frames, segments):
        """Face boxes, VAE latents and blend masks for every bank frame (slow, cached)."""
        import face_alignment

        from musetalk.models.vae import VAE
        from musetalk.utils.blending import get_image_prepare_material
        from musetalk.utils.face_parsing import FaceParsing

        t = time.time()
        fa = face_alignment.FaceAlignment(face_alignment.LandmarksType.TWO_D, device=str(self.dev),
                                          flip_input=False)
        coords, last = [], None
        for f in frames:
            found = fa.get_landmarks_from_image(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
            if not found:
                if last is None:
                    raise RuntimeError("no face found in the first idle frame")
                coords.append(last)
                continue
            lm = found[0].astype(np.int32)
            # MuseTalk's crop rule (preprocessing.py) on 68-point landmarks, v1.5 extra margin.
            half_y = lm[29][1]
            y1 = max(0, half_y - (lm[:, 1].max() - half_y))
            y2 = min(lm[:, 1].max() + self.args.extra_margin, f.shape[0])
            last = [int(lm[:, 0].min()), int(y1), int(lm[:, 0].max()), int(y2)]
            coords.append(last)
        del fa
        raw = np.asarray(coords, dtype=float)
        coords = smooth_boxes(coords, segments)
        log.info("face boxes smoothed: mean frame-to-frame jump %.2f -> %.2f px",
                 np.abs(np.diff(raw[: segments[0][1]], axis=0)).mean(),
                 np.abs(np.diff(np.asarray(coords[: segments[0][1]], dtype=float), axis=0)).mean())

        vae = VAE(model_path="models/sd-vae")
        vae.vae = vae.vae.half().to(self.dev)
        latents = []
        for f, (x1, y1, x2, y2) in zip(frames, coords):
            crop = cv2.resize(f[y1:y2, x1:x2], (256, 256), interpolation=cv2.INTER_LANCZOS4)
            latents.append(vae.get_latents_for_unet(crop).cpu())
        del vae

        fp = FaceParsing(left_cheek_width=90, right_cheek_width=90)
        masks, boxes = [], []
        for f, box in zip(frames, coords):
            m, cb = get_image_prepare_material(f, box, fp=fp, mode="jaw")
            masks.append(m)
            boxes.append(cb)
        del fp
        masks = smooth_masks(masks, segments)
        if self.dev.type == "mps":
            torch.mps.empty_cache()
        log.info("prepared %d frames in %.1fs", len(frames), time.time() - t)
        return {"coords": coords, "latents": torch.cat(latents), "masks": masks, "mask_boxes": boxes}

    # ------------------------------------------------------------ render
    @torch.no_grad()
    def render(self, req: dict, pcm: bytes, emit=None):
        emit = emit or self.ch.send
        from musetalk.utils.audio_processor import AudioProcessor
        from musetalk.utils.blending import get_image_blending

        rid, av = req["id"], self.avatars.get(req["avatar_id"])
        if av is None:
            raise RuntimeError(f"avatar {req['avatar_id']} not prepared")
        fps = float(req.get("fps") or av.fps)
        start = int(req.get("start_index", 0))
        t0 = time.time()

        audio = np.frombuffer(pcm, dtype=np.float32)
        seg = 30 * 16000
        feats = [self.feat(audio[i:i + seg], return_tensors="pt", sampling_rate=16000).input_features.to(self.dtype)
                 for i in range(0, max(len(audio), 1), seg)]
        chunks = AudioProcessor.get_whisper_chunk(None, feats, self.dev, self.dtype, self.whisper, len(audio),
                                                  fps=fps, audio_padding_length_left=2,
                                                  audio_padding_length_right=2)
        n = len(chunks)
        # Base frame for each output frame: the talking loop on the meeting clock, except where a
        # planned gesture clip (start frame at the loop's fps, name) replaces it.
        idle = []
        plan = [(int(s0), av.clips[name]) for s0, name in req.get("gestures") or [] if name in av.clips]
        for i in range(n):
            f = round(i * av.fps / fps)
            j = (start + f) % av.base_len
            for s0, (offset, length, _) in plan:
                if s0 <= f < s0 + length:
                    j = offset + f - s0
                    break
            idle.append(j)
        # All UNet inputs for the sentence, prepared up front as CPU arrays.
        audio_in = self.pe(chunks.to(self.dev, self.dtype)).float().cpu().numpy()
        batches = []
        for i0 in range(0, n, BATCH):
            k = min(BATCH, n - i0)
            pad = [i0 + k - 1] * (BATCH - k)  # repeat the last frame to fill the traced batch
            rows = list(range(i0, i0 + k)) + pad
            batches.append((i0, k, {"latents": av.latents[[idle[r] for r in rows]],
                                    "audio": np.ascontiguousarray(audio_in[rows])}))
        out_q: queue.Queue = queue.Queue(maxsize=4)
        prof = {"unet_wait": 0.0, "decode": 0.0, "blend_jpeg": 0.0, "lips": 0.0}

        smoothing = float(req.get("latent_smoothing", self.args.latent_smoothing))
        prev = [None]
        lip = self.lip_transfer if av.lips else None
        prev_lips = [None]

        def finish():  # TAESD decode + blend + JPEG, overlapping with the next UNet batches
            while (item := out_q.get()) is not None:
                i0, pred = item
                if rid in self.cancelled:
                    continue
                tt = time.perf_counter()
                if smoothing > 0:  # each frame keeps a little of the previous one: less teeth flicker
                    pred = pred.copy()
                    for k in range(len(pred)):
                        if prev[0] is not None:
                            pred[k] = (1 - smoothing) * pred[k] + smoothing * prev[0]
                        prev[0] = pred[k]
                img = self.taesd.decode(torch.from_numpy(pred).to(self.dev, self.dtype)).sample
                img = ((img / 2 + 0.5).clamp(0, 1) * 255).round().to(torch.uint8)
                img = img.permute(0, 2, 3, 1).cpu().numpy()[..., ::-1]
                prof["decode"] += time.perf_counter() - tt
                tt = time.perf_counter()
                for k, face in enumerate(img):
                    i = i0 + k
                    j = idle[i]
                    x1, y1, x2, y2 = av.coords[j]
                    frame = cv2.imdecode(np.frombuffer(av.frames_jpg[j], np.uint8), cv2.IMREAD_COLOR)
                    face = cv2.resize(np.ascontiguousarray(face), (x2 - x1, y2 - y1))
                    base = frame
                    frame = get_image_blending(frame, face, [x1, y1, x2, y2], av.masks[j], av.mask_boxes[j])
                    if lip is not None:
                        tl = time.perf_counter()
                        frame, prev_lips[0] = lip.apply(base, av.lips[j], frame, prev_lips[0])
                        prof["lips"] += time.perf_counter() - tl
                    jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, self.args.jpeg_quality])[1]
                    emit({"op": "frame", "id": rid, "i": i, "idle_index": j}, jpg.tobytes())
                prof["blend_jpeg"] += time.perf_counter() - tt

        th = threading.Thread(target=finish, daemon=True)
        th.start()
        # A sender thread feeds the UNet process while this thread collects results; doing both
        # from one thread deadlocks once the pipe buffers fill. `sent` records exactly which
        # batches were submitted, so we never wait for a result that will not come.
        sent: queue.Queue = queue.Queue()

        def sender():
            for b, (_, _, inputs) in enumerate(batches):
                if rid in self.cancelled:
                    break
                self.unet.submit(inputs)
                sent.put(b)
            sent.put(None)

        st = threading.Thread(target=sender, daemon=True)
        st.start()
        try:
            while (b := sent.get()) is not None:
                tu = time.perf_counter()
                pred = self.unet.result()
                prof["unet_wait"] += time.perf_counter() - tu
                i0, k, _ = batches[b]
                out_q.put((i0, pred[:k]))
        finally:
            st.join()
            out_q.put(None)
            th.join()
        cancelled = rid in self.cancelled
        self.cancelled.discard(rid)
        dt = time.time() - t0
        log.info("render %s: %d frames in %.2fs (%.1f fps)%s | %s", rid, n, dt, n / dt if dt else 0,
                 " CANCELLED" if cancelled else "",
                 " ".join(f"{k}={v * 1000 / max(n, 1):.1f}ms" for k, v in prof.items()))
        emit({"op": "done", "id": rid, "frames": n, "cancelled": cancelled, "seconds": dt})

    # ------------------------------------------------------------ loop
    def job_loop(self):
        while (job := self.jobs.get()) is not None:
            header, payload = job
            try:
                if header["op"] == "prepare":
                    av = self.prepare(header["avatar_id"], header["video"], header["cache_dir"],
                                      header.get("clips"))
                    self.ch.send({"op": "prepared", "avatar_id": header["avatar_id"], "frames": len(av),
                                  "fps": av.fps, "width": av.size[0], "height": av.size[1],
                                  "gestures": {k: {"frames": n, "peak": p} for k, (_, n, p) in av.clips.items()}})
                elif header["op"] == "render":
                    self.render(header, payload)
            except Exception as e:  # report and keep serving
                log.exception("%s failed", header["op"])
                self.cancelled.discard(header.get("id"))
                self.ch.send({"op": "error", "id": header.get("id"), "avatar_id": header.get("avatar_id"),
                              "message": f"{type(e).__name__}: {e}"})

    def serve(self):
        self.load()
        self.ch.send({"op": "ready"})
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
        self.unet.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--musetalk-dir", required=True)
    p.add_argument("--unet-coreml", required=True)
    p.add_argument("--taesd", default="madebyollin/taesd")
    p.add_argument("--unet-compute-units", default="CPU_AND_NE", choices=["CPU_AND_NE", "CPU_AND_GPU", "ALL"])
    p.add_argument("--jpeg-quality", type=int, default=85)
    p.add_argument("--latent-smoothing", type=float, default=0.0,
                   help="0-0.6: blend each frame's latent with the previous one (less flicker, softer motion)")
    p.add_argument("--lip-landmarker", default="",
                   help="MediaPipe face_landmarker.task: enables the real-lip texture transfer")
    p.add_argument("--lip-thickness", type=float, default=0.7)
    p.add_argument("--lip-smoothing", type=float, default=0.5)
    p.add_argument("--extra-margin", type=int, default=10)
    args = p.parse_args()
    args.unet_coreml = str(Path(args.unet_coreml).resolve())
    logging.basicConfig(level=logging.INFO, stream=sys.stderr,
                        format="%(asctime)s %(levelname)s musetalk_worker: %(message)s")
    ch = Channel()  # first, before any library can print
    os.chdir(args.musetalk_dir)  # MuseTalk resolves its model paths relative to its checkout
    sys.path.insert(0, os.getcwd())
    Worker(args, ch).serve()


if __name__ == "__main__":
    main()
