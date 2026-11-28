"""Avatar engine backed by the MuseTalk worker process (backend/workers/musetalk_worker.py).

The worker runs in MuseTalk's own Python environment; this class starts it, speaks its framed
stdin/stdout protocol and turns it into async calls.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import struct
import time
import uuid
from collections.abc import AsyncIterator
from pathlib import Path

import numpy as np

from ..config import BACKEND_DIR, MuseTalkConfig, resolve_path
from .base import AudioClip, AvatarEngine, AvatarFrame, AvatarInfo, EngineError, EngineStatus

log = logging.getLogger(__name__)
WORKER_SR = 16000
_END = object()


class MuseTalkAvatar(AvatarEngine):
    name = "avatar.musetalk"

    def __init__(self, cfg: MuseTalkConfig):
        self.cfg = cfg
        self._proc: asyncio.subprocess.Process | None = None
        self._ready = asyncio.Event()
        self._write_lock = asyncio.Lock()
        self._prepared: dict[str, AvatarInfo] = {}
        self._preparing: dict[str, asyncio.Future] = {}
        self._renders: dict[str, asyncio.Queue] = {}
        self._tasks: list[asyncio.Task] = []
        self._error = ""

    # ------------------------------------------------------------------ lifecycle
    async def start(self) -> None:
        python, mlpackage = resolve_path(self.cfg.python), resolve_path(self.cfg.unet_coreml)
        for p, what in ((python, "MuseTalk Python environment"), (mlpackage, "Core ML UNet"),
                        (resolve_path(self.cfg.musetalk_dir), "MuseTalk checkout")):
            if not p.exists():
                raise EngineError(f"{what} not found at {p} (see backend/README.md)")
        self._proc = await asyncio.create_subprocess_exec(
            str(python), str(BACKEND_DIR / "workers" / "musetalk_worker.py"),
            "--musetalk-dir", str(resolve_path(self.cfg.musetalk_dir)),
            "--unet-coreml", str(mlpackage),
            "--unet-compute-units", self.cfg.unet_compute_units,
            "--jpeg-quality", str(self.cfg.jpeg_quality),
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            limit=2**24,
        )
        self._tasks = [asyncio.create_task(self._read_loop()), asyncio.create_task(self._log_loop())]
        t = time.perf_counter()
        try:
            await asyncio.wait_for(self._ready.wait(), self.cfg.startup_timeout_s)
        except asyncio.TimeoutError:
            await self.stop()
            raise EngineError(self._error or "MuseTalk worker did not become ready in time")
        log.info("musetalk worker ready in %.1fs", time.perf_counter() - t)

    async def stop(self) -> None:
        if self._proc and self._proc.returncode is None:
            with contextlib.suppress(Exception):
                await self._send({"op": "shutdown"})
            try:
                await asyncio.wait_for(self._proc.wait(), 10)
            except asyncio.TimeoutError:
                self._proc.kill()
        for t in self._tasks:
            t.cancel()
        self._proc = None
        self._ready.clear()

    async def status(self) -> EngineStatus:
        if not self._proc or self._proc.returncode is not None or not self._ready.is_set():
            return EngineStatus(self.name, False, self._error or "worker not running")
        names = ", ".join(self._prepared) or "none prepared yet"
        return EngineStatus(self.name, True, f"MuseTalk 1.5 (avatars: {names})")

    # ------------------------------------------------------------------ protocol
    async def _send(self, header: dict, payload: bytes = b"") -> None:
        if not self._proc or self._proc.returncode is not None:
            raise EngineError("MuseTalk worker is not running")
        h = json.dumps(header).encode()
        async with self._write_lock:
            self._proc.stdin.write(struct.pack(">I", len(h)) + h + struct.pack(">I", len(payload)) + payload)
            await self._proc.stdin.drain()

    async def _read_loop(self) -> None:
        out = self._proc.stdout
        try:
            while True:
                (hl,) = struct.unpack(">I", await out.readexactly(4))
                header = json.loads(await out.readexactly(hl))
                (pl,) = struct.unpack(">I", await out.readexactly(4))
                payload = await out.readexactly(pl) if pl else b""
                self._dispatch(header, payload)
        except (asyncio.IncompleteReadError, ConnectionError):
            pass
        finally:
            self._error = self._error or "MuseTalk worker exited"
            self._ready.clear()
            for fut in self._preparing.values():
                if not fut.done():
                    fut.set_exception(EngineError(self._error))
            for q in self._renders.values():
                q.put_nowait(EngineError(self._error))

    def _dispatch(self, h: dict, payload: bytes) -> None:
        op = h.get("op")
        if op == "ready":
            self._ready.set()
        elif op == "prepared":
            info = AvatarInfo(h["avatar_id"], h["frames"], h["fps"], h["width"], h["height"])
            self._prepared[info.avatar_id] = info
            if fut := self._preparing.pop(info.avatar_id, None):
                fut.set_result(info)
        elif op == "frame" and (q := self._renders.get(h["id"])):
            q.put_nowait(AvatarFrame(h["i"], h["idle_index"], payload))
        elif op == "done" and (q := self._renders.get(h["id"])):
            q.put_nowait(_END)
        elif op == "error":
            err = EngineError(f"MuseTalk: {h.get('message')}")
            if (aid := h.get("avatar_id")) and (fut := self._preparing.pop(aid, None)):
                fut.set_exception(err)
            elif (rid := h.get("id")) and (q := self._renders.get(rid)):
                q.put_nowait(err)
            else:
                log.error("%s", err)

    async def _log_loop(self) -> None:
        async for line in self._proc.stderr:
            text = line.decode(errors="replace").rstrip()
            if "musetalk_worker:" in text:
                log.info("%s", text.split("musetalk_worker:", 1)[1].strip())
            elif "Error" in text or "Traceback" in text:
                log.warning("worker: %s", text)
                self._error = text[-300:]

    # ------------------------------------------------------------------ API
    async def prepare(self, avatar_id: str, idle_video: Path, cache_dir: Path) -> AvatarInfo:
        if info := self._prepared.get(avatar_id):
            return info
        fut = self._preparing.get(avatar_id)
        if fut is None:  # concurrent callers share one preparation
            fut = self._preparing[avatar_id] = asyncio.get_running_loop().create_future()
            await self._send({"op": "prepare", "avatar_id": avatar_id, "video": str(idle_video),
                              "cache_dir": str(cache_dir)})
        return await asyncio.shield(fut)

    def prepared(self, avatar_id: str) -> AvatarInfo | None:
        return self._prepared.get(avatar_id)

    async def render(self, avatar_id: str, audio: AudioClip, start_index: int,
                     fps: float) -> AsyncIterator[AvatarFrame]:
        rid = uuid.uuid4().hex[:8]
        q: asyncio.Queue = asyncio.Queue()
        self._renders[rid] = q
        finished = False
        try:
            await self._send({"op": "render", "id": rid, "avatar_id": avatar_id,
                              "start_index": start_index, "fps": fps}, _to_16k_f32(audio).tobytes())
            while True:
                item = await q.get()
                if item is _END:
                    finished = True
                    return
                if isinstance(item, Exception):
                    finished = True
                    raise item
                yield item
        finally:
            if not finished:
                # Cancelled or closed early: stop the worker, then forget the request once it
                # confirms, so its remaining frames are dropped.
                with contextlib.suppress(Exception):
                    await self._send({"op": "cancel", "id": rid})
                asyncio.get_running_loop().call_later(10, self._renders.pop, rid, None)
            else:
                self._renders.pop(rid, None)


def _to_16k_f32(audio: AudioClip) -> np.ndarray:
    x = np.asarray(audio.samples, dtype=np.float32)
    if audio.sample_rate != WORKER_SR:
        n = int(round(len(x) * WORKER_SR / audio.sample_rate))
        x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)
    return x
