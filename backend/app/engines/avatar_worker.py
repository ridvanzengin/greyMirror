"""Avatar engines that run in a worker process (backend/workers/*_worker.py).

Talking-head models pin their own library versions, so each runs in its own Python environment
as a child process. This base class starts the worker, speaks the framed stdin/stdout protocol
(backend/workers/_protocol.py) and turns it into async calls; subclasses only say how to start
their worker and what it needs to prepare an avatar.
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

from ..config import BACKEND_DIR
from .base import AudioClip, AvatarAssets, AvatarEngine, AvatarFrame, AvatarInfo, EngineError, EngineStatus
from .memory import process_tree_gb

log = logging.getLogger(__name__)
WORKER_SR = 16000
_END = object()


class WorkerAvatar(AvatarEngine):
    name = "avatar.worker"
    label = "avatar worker"      # human-readable, for status messages
    worker_script = ""           # file name in backend/workers/

    def required_paths(self) -> list[tuple[Path, str]]:
        """(path, description) pairs that must exist before the worker can start."""
        return []

    def worker_command(self) -> list[str]:
        """Python interpreter and arguments (the script path is added by start())."""
        raise NotImplementedError

    def prepare_request(self, avatar_id: str, assets: AvatarAssets, cache_dir: Path) -> dict:
        raise NotImplementedError

    def __init__(self, cfg):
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
        for p, what in self.required_paths():
            if not p.exists():
                raise EngineError(f"{what} not found at {p} (see backend/README.md)")
        python, *args = self.worker_command()
        self._proc = await asyncio.create_subprocess_exec(
            python, str(BACKEND_DIR / "workers" / self.worker_script), *args,
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            limit=2**24,
        )
        self._tasks = [asyncio.create_task(self._read_loop()), asyncio.create_task(self._log_loop())]
        t = time.perf_counter()
        try:
            await asyncio.wait_for(self._ready.wait(), self.cfg.startup_timeout_s)
        except asyncio.TimeoutError:
            await self.stop()
            raise EngineError(self._error or f"{self.label} worker did not become ready in time")
        log.info("%s worker ready in %.1fs", self.label, time.perf_counter() - t)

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
        return EngineStatus(self.name, True, f"{self.label} (avatars: {names})",
                            memory_gb=process_tree_gb(self._proc.pid))

    # ------------------------------------------------------------------ protocol
    async def _send(self, header: dict, payload: bytes = b"") -> None:
        if not self._proc or self._proc.returncode is not None:
            raise EngineError(f"{self.label} worker is not running")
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
            self._error = self._error or f"{self.label} worker exited"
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
            info = AvatarInfo(h["avatar_id"], h["frames"], h["fps"], h["width"], h["height"],
                              gestures=h.get("gestures") or {})
            self._prepared[info.avatar_id] = info
            if fut := self._preparing.pop(info.avatar_id, None):
                fut.set_result(info)
        elif op == "frame" and (q := self._renders.get(h["id"])):
            q.put_nowait(AvatarFrame(h["i"], h["idle_index"], payload))
        elif op == "done" and (q := self._renders.get(h["id"])):
            q.put_nowait(_END)
        elif op == "error":
            err = EngineError(f"{self.label}: {h.get('message')}")
            if (aid := h.get("avatar_id")) and (fut := self._preparing.pop(aid, None)):
                fut.set_exception(err)
            elif (rid := h.get("id")) and (q := self._renders.get(rid)):
                q.put_nowait(err)
            else:
                log.error("%s", err)

    async def _log_loop(self) -> None:
        async for line in self._proc.stderr:
            text = line.decode(errors="replace").rstrip()
            if "_worker:" in text:
                log.info("%s", text.split("_worker:", 1)[1].strip())
            elif "Error" in text or "Traceback" in text:
                log.warning("worker: %s", text)
                self._error = text[-300:]

    # ------------------------------------------------------------------ API
    async def prepare(self, avatar_id: str, assets: AvatarAssets, cache_dir: Path) -> AvatarInfo:
        if info := self._prepared.get(avatar_id):
            return info
        fut = self._preparing.get(avatar_id)
        if fut is None:  # concurrent callers share one preparation
            fut = self._preparing[avatar_id] = asyncio.get_running_loop().create_future()
            await self._send({"op": "prepare", "avatar_id": avatar_id,
                              **self.prepare_request(avatar_id, assets, cache_dir)})
        return await asyncio.shield(fut)

    def prepared(self, avatar_id: str) -> AvatarInfo | None:
        return self._prepared.get(avatar_id)

    async def render(self, avatar_id: str, audio: AudioClip, start_index: int, fps: float,
                     gestures: list[tuple[int, str]] | None = None) -> AsyncIterator[AvatarFrame]:
        rid = uuid.uuid4().hex[:8]
        q: asyncio.Queue = asyncio.Queue()
        self._renders[rid] = q
        finished = False
        try:
            req = {"op": "render", "id": rid, "avatar_id": avatar_id, "start_index": start_index, "fps": fps}
            if gestures:
                req["gestures"] = [[int(s0), name] for s0, name in gestures]
            await self._send(req, _to_16k_f32(audio).tobytes())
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
