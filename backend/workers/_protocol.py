"""Framed stdin/stdout protocol shared by the avatar workers (see app/engines/avatar_worker.py).

Every message is: uint32 BE header length | JSON header | uint32 BE payload length | payload bytes.
Workers run in their own Python environments; this module only uses the standard library.
"""
from __future__ import annotations

import json
import os
import struct
import sys
import threading


class Channel:
    def __init__(self):
        # The protocol keeps the original stdout; fd 1 is then pointed at stderr so stray prints
        # from libraries (Python or C level) cannot corrupt the stream.
        self._in = sys.stdin.buffer
        self._out = os.fdopen(os.dup(1), "wb")
        os.dup2(2, 1)
        sys.stdout = sys.stderr
        self._lock = threading.Lock()

    def _read_exact(self, n: int) -> bytes:
        buf = b""
        while len(buf) < n:
            chunk = self._in.read(n - len(buf))
            if not chunk:
                raise EOFError
            buf += chunk
        return buf

    def recv(self) -> tuple[dict, bytes]:
        (hl,) = struct.unpack(">I", self._read_exact(4))
        header = json.loads(self._read_exact(hl))
        (pl,) = struct.unpack(">I", self._read_exact(4))
        return header, self._read_exact(pl) if pl else b""

    def send(self, header: dict, payload: bytes = b"") -> None:
        h = json.dumps(header).encode()
        with self._lock:
            self._out.write(struct.pack(">I", len(h)) + h + struct.pack(">I", len(payload)) + payload)
            self._out.flush()
