"""LLM engine backed by a local Ollama server."""
from __future__ import annotations

import json
import logging
import time
from collections.abc import AsyncIterator

import httpx

from ..config import OllamaConfig
from .base import ChatMessage, EngineError, EngineStatus, LLMEngine

log = logging.getLogger(__name__)


class OllamaLLM(LLMEngine):
    name = "llm.ollama"

    def __init__(self, cfg: OllamaConfig, transport: httpx.AsyncBaseTransport | None = None):
        self.cfg = cfg
        self._client = httpx.AsyncClient(
            base_url=cfg.base_url,
            timeout=httpx.Timeout(cfg.request_timeout_s, connect=5),
            transport=transport,
        )

    async def start(self) -> None:
        # Warm the model so the first user turn does not pay the load time.
        t = time.perf_counter()
        try:
            r = await self._client.post("/api/generate", json={
                "model": self.cfg.model, "prompt": "", "keep_alive": self.cfg.keep_alive,
                "options": self.cfg.options,
            })
        except httpx.HTTPError as e:
            raise EngineError(f"Cannot reach Ollama at {self.cfg.base_url}: {e}") from e
        if r.status_code != 200:
            raise EngineError(f"Ollama could not load '{self.cfg.model}': {_error_text(r)}")
        log.info("ollama model %s loaded in %.2fs", self.cfg.model, time.perf_counter() - t)

    async def stop(self) -> None:
        await self._client.aclose()

    async def status(self) -> EngineStatus:
        try:
            r = await self._client.get("/api/ps")
            r.raise_for_status()
            loaded = [m for m in r.json().get("models", []) if m.get("name") == self.cfg.model]
        except httpx.HTTPError as e:
            return EngineStatus(self.name, False, f"Ollama unreachable: {e}")
        if not loaded:
            return EngineStatus(self.name, False, f"{self.cfg.model} not loaded")
        size_gb = loaded[0].get("size", 0) / 2**30
        return EngineStatus(self.name, True, f"{self.cfg.model} ({size_gb:.1f} GB)", memory_gb=round(size_gb, 2))

    async def stream_chat(self, messages: list[ChatMessage]) -> AsyncIterator[str]:
        body = {
            "model": self.cfg.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "stream": True,
            "think": False,
            "keep_alive": self.cfg.keep_alive,
            "options": self.cfg.options,
        }
        t0 = time.perf_counter()
        first = None
        # Leaving this generator early (cancellation / aclose) closes the HTTP stream,
        # which makes Ollama abort generation.
        try:
            async with self._client.stream("POST", "/api/chat", json=body) as r:
                if r.status_code != 200:
                    await r.aread()
                    raise EngineError(f"Ollama chat failed: {_error_text(r)}")
                async for line in r.aiter_lines():
                    if not line:
                        continue
                    chunk = json.loads(line)
                    if "error" in chunk:
                        raise EngineError(f"Ollama error: {chunk['error']}")
                    text = chunk.get("message", {}).get("content", "")
                    if text:
                        if first is None:
                            first = time.perf_counter() - t0
                        yield text
                    if chunk.get("done"):
                        n, dur = chunk.get("eval_count", 0), chunk.get("eval_duration", 0)
                        log.info("llm first_token=%.2fs total=%.2fs tokens=%d tok/s=%.1f",
                                 first or 0, time.perf_counter() - t0, n, n / (dur / 1e9) if dur else 0)
        except httpx.HTTPError as e:
            raise EngineError(f"Ollama request failed: {e}") from e


def _error_text(r: httpx.Response) -> str:
    try:
        return r.json().get("error", r.text)
    except ValueError:
        return r.text or f"HTTP {r.status_code}"
