"""FastAPI entry point.  Run:  uv run uvicorn app.main:app --port 8000"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from dataclasses import asdict

from fastapi import FastAPI, Request

from .config import load_config
from .engines.registry import build_engines

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


@asynccontextmanager
async def lifespan(app: FastAPI):
    cfg = load_config()
    engines = build_engines(cfg)
    app.state.config = cfg
    app.state.engines = engines
    await engines.start()
    yield
    await engines.stop()


app = FastAPI(title="greyMirror", lifespan=lifespan)


@app.get("/api/health")
async def health(request: Request):
    statuses = await request.app.state.engines.statuses()
    return {"ok": all(s.ready for s in statuses), "engines": [asdict(s) for s in statuses]}


@app.get("/api/voices")
async def voices(request: Request):
    return [asdict(v) for v in request.app.state.engines.tts.voices()]
