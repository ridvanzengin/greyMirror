"""FastAPI entry point.  Run:  uv run uvicorn app.main:app --port 8000"""
from __future__ import annotations

import asyncio
import contextlib
import logging
import shutil
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, Request

from .api.conversation import prepare_avatar, router as conversation_router
from .api.library import router as library_router
from .avatars import AvatarLibrary
from .config import BACKEND_DIR, data_dir, load_config
from .engines.memory import system_summary
from .engines.registry import build_engines
from .meeting.transcripts import TranscriptStore
from .personas.store import PersonaStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger(__name__)
SEED_DIR = BACKEND_DIR / "seed"


def seed_personas(target: Path, seed_dir: Path | None = None) -> None:
    """Copy each bundled example persona into the persona folder once.

    `.seeded` lists the personas already offered, so new bundled personas reach existing installs,
    while one the user deleted or edited is never brought back or overwritten."""
    seed_dir = seed_dir or SEED_DIR / "personas"
    target.mkdir(parents=True, exist_ok=True)
    marker = target / ".seeded"
    seeded = set(marker.read_text(encoding="utf-8").split()) if marker.exists() else set()
    for f in sorted(seed_dir.glob("*.json")):
        if f.stem in seeded:
            continue
        if not (target / f.name).exists():
            shutil.copy(f, target / f.name)
            log.info("seeded persona %s", f.stem)
        seeded.add(f.stem)
    marker.write_text("\n".join(sorted(seeded)) + "\n", encoding="utf-8")


@asynccontextmanager
async def lifespan(app: FastAPI):
    cfg = load_config()
    root = data_dir()
    seed_personas(root / "personas")
    app.state.config = cfg
    app.state.personas = PersonaStore(root / "personas")
    app.state.avatars = AvatarLibrary(root / "avatars")
    app.state.transcripts = TranscriptStore(root / "transcripts")
    app.state.engines = build_engines(cfg)
    await app.state.engines.start()
    warmup = asyncio.create_task(prepare_all_avatars(app))
    yield
    warmup.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await warmup
    await app.state.engines.stop()


async def prepare_all_avatars(app: FastAPI) -> None:
    """Load every library avatar into the avatar engine so the first meeting starts animated.
    The first time an avatar is seen this analyses its idle video (minutes); later it is cached."""
    engines = app.state.engines
    if not engines.ready(engines.avatar):
        await log_memory(app)
        return
    for avatar in app.state.avatars.list():
        try:
            await prepare_avatar(app, avatar.id)
        except Exception as e:  # one bad avatar must not stop the others
            log.error("could not prepare avatar %s: %s", avatar.id, e)
    await log_memory(app)


async def log_memory(app: FastAPI) -> None:
    """One line with the memory of every engine, once everything is loaded."""
    parts = [f"{s.name}={s.memory_gb:.2f}GB" for s in await app.state.engines.statuses() if s.memory_gb is not None]
    m = system_summary()
    log.info("memory: %s backend(incl. TTS/VAD)=%.2fGB system available %.1f/%.1fGB",
             " ".join(parts), m["backend_gb"], m["system_available_gb"], m["system_total_gb"])


app = FastAPI(title="greyMirror", lifespan=lifespan)
app.include_router(library_router)
app.include_router(conversation_router)


@app.get("/api/health")
async def health(request: Request):
    statuses = await request.app.state.engines.statuses()
    return {"ok": all(s.ready for s in statuses), "engines": [asdict(s) for s in statuses],
            "memory": system_summary()}


@app.get("/api/voices")
async def voices(request: Request):
    return [asdict(v) for v in request.app.state.engines.tts.voices()]
