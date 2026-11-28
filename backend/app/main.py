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
from .engines.registry import build_engines
from .meeting.transcripts import TranscriptStore
from .personas.store import PersonaStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger(__name__)
SEED_DIR = BACKEND_DIR / "seed"


def seed_personas(target: Path) -> None:
    """Copy the bundled example personas into an empty persona folder (first run only)."""
    target.mkdir(parents=True, exist_ok=True)
    if any(target.glob("*.json")):
        return
    for f in (SEED_DIR / "personas").glob("*.json"):
        shutil.copy(f, target / f.name)
        log.info("seeded persona %s", f.stem)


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
        return
    for avatar in app.state.avatars.list():
        try:
            await prepare_avatar(app, avatar.id)
        except Exception as e:  # one bad avatar must not stop the others
            log.error("could not prepare avatar %s: %s", avatar.id, e)


app = FastAPI(title="greyMirror", lifespan=lifespan)
app.include_router(library_router)
app.include_router(conversation_router)


@app.get("/api/health")
async def health(request: Request):
    statuses = await request.app.state.engines.statuses()
    return {"ok": all(s.ready for s in statuses), "engines": [asdict(s) for s in statuses]}


@app.get("/api/voices")
async def voices(request: Request):
    return [asdict(v) for v in request.app.state.engines.tts.voices()]
