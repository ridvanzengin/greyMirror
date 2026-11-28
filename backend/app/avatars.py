"""Avatar library: data/avatars/<id>/avatar.json plus its media files.

An avatar is the visual identity a persona can use: a portrait (for tiles and previews), an
idle loop (shown while listening) and optionally a talking loop with gestures that MuseTalk
renders the lips over. Assets are produced offline with experiments/avatar_source/make_loops.py.
"""
from __future__ import annotations

import logging
import re
from pathlib import Path

from pydantic import BaseModel, Field, ValidationError

log = logging.getLogger(__name__)
_ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,63}$")


class Avatar(BaseModel):
    id: str
    name: str
    portrait: str = Field(description="file name inside the avatar folder")
    idle_video: str
    talk_video: str | None = Field(None, description="base loop the lips are rendered over while "
                                   "talking (same length as idle_video); defaults to idle_video")
    source: str = Field("", description="how the asset was produced, for licensing")
    license: str = ""


class AvatarLibrary:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def list(self) -> list[Avatar]:
        out = []
        for meta in sorted(self.root.glob("*/avatar.json")):
            try:
                a = Avatar.model_validate_json(meta.read_text(encoding="utf-8"))
            except (ValueError, ValidationError) as e:
                log.warning("skipping avatar %s: %s", meta.parent.name, e)
                continue
            if a.id != meta.parent.name:
                log.warning("skipping avatar %s: id %r does not match folder", meta.parent.name, a.id)
                continue
            out.append(a)
        return out

    def get(self, avatar_id: str) -> Avatar | None:
        return next((a for a in self.list() if a.id == avatar_id), None)

    def file(self, avatar_id: str, kind: str) -> Path | None:
        if not _ID_RE.match(avatar_id) or (a := self.get(avatar_id)) is None:
            return None
        name = {"portrait": a.portrait, "idle": a.idle_video, "talk": a.talk_video or a.idle_video}.get(kind)
        if not name:
            return None
        path = (self.root / avatar_id / name).resolve()
        # Keep file access inside the avatar folder even if avatar.json is edited by hand.
        if path.parent != (self.root / avatar_id).resolve() or not path.exists():
            return None
        return path
