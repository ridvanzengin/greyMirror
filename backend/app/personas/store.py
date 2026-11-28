"""File-based persona store: data/personas/<id>.json. No database until one is needed."""
from __future__ import annotations

import json
import logging
import os
import re
import tempfile
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

from pydantic import ValidationError

from .models import ID_PATTERN, Persona, PersonaFields

log = logging.getLogger(__name__)
_ID_RE = re.compile(ID_PATTERN)


class PersonaNotFound(KeyError):
    pass


class PersonaStore:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ reads
    def list(self) -> list[Persona]:
        out = []
        for path in self.root.glob("*.json"):
            try:
                out.append(self._read(path))
            except (ValueError, ValidationError) as e:  # a corrupt file must not break the library
                log.warning("skipping unreadable persona file %s: %s", path.name, e)
        return sorted(out, key=lambda p: p.name.lower())

    def get(self, persona_id: str) -> Persona:
        path = self._path(persona_id)
        if not path.exists():
            raise PersonaNotFound(persona_id)
        return self._read(path)

    # ------------------------------------------------------------------ writes
    def create(self, fields: PersonaFields) -> Persona:
        with self._lock:
            persona = Persona(id=self._new_id(fields.name), **fields.model_dump())
            self._write(persona)
            return persona

    def update(self, persona_id: str, fields: PersonaFields) -> Persona:
        with self._lock:
            current = self.get(persona_id)
            persona = Persona(id=current.id, created_at=current.created_at,
                              updated_at=datetime.now(timezone.utc), **fields.model_dump())
            self._write(persona)
            return persona

    def delete(self, persona_id: str) -> None:
        with self._lock:
            path = self._path(persona_id)
            if not path.exists():
                raise PersonaNotFound(persona_id)
            path.unlink()

    def duplicate(self, persona_id: str) -> Persona:
        src = self.get(persona_id)
        fields = PersonaFields(**src.model_dump(include=set(PersonaFields.model_fields)))
        fields.name = self._copy_name(src.name)
        return self.create(fields)

    # ------------------------------------------------------------------ helpers
    def _path(self, persona_id: str) -> Path:
        if not _ID_RE.match(persona_id):  # also blocks path traversal
            raise PersonaNotFound(persona_id)
        return self.root / f"{persona_id}.json"

    def _read(self, path: Path) -> Persona:
        return Persona.model_validate_json(path.read_text(encoding="utf-8"))

    def _write(self, persona: Persona) -> None:
        # Write to a temp file and rename, so a crash never leaves a half-written persona.
        data = json.dumps(persona.model_dump(mode="json"), indent=2, ensure_ascii=False)
        fd, tmp = tempfile.mkstemp(dir=self.root, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(data + "\n")
            os.replace(tmp, self._path(persona.id))
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise

    def _new_id(self, name: str) -> str:
        slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:40] or "persona"
        while True:
            pid = f"{slug}-{uuid.uuid4().hex[:6]}"
            if not (self.root / f"{pid}.json").exists():
                return pid

    def _copy_name(self, name: str) -> str:
        names = {p.name for p in self.list()}
        base = f"{name} (copy)"[:80]
        candidate, n = base, 2
        while candidate in names:
            candidate, n = f"{name} (copy {n})"[:80], n + 1
        return candidate
