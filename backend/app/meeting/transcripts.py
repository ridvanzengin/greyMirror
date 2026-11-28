"""Transcript persistence: data/transcripts/<meeting_id>.jsonl, one entry per line.

The first line is a header with meeting metadata; every following line is a TranscriptEntry.
Append-only, so a crash loses at most the line being written.
"""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path

from pydantic import BaseModel

from .meeting import Meeting, TranscriptEntry

log = logging.getLogger(__name__)
_ID_RE = re.compile(r"^[a-f0-9]{12}$")


class TranscriptSummary(BaseModel):
    meeting_id: str
    started_at: str
    participants: list[dict]
    entries: int


class TranscriptStore:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, meeting_id: str) -> Path | None:
        return self.root / f"{meeting_id}.jsonl" if _ID_RE.match(meeting_id) else None

    def append(self, meeting: Meeting, entry: TranscriptEntry) -> None:
        path = self._path(meeting.id)
        if not path.exists():
            header = {"meeting_id": meeting.id, "started_at": meeting.started_at.isoformat(),
                      "participants": [{"id": p.id, "name": p.persona.name}
                                       for p in meeting.participants.values()]}
            path.write_text(json.dumps(header) + "\n", encoding="utf-8")
        with path.open("a", encoding="utf-8") as f:
            f.write(entry.model_dump_json() + "\n")

    def list(self) -> list[TranscriptSummary]:
        out = []
        for path in self.root.glob("*.jsonl"):
            try:
                lines = path.read_text(encoding="utf-8").splitlines()
                header = json.loads(lines[0])
                out.append(TranscriptSummary(**header, entries=len(lines) - 1))
            except (ValueError, IndexError, TypeError) as e:
                log.warning("skipping transcript %s: %s", path.name, e)
        return sorted(out, key=lambda s: s.started_at, reverse=True)

    def get(self, meeting_id: str) -> list[TranscriptEntry] | None:
        path = self._path(meeting_id)
        if path is None or not path.exists():
            return None
        lines = path.read_text(encoding="utf-8").splitlines()[1:]
        return [TranscriptEntry.model_validate_json(line) for line in lines if line.strip()]
