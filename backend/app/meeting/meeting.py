"""Meeting state: participants with independent LLM context, plus one shared transcript.

Phase 1 runs one AI participant, but nothing here assumes that, so a meeting orchestrator can
later add participants and decide who speaks.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone

from pydantic import BaseModel, Field

from ..engines.base import ChatMessage
from ..personas.models import Persona
from ..personas.prompt import build_system_prompt

USER_ID = "user"


def _now() -> datetime:
    return datetime.now(timezone.utc)


class TranscriptEntry(BaseModel):
    id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    speaker_id: str  # "user" or a persona id
    speaker_name: str
    text: str
    at: datetime = Field(default_factory=_now)
    interrupted: bool = False


@dataclass
class Participant:
    persona: Persona
    history: list[ChatMessage] = field(default_factory=list)

    @property
    def id(self) -> str:
        return self.persona.id

    def llm_messages(self) -> list[ChatMessage]:
        """System prompt + the most recent `max_turns` user/assistant exchanges."""
        keep = self.persona.history.max_turns * 2
        recent = self.history[-keep:]
        # Never start the window with an assistant reply that has lost its question.
        while recent and recent[0].role != "user":
            recent = recent[1:]
        return [ChatMessage("system", build_system_prompt(self.persona)), *recent]


@dataclass
class Meeting:
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    started_at: datetime = field(default_factory=_now)
    participants: dict[str, Participant] = field(default_factory=dict)
    transcript: list[TranscriptEntry] = field(default_factory=list)

    def add_participant(self, persona: Persona) -> Participant:
        p = Participant(persona)
        self.participants[p.id] = p
        return p
