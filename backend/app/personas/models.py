"""Persona schema. Stored as one JSON file per persona."""
from __future__ import annotations

from datetime import datetime, timezone

from pydantic import BaseModel, Field, field_validator

ID_PATTERN = r"^[a-z0-9][a-z0-9-]{0,63}$"


def _now() -> datetime:
    return datetime.now(timezone.utc)


class HistorySettings(BaseModel):
    max_turns: int = Field(20, ge=1, le=200, description="How many recent user/assistant turns the LLM sees")
    persist: bool = Field(True, description="Save conversation transcripts to disk")


class PersonaFields(BaseModel):
    """Everything the user edits."""
    name: str = Field(min_length=1, max_length=80)
    description: str = Field("", max_length=500)
    personality_traits: list[str] = Field(default_factory=list, max_length=20)
    background: str = Field("", max_length=4000)
    role: str = Field("", max_length=200)
    communication_style: str = Field("", max_length=1000)
    system_instructions: str = Field("", max_length=4000)
    voice_id: str | None = None
    avatar_id: str | None = None
    history: HistorySettings = Field(default_factory=HistorySettings)

    @field_validator("name")
    @classmethod
    def _strip_name(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("name must not be blank")
        return v

    @field_validator("personality_traits")
    @classmethod
    def _clean_traits(cls, v: list[str]) -> list[str]:
        out: list[str] = []
        for t in (t.strip() for t in v):
            if t and t.lower() not in (o.lower() for o in out):
                out.append(t[:60])
        return out


class Persona(PersonaFields):
    id: str = Field(pattern=ID_PATTERN)
    created_at: datetime = Field(default_factory=_now)
    updated_at: datetime = Field(default_factory=_now)
