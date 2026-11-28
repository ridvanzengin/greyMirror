"""Turn a persona into the LLM system prompt."""
from __future__ import annotations

from .models import Persona

# Rules that apply to every character because replies are spoken on a video call.
SPOKEN_STYLE = (
    "You are on a live video call, so everything you write is spoken aloud. "
    "Reply the way a person talks: usually one to three short sentences, natural and conversational. "
    "Never use markdown, bullet points, headings, emojis, or stage directions. "
    "Stay in character for the whole conversation."
)


def build_system_prompt(p: Persona) -> str:
    parts = [f"You are {p.name}."]
    if p.role:
        parts.append(f"Your role or expertise: {p.role}.")
    if p.description:
        parts.append(p.description)
    if p.personality_traits:
        parts.append("Your personality: " + ", ".join(p.personality_traits) + ".")
    if p.background:
        parts.append(f"Your background: {p.background}")
    if p.communication_style:
        parts.append(f"How you communicate: {p.communication_style}")
    parts.append(SPOKEN_STYLE)
    if p.system_instructions:
        parts.append(p.system_instructions)
    return "\n\n".join(parts)
