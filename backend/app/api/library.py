"""HTTP routes for the persona and avatar libraries."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request, Response, status
from fastapi.responses import FileResponse

from ..avatars import Avatar, AvatarLibrary
from ..personas.models import Persona, PersonaFields
from ..personas.store import PersonaNotFound, PersonaStore

router = APIRouter(prefix="/api")


def _store(request: Request) -> PersonaStore:
    return request.app.state.personas


def _avatars(request: Request) -> AvatarLibrary:
    return request.app.state.avatars


def _validate_refs(request: Request, fields: PersonaFields) -> None:
    """Reject voice / avatar ids that do not exist, so a persona never points at nothing."""
    engines = getattr(request.app.state, "engines", None)
    if fields.voice_id and engines is not None:
        if fields.voice_id not in {v.id for v in engines.tts.voices()}:
            raise HTTPException(422, f"unknown voice_id '{fields.voice_id}'")
    if fields.avatar_id and _avatars(request).get(fields.avatar_id) is None:
        raise HTTPException(422, f"unknown avatar_id '{fields.avatar_id}'")


def _not_found(persona_id: str) -> HTTPException:
    return HTTPException(404, f"persona '{persona_id}' not found")


# ---------------------------------------------------------------- personas
@router.get("/personas")
def list_personas(request: Request) -> list[Persona]:
    return _store(request).list()


@router.post("/personas", status_code=status.HTTP_201_CREATED)
def create_persona(fields: PersonaFields, request: Request) -> Persona:
    _validate_refs(request, fields)
    return _store(request).create(fields)


@router.get("/personas/{persona_id}")
def get_persona(persona_id: str, request: Request) -> Persona:
    try:
        return _store(request).get(persona_id)
    except PersonaNotFound:
        raise _not_found(persona_id)


@router.put("/personas/{persona_id}")
def update_persona(persona_id: str, fields: PersonaFields, request: Request) -> Persona:
    _validate_refs(request, fields)
    try:
        return _store(request).update(persona_id, fields)
    except PersonaNotFound:
        raise _not_found(persona_id)


@router.delete("/personas/{persona_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_persona(persona_id: str, request: Request) -> Response:
    try:
        _store(request).delete(persona_id)
    except PersonaNotFound:
        raise _not_found(persona_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post("/personas/{persona_id}/duplicate", status_code=status.HTTP_201_CREATED)
def duplicate_persona(persona_id: str, request: Request) -> Persona:
    try:
        return _store(request).duplicate(persona_id)
    except PersonaNotFound:
        raise _not_found(persona_id)


# ---------------------------------------------------------------- avatars
@router.get("/avatars")
def list_avatars(request: Request) -> list[Avatar]:
    return _avatars(request).list()


@router.get("/avatars/{avatar_id}/{kind}")
def avatar_file(avatar_id: str, kind: str, request: Request) -> FileResponse:
    if kind not in ("portrait", "idle", "talk"):
        raise HTTPException(404)
    path = _avatars(request).file(avatar_id, kind)
    if path is None:
        raise HTTPException(404, f"avatar '{avatar_id}' has no {kind} file")
    return FileResponse(path)
