import json
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.library import router
from app.avatars import AvatarLibrary
from app.engines.base import Voice
from app.main import SEED_DIR
from app.personas.models import Persona, PersonaFields
from app.personas.prompt import SPOKEN_STYLE, build_system_prompt
from app.personas.store import PersonaNotFound, PersonaStore


@pytest.fixture
def store(tmp_path):
    return PersonaStore(tmp_path / "personas")


def test_create_get_update_delete(store):
    p = store.create(PersonaFields(name="Ada Lovelace", personality_traits=["curious", " Curious ", ""]))
    assert p.id.startswith("ada-lovelace-")
    assert p.personality_traits == ["curious"]
    assert store.get(p.id) == p

    updated = store.update(p.id, PersonaFields(name="Ada", role="mathematician"))
    assert updated.role == "mathematician" and updated.created_at == p.created_at
    assert updated.updated_at > p.updated_at

    store.delete(p.id)
    with pytest.raises(PersonaNotFound):
        store.get(p.id)


def test_duplicate_gets_unique_name_and_id(store):
    p = store.create(PersonaFields(name="Maya", voice_id="af_heart"))
    c1, c2 = store.duplicate(p.id), store.duplicate(p.id)
    assert [c1.name, c2.name] == ["Maya (copy)", "Maya (copy 2)"]
    assert len({p.id, c1.id, c2.id}) == 3 and c1.voice_id == "af_heart"


def test_list_sorted_and_skips_corrupt_files(store):
    store.create(PersonaFields(name="zed"))
    store.create(PersonaFields(name="Amy"))
    (store.root / "broken.json").write_text("{not json")
    assert [p.name for p in store.list()] == ["Amy", "zed"]


@pytest.mark.parametrize("bad_id", ["../secrets", "a/b", "", "UPPER", "x" * 65])
def test_rejects_unsafe_ids(store, bad_id):
    with pytest.raises(PersonaNotFound):
        store.get(bad_id)


def test_blank_name_rejected():
    with pytest.raises(ValueError):
        PersonaFields(name="   ")


def test_seed_persona_is_valid():
    for f in (SEED_DIR / "personas").glob("*.json"):
        Persona.model_validate_json(f.read_text())


def test_system_prompt_includes_persona_and_spoken_rules():
    p = Persona(id="x", name="Maya", role="Designer", personality_traits=["warm", "witty"],
                background="Ten years in design.", system_instructions="Never discuss pricing.")
    prompt = build_system_prompt(p)
    assert prompt.startswith("You are Maya.")
    for part in ("Designer", "warm, witty", "Ten years in design.", SPOKEN_STYLE):
        assert part in prompt
    assert prompt.endswith("Never discuss pricing.")  # user instructions come last


# ---------------------------------------------------------------- API
@pytest.fixture
def client(tmp_path):
    app = FastAPI()
    app.include_router(router)
    app.state.personas = PersonaStore(tmp_path / "personas")
    app.state.avatars = AvatarLibrary(tmp_path / "avatars")
    app.state.engines = SimpleNamespace(tts=SimpleNamespace(voices=lambda: [Voice("af_heart", "Heart")]))
    av = tmp_path / "avatars" / "maya"
    av.mkdir(parents=True)
    (av / "portrait.png").write_bytes(b"png")
    (av / "idle.mp4").write_bytes(b"mp4")
    (av / "avatar.json").write_text(json.dumps(
        {"id": "maya", "name": "Maya", "portrait": "portrait.png", "idle_video": "idle.mp4"}))
    return TestClient(app)


def test_api_crud_roundtrip(client):
    r = client.post("/api/personas", json={"name": "Maya", "voice_id": "af_heart", "avatar_id": "maya"})
    assert r.status_code == 201
    pid = r.json()["id"]
    assert client.get(f"/api/personas/{pid}").json()["name"] == "Maya"
    assert client.put(f"/api/personas/{pid}", json={"name": "Maya 2"}).json()["name"] == "Maya 2"
    dup = client.post(f"/api/personas/{pid}/duplicate")
    assert dup.status_code == 201 and dup.json()["name"] == "Maya 2 (copy)"
    assert len(client.get("/api/personas").json()) == 2
    assert client.delete(f"/api/personas/{pid}").status_code == 204
    assert client.get(f"/api/personas/{pid}").status_code == 404


def test_api_rejects_unknown_voice_and_avatar(client):
    assert client.post("/api/personas", json={"name": "X", "voice_id": "nope"}).status_code == 422
    assert client.post("/api/personas", json={"name": "X", "avatar_id": "nope"}).status_code == 422
    assert client.post("/api/personas", json={"name": ""}).status_code == 422


def test_api_missing_persona_is_404(client):
    assert client.put("/api/personas/missing", json={"name": "X"}).status_code == 404
    assert client.delete("/api/personas/missing").status_code == 404
    assert client.post("/api/personas/missing/duplicate").status_code == 404


def test_api_avatars(client):
    assert [a["id"] for a in client.get("/api/avatars").json()] == ["maya"]
    assert client.get("/api/avatars/maya/portrait").content == b"png"
    assert client.get("/api/avatars/maya/other").status_code == 404
    assert client.get("/api/avatars/ghost/portrait").status_code == 404
