import json

from app.main import seed_personas


def _seed(d, *ids):
    d.mkdir(exist_ok=True)
    for i in ids:
        (d / f"{i}.json").write_text(json.dumps({"id": i}))


def test_new_bundled_personas_reach_existing_installs(tmp_path):
    seeds, target = tmp_path / "seeds", tmp_path / "personas"
    _seed(seeds, "maya")
    seed_personas(target, seeds)
    assert (target / "maya.json").exists()
    _seed(seeds, "daniel")
    seed_personas(target, seeds)
    assert (target / "daniel.json").exists()


def test_deleted_or_edited_personas_are_left_alone(tmp_path):
    seeds, target = tmp_path / "seeds", tmp_path / "personas"
    _seed(seeds, "maya", "leo")
    seed_personas(target, seeds)
    (target / "maya.json").unlink()
    (target / "leo.json").write_text('{"id": "leo", "name": "edited"}')
    seed_personas(target, seeds)
    assert not (target / "maya.json").exists()
    assert "edited" in (target / "leo.json").read_text()


def test_install_from_before_the_marker_keeps_its_files(tmp_path):
    seeds, target = tmp_path / "seeds", tmp_path / "personas"
    _seed(seeds, "maya", "grace")
    target.mkdir()
    (target / "maya.json").write_text('{"id": "maya", "name": "mine"}')
    seed_personas(target, seeds)
    assert "mine" in (target / "maya.json").read_text()
    assert (target / "grace.json").exists()
