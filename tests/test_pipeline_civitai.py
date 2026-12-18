"""Pipeline.prepare_civitai: the checks and the folder to upload from."""
import json

import pytest
from PIL import Image

from chargen import civitai
from chargen.models import CivitaiFields, Tag
from chargen.pipeline import PipelineError
from tests.conftest import png_bytes
from tests.test_civitai import cell, comfy_png, safetensors
from chargen.models import ChosenLora


@pytest.fixture
def hero(store):
    """A trained character with a chosen epoch and three finished test images (the last without the trigger)."""
    store.create("hero", "h.png", png_bytes((64, 64)))
    d = store.dir("hero")
    (d / "lora").mkdir()
    (d / "test").mkdir()
    (d / "lora" / "run.json").write_text(json.dumps({"run_id": "r1", "name": "herochr", "backend": "anima",
                                                     "model": "anima-base-v1.0.safetensors", "trigger": "herochr"}))
    safetensors(d / "lora" / "herochr-000002_comfy.safetensors", {}, b"weights")
    for cid in ("t1", "t2", "t3"):
        comfy_png(d / "test" / f"{cid}.png")

    def apply(p):
        p.bible.trigger = "herochr"
        p.lora = ChosenLora(run_id="r1", epoch="000002", backend="anima", model="anima-base-v1.0.safetensors",
                            strength=0.9, trigger="herochr")
        p.grid.cells = [cell("t1", 0), cell("t2", 1), cell("t3", 2, text="1girl, smile")]
    store.update("hero", apply)
    return "hero"


def files(store, name="hero"):
    return sorted(f.name for f in (store.dir(name) / "civitai").iterdir())


def test_prepare_writes_the_lora_and_clean_images(pipeline, store, hero):
    pipeline.prepare_civitai(hero)
    assert files(store) == ["01.png", "02.png", "herochr.safetensors"]
    out = store.dir(hero) / "civitai"
    assert (out / "herochr.safetensors").read_bytes().endswith(b"weights")
    with Image.open(out / "01.png") as im:
        assert list(im.info) == ["parameters"] and im.info["parameters"].startswith("1girl, herochr, smile <lora:herochr:0.9>")
    p = store.load(hero)
    assert p.civitai.prepared == civitai.fingerprint(p, pipeline.civitai_fields(hero, p))


def test_prepare_again_drops_images_no_longer_chosen(pipeline, store, hero):
    pipeline.prepare_civitai(hero)
    store.update(hero, lambda p: setattr(p.civitai, "images", ["t3"]))
    p = store.load(hero)
    assert p.civitai.prepared != civitai.fingerprint(p, pipeline.civitai_fields(hero, p))  # out of date
    pipeline.prepare_civitai(hero)
    assert files(store) == ["01.png", "herochr.safetensors"]


def test_without_images_the_lora_alone_is_prepared(pipeline, store, hero):
    store.update(hero, lambda p: setattr(p.civitai, "images", []))
    pipeline.prepare_civitai(hero)
    assert files(store) == ["herochr.safetensors"]


def test_image_choice_of_an_older_training_falls_back_to_the_default(pipeline, store, hero):
    store.update(hero, lambda p: setattr(p.civitai, "images", ["gone"]))
    assert civitai.chosen_images(store.load(hero)) == ["t1", "t2"]


@pytest.mark.parametrize("change, message", [
    (lambda p: setattr(p, "lora", None), "no epoch chosen"),
    (lambda p: setattr(p.lora, "run_id", "r0"), "older training"),
    (lambda p: setattr(p.lora, "epoch", "000004"), "missing"),
    (lambda p: setattr(p.training, "status", "running"), "training is queued or running"),
    (lambda p: setattr(p.lora, "backend", "other"), "base model"),
    (lambda p: (setattr(p, "rating", "explicit"), p.bible.tags.append(Tag(name="loli", category="other"))), "adults only"),
])
def test_checks_refuse(pipeline, store, hero, change, message):
    store.update(hero, change)
    with pytest.raises(PipelineError, match=message):
        pipeline.prepare_civitai(hero)
    assert not (store.dir(hero) / "civitai").exists()


@pytest.mark.parametrize("field, value", [("name", "Schoolgirl"), ("tags", ["loli"]), ("description", "a young girl"),
                                          ("notes", "a young girl")])
def test_minor_words_in_the_fields_block_an_adult_project(pipeline, store, hero, field, value):
    fields = CivitaiFields(**{"name": "Hero", "version": "v1", field: value})
    store.update(hero, lambda p: setattr(p.civitai, "fields", fields))
    pipeline.prepare_civitai(hero)  # a safe project may say so
    store.update(hero, lambda p: setattr(p, "rating", "nsfw"))
    with pytest.raises(PipelineError, match="adults only"):
        pipeline.prepare_civitai(hero)


def test_a_failure_keeps_the_old_folder(pipeline, store, hero):
    pipeline.prepare_civitai(hero)
    before = store.load(hero).civitai.prepared
    (store.dir(hero) / "test" / "t2.png").unlink()
    with pytest.raises(PipelineError, match="could not prepare"):
        pipeline.prepare_civitai(hero)
    assert files(store) == ["01.png", "02.png", "herochr.safetensors"] and store.load(hero).civitai.prepared == before
    assert [d.name for d in store.dir(hero).iterdir() if d.name.startswith("civitai")] == ["civitai"]


# ---------- findings of the review ----------
def _minor(p):
    p.bible.tags.append(Tag(name="loli", category="other"))


@pytest.mark.parametrize("trained_as", [
    lambda p: setattr(p.lora, "rating", "explicit"),
    lambda p: setattr(p.grid.cells[2], "text", "masterpiece, explicit, 1girl"),
])
def test_lowering_the_rating_after_training_does_not_lift_the_guard(pipeline, store, hero, trained_as):
    store.update(hero, _minor)
    pipeline.prepare_civitai(hero)  # trained and tested as safe
    store.update(hero, trained_as)
    with pytest.raises(PipelineError, match="adults only"):
        pipeline.prepare_civitai(hero)
    assert pipeline.civitai_fields(hero, store.load(hero)).mature


def test_the_trained_trigger_is_checked_itself(pipeline, store, hero):
    def apply(p):
        p.rating, p.lora.trigger = "explicit", "loli_hero"
        p.civitai.fields = CivitaiFields(name="Hero", version="v1", trigger_words=["hero"], description="x")
    store.update(hero, apply)
    with pytest.raises(PipelineError, match="adults only"):
        pipeline.prepare_civitai(hero)


def test_a_file_held_for_a_moment_is_waited_for(pipeline, store, hero, monkeypatch):
    real, calls = civitai.os.replace, []

    def busy(a, b):
        calls.append(a)
        if len(calls) == 1:
            raise PermissionError(5, "Access is denied")
        return real(a, b)
    monkeypatch.setattr(civitai.os, "replace", busy)
    civitai.write_files(store.dir(hero), store.dir(hero) / "lora" / "herochr-000002_comfy.safetensors", "herochr", [])
    assert files(store) == ["herochr.safetensors"] and len(calls) == 2


def test_the_old_folder_comes_back_after_a_crash_between_the_renames(pipeline, store, hero):
    pipeline.prepare_civitai(hero)
    d = store.dir(hero)
    (d / "civitai").rename(d / "civitai.old-1")
    (d / "test" / "t2.png").unlink()
    with pytest.raises(PipelineError):
        pipeline.prepare_civitai(hero)
    assert files(store) == ["01.png", "02.png", "herochr.safetensors"]


def test_a_project_deleted_meanwhile_is_a_plain_error(pipeline, store, hero, monkeypatch):
    real = civitai.write_files

    def gone(*a):
        real(*a)
        store.delete(hero)
    monkeypatch.setattr(civitai, "write_files", gone)
    with pytest.raises(PipelineError, match="could not prepare"):
        pipeline.prepare_civitai(hero)


def test_choosing_an_epoch_records_what_it_was_trained_as(pipeline, store, hero):
    run = store.dir(hero) / "lora" / "run.json"
    run.write_text(json.dumps(json.loads(run.read_text()) | {"rating": "nsfw", "epochs": 20}))
    (store.dir(hero) / "lora" / "herochr_comfy.safetensors").write_bytes(b"x" * 20)
    pipeline.choose_lora(hero, "final", 1.0)
    p = store.load(hero)
    assert p.lora.rating == "nsfw" and p.lora.epochs == 20
    p.training.status, p.training.epochs = "done", 10  # the page's last training; a later one ran in the terminal
    assert civitai.suggest(p).epochs == 20
    run.write_text(json.dumps(json.loads(run.read_text()) | {"rating": 5, "epochs": "many"}))  # edited by hand
    pipeline.choose_lora(hero, "final", 1.0)
    assert store.load(hero).lora.rating == "" and store.load(hero).lora.epochs is None
