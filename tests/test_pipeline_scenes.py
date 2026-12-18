"""Queueing and rendering scenes: each person's chosen MOSS LoRA applied only inside their box."""
import json
import re
from types import SimpleNamespace

import pytest

from chargen.pipeline import AdultsOnlyError, PipelineError
from chargen.scenes import Scene, SceneLora, apply_preset
from chargen.settings import save_settings
from tests.conftest import png_bytes

LAYOUT = {"text_position": "suffix", "image_order": "raster", "source_tokens": "none"}


def _moss_project(store, name, trigger, run_id):
    store.create(name, "s.png", png_bytes((64, 64)))
    store.update(name, lambda p: setattr(p.bible, "trigger", trigger))
    lora = store.dir(name) / "lora"
    lora.mkdir()
    (lora / "run.json").write_text(json.dumps({"run_id": run_id, "name": trigger, "backend": "moss",
                                               "model": "hassakuMoss2.safetensors", "trigger": trigger}))
    for stem in (f"{trigger}-000001", trigger):
        (lora / f"{stem}.safetensors").write_bytes(b"lora")


@pytest.fixture
def cafe(pipeline, store, fake_comfy, tmp_path):
    """Rika and Natsume with a chosen MOSS epoch, the layout measured, a two-person table scene."""
    fake_comfy.folders = {"loras": [str(tmp_path / "loras")]}
    _moss_project(store, "Rika", "rikachr", "r1")
    _moss_project(store, "Natsume", "natsumechr", "r2")
    pipeline.choose_lora("Rika", "final", 1.0)
    pipeline.choose_lora("Natsume", "000001", 0.8)
    save_settings(store.root, {"layout": LAYOUT})
    s = apply_preset(Scene(name="cafe", prompt="two women at a cafe table", count=2), "table")
    s.slots[0].loras, s.slots[1].loras = [SceneLora(project="Rika")], [SceneLora(project="Natsume")]
    s.slots[0].caption, s.slots[1].caption = "rikachr drinks coffee", "drinks tea"
    pipeline.scenes.save(s)
    return "cafe"


def _regions(fake_comfy):
    node = next(n for n in fake_comfy.runs[-1].values() if n["class_type"] == "MossRegionalLora")
    return json.loads(node["inputs"]["regions"])["regions"]


def test_queue_and_render_a_scene(pipeline, fake_comfy, tmp_path, cafe):
    ids = pipeline.queue_scene(cafe)
    assert len(ids) == 2
    assert fake_comfy.runs == []  # queueing renders nothing and links nothing
    assert not (tmp_path / "loras" / "chargen").exists()
    pipeline.render_scene_image("scene:cafe", ids[0])
    img = pipeline.scenes.load(cafe).image(ids[0])
    assert img.status == "done" and (pipeline.scenes.image_dir(cafe) / img.path).exists()
    rika, natsume, table = _regions(fake_comfy)
    assert re.search(r"chargen.Rika.r1.rikachr\.safetensors$", rika["loras"][0]["lora"])
    assert rika["loras"][0]["weight"] == 1.0 and natsume["loras"][0]["weight"] == 0.8
    assert "natsumechr-000001" in natsume["loras"][0]["lora"] and "loras" not in table
    assert rika["caption"] == "rikachr drinks coffee"
    assert natsume["caption"] == "natsumechr, drinks tea"  # a caption without the trigger gets it
    assert (tmp_path / "loras" / "chargen" / "Rika" / "r1" / "rikachr.safetensors").exists()


def test_a_slot_strength_overrides_the_chosen_one(pipeline, fake_comfy, cafe):
    pipeline.scenes.update(cafe, lambda s: setattr(s.slots[1].loras[0], "strength", 0.5))
    pipeline.render_scene_image("scene:cafe", pipeline.queue_scene(cafe)[0])
    assert _regions(fake_comfy)[1]["loras"][0]["weight"] == 0.5


def test_unchanged_scene_requeues_nothing_changed_scene_replaces(pipeline, cafe):
    ids = pipeline.queue_scene(cafe)
    pipeline.render_scene_image("scene:cafe", ids[0])
    assert pipeline.queue_scene(cafe) == []  # same settings: still queued or done
    done = pipeline.scenes.load(cafe).image(ids[0]).path
    pipeline.scenes.update(cafe, lambda s: setattr(s, "prompt", "other"))
    assert len(pipeline.queue_scene(cafe)) == 2  # new settings: the old images go, with their files
    assert not (pipeline.scenes.image_dir(cafe) / done).exists()
    assert len(pipeline.scenes.load(cafe).images) == 2


def test_choosing_another_epoch_makes_images_stale(pipeline, cafe):
    pipeline.queue_scene(cafe)
    pipeline.choose_lora("Natsume", "final", 0.8)
    assert len(pipeline.queue_scene(cafe)) == 2


def test_a_scene_changed_while_queued_fails_its_image(pipeline, fake_comfy, cafe):
    ids = pipeline.queue_scene(cafe)
    pipeline.scenes.update(cafe, lambda s: setattr(s, "prompt", "other"))
    pipeline.render_scene_image("scene:cafe", ids[0])
    img = pipeline.scenes.load(cafe).image(ids[0])
    assert img.status == "failed" and "changed" in img.error and fake_comfy.runs == []


@pytest.mark.parametrize("break_it, message", [
    (lambda st, ps: st.update("Rika", lambda p: setattr(p, "lora", None)), "person 1 (Rika): no epoch chosen"),
    (lambda st, ps: ps.update("cafe", lambda s: setattr(s.slots[1], "loras", [])), "person 2 has no LoRA"),
    (lambda st, ps: ps.update("cafe", lambda s: setattr(s.slots[1].loras[0], "project", "Gone")),
     "person 2 (Gone): no such project"),
    (lambda st, ps: ps.update("cafe", lambda s: setattr(s.slots[1], "box", s.slots[0].box)), "contains"),
    (lambda st, ps: ps.update("cafe", lambda s: setattr(s, "slots", s.slots[:1])), "at least two people"),
])
def test_queue_refuses_with_the_slot_named(pipeline, store, cafe, break_it, message):
    break_it(store, pipeline.scenes)
    with pytest.raises(PipelineError, match=re.escape(message)):
        pipeline.queue_scene(cafe)


def test_an_anima_lora_is_refused(pipeline, store, cafe):
    store.update("Rika", lambda p: setattr(p.lora, "backend", "anima"))
    run = store.dir("Rika") / "lora" / "run.json"
    run.write_text(json.dumps(json.loads(run.read_text()) | {"backend": "anima"}))
    (store.dir("Rika") / "lora" / "rikachr_comfy.safetensors").write_bytes(b"c")
    with pytest.raises(PipelineError, match=re.escape("person 1 (Rika): its LoRA is an Anima LoRA; scenes need "
                                                      "MOSS-Image")):
        pipeline.queue_scene(cafe)


def test_missing_layout_values_are_refused(pipeline, store, cafe):
    save_settings(store.root, {})
    with pytest.raises(PipelineError, match="discover-layout"):
        pipeline.queue_scene(cafe)


def test_adults_only_guard_on_scenes(pipeline, store, cafe):
    store.update("Rika", lambda p: setattr(p, "rating", "nsfw"))
    pipeline.scenes.update(cafe, lambda s: setattr(s.slots[1], "caption", "a schoolgirl drinks tea"))
    with pytest.raises(AdultsOnlyError, match="schoolgirl"):
        pipeline.queue_scene(cafe)
    assert pipeline.scenes.load(cafe).images == []


def test_an_adult_scene_rating_also_guards(pipeline, cafe):
    pipeline.scenes.update(cafe, lambda s: (setattr(s, "rating", "explicit"),
                                           setattr(s, "prompt", "two schoolgirls at a table")))
    with pytest.raises(AdultsOnlyError):
        pipeline.queue_scene(cafe)


def test_the_rating_tag_goes_into_the_caption(pipeline, fake_comfy, cafe):
    pipeline.render_scene_image("scene:cafe", pipeline.queue_scene(cafe)[0])
    node = next(n for n in fake_comfy.runs[-1].values() if n["class_type"] == "MossRegionalLora")
    assert node["inputs"]["caption"].endswith("two women at a cafe table") and "safe" in node["inputs"]["caption"]
    assert node["inputs"]["text_position"] == "suffix"


def test_cancelled_scene_job_fails_its_image(pipeline, cafe):
    ids = pipeline.queue_scene(cafe)
    job = SimpleNamespace(fn=pipeline.render_scene_image, args=("scene:cafe", ids[0]), label="x")
    pipeline.cancelled(job)
    img = pipeline.scenes.load(cafe).image(ids[0])
    assert (img.status, img.error) == ("failed", "cancelled")


def test_a_cancelled_job_of_a_deleted_scene_is_ignored(pipeline, cafe):
    ids = pipeline.queue_scene(cafe)
    pipeline.scenes.delete(cafe)
    pipeline.cancelled(SimpleNamespace(fn=pipeline.render_scene_image, args=("scene:cafe", ids[0]), label="x"))
    pipeline.render_scene_image("scene:cafe", ids[0])  # nor does the job itself raise


def test_reconcile_scenes_fails_queued_images(pipeline, cafe):
    ids = pipeline.queue_scene(cafe)
    pipeline.render_scene_image("scene:cafe", ids[0])
    pipeline.reconcile_scenes()
    s = pipeline.scenes.load(cafe)
    assert s.image(ids[0]).status == "done" and s.image(ids[1]).status == "failed"



# ---------- review fixes ----------
def test_a_safe_project_in_an_adult_scene_is_checked_as_adult(pipeline, store, cafe):
    from chargen.models import Tag
    store.update("Natsume", lambda p: p.bible.tags.append(Tag(name="child", category="identity")))
    store.update("Rika", lambda p: setattr(p, "rating", "explicit"))
    with pytest.raises(AdultsOnlyError, match="Natsume"):
        pipeline.queue_scene(cafe)
    store.update("Rika", lambda p: setattr(p, "rating", "safe"))
    pipeline.scenes.update(cafe, lambda s: setattr(s, "rating", "nsfw"))
    with pytest.raises(AdultsOnlyError, match="Natsume"):
        pipeline.queue_scene(cafe)


def test_a_dataset_the_tagger_read_as_a_minor_is_refused_in_an_adult_scene(pipeline, store, cafe, monkeypatch):
    import chargen.pipeline as pl
    monkeypatch.setattr(pl, "dataset_items", lambda p: ["item"] if p.name == "Natsume" else [])
    monkeypatch.setattr("chargen.rating.item_minor_tags", lambda p, item: ["loli"])
    pipeline.queue_scene(cafe)  # a safe scene of safe projects: not checked
    pipeline.scenes.update(cafe, lambda s: setattr(s, "rating", "nsfw"))
    with pytest.raises(AdultsOnlyError, match="Natsume.*loli"):
        pipeline.queue_scene(cafe)


def test_the_scene_model_must_be_moss(pipeline, cafe):
    pipeline.scenes.update(cafe, lambda s: setattr(s, "model", "anima-base-v1.0.safetensors"))
    with pytest.raises(PipelineError, match="MOSS-Image base model"):
        pipeline.queue_scene(cafe)


def test_loras_of_different_bases_warn(pipeline, store, cafe):
    assert pipeline.scene_plan(cafe).warnings == []
    store.update("Natsume", lambda p: setattr(p.lora, "model", "moss-base.safetensors"))
    warnings = pipeline.scene_plan(cafe).warnings
    assert len(warnings) == 1 and "Natsume" in warnings[0] and "moss-base" in warnings[0]


def test_the_template_and_layout_are_in_the_key(pipeline, store, cafe):
    key = pipeline.scene_plan(cafe).key
    save_settings(store.root, {"layout": LAYOUT | {"image_order": "column"}})
    assert pipeline.scene_plan(cafe).key != key
    save_settings(store.root, {"layout": LAYOUT})
    pipeline.wf.moss_test["9"]["inputs"]["steps"] = 20
    assert pipeline.scene_plan(cafe).key != key


def test_requeue_keeps_only_the_current_seeds(pipeline, cafe):
    pipeline.queue_scene(cafe)
    pipeline.scenes.update(cafe, lambda s: (setattr(s, "seed", 1), setattr(s, "count", 1)))
    assert pipeline.queue_scene(cafe) == []  # seed 1 is still queued
    assert [i.seed for i in pipeline.scenes.load(cafe).images] == [1]
