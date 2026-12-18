"""Regularization images: the same people and prompts without the trigger, rendered by the base model without the
LoRA, trained as kohya's is_reg subset so the concept (or character) stays tied to the trigger (real run 2026-12-04:
the no-trigger grid row wore the outfit)."""
import json

import pytest

from chargen.models import Candidate, ConceptBible, Project, RunOptions, Shot
from chargen.workflow import find_node, node_titles
from tests.conftest import png_bytes


def _shot(sid="s001", caption="1girl, solo, suitcpt, smile, standing, park", path="shots/x.png"):
    s = Shot(id=sid, framing="full_body", angle="front", pose="standing", expression="smile", background="park",
             tags_caption=caption, nl_caption="A woman wears the suitcpt in a park.")
    s.candidates = [Candidate(id="c", seed=0, status="done", path=path)]
    s.approved = "c"
    return s


def test_reg_caption_drops_only_the_trigger():
    from chargen.regularize import reg_caption
    p = Project(name="x", bible=ConceptBible(trigger="SuitCpt"))
    assert reg_caption(p, _shot()) == "1girl, solo, smile, standing, park"
    assert reg_caption(p, _shot(caption="1girl, suitcpt suit, smile")) == "1girl, suitcpt suit, smile"


def test_reg_job_is_stable_per_shot():
    from chargen.export import target_size
    from chargen.regularize import reg_job
    p = Project(name="x", bible=ConceptBible(trigger="suitcpt"), options=RunOptions(seed=3))
    a, b = reg_job(p, _shot(), (900, 1400)), reg_job(p, _shot(), (900, 1400))
    assert a == b and a["prompt"].startswith("masterpiece, best quality, score_7, safe, 1girl, solo, smile")
    assert a["size"] == list(target_size(900, 1400)) and a["seed"] != reg_job(p, _shot("s002"), (900, 1400))["seed"]


def test_reg_workflow_has_no_lora(workflows):
    from chargen.regularize import reg_workflow
    wf = reg_workflow(workflows.test, {"prompt": "1girl", "negative": "bad", "model": "anima.safetensors",
                                       "seed": 7, "size": [832, 1216]})
    assert "IN_LORA" not in node_titles(wf).values()
    sampler = wf[find_node(wf, "IN_SEED")]["inputs"]
    assert sampler["model"][0] == find_node(wf, "IN_MODEL") and sampler["seed"] == 7
    assert wf[find_node(wf, "IN_PROMPT")]["inputs"]["text"] == "1girl"


def test_reg_subset_in_the_toml(tmp_path):
    from chargen.regularize import with_reg_subset
    base = "[general]\nx = 1\n\n[[datasets]]\nbatch_size = 1\n\n  [[datasets.subsets]]\n  num_repeats = 10\n"
    one = with_reg_subset(base, tmp_path / "reg", 10)
    assert "is_reg = true" in one and one.count("[[datasets.subsets]]") == 2
    assert with_reg_subset(one, tmp_path / "reg", 10) == one  # idempotent: replaced, not appended
    assert with_reg_subset(one, None, 10) == base  # switched off: the user's own edits above stay


@pytest.fixture
def exported(store, pipeline):
    store.create_concept("suit", "outfit", [("a.png", png_bytes())])
    store.update("suit", lambda p: setattr(p.bible, "trigger", "suitcpt"))
    shots = [_shot("s001", path="shots/s001.png"), _shot("s002", caption="1boy, solo, suitcpt, sitting, cafe",
                                                         path="shots/s002.png")]
    for s in shots:
        store.path("suit", s.approved_path()).parent.mkdir(exist_ok=True)
        store.path("suit", s.approved_path()).write_bytes(png_bytes((60, 90)))
    store.update("suit", lambda p: setattr(p, "shots", shots))
    return "suit"


def test_pipeline_renders_missing_reg_images_once(pipeline, store, fake_comfy, exported):
    _export(store, exported)
    done = pipeline.render_reg_images(exported)
    assert [sid for sid, _ in done] == ["s001", "s002"] and len(fake_comfy.runs) == 2
    assert all("IN_LORA" not in node_titles(wf).values() for wf in fake_comfy.runs)
    meta = json.loads(store.path(exported, "reg/s002.json").read_text(encoding="utf-8"))
    assert meta["caption"] == "1boy, solo, sitting, cafe" and store.path(exported, "reg/s002.png").exists()
    pipeline.render_reg_images(exported)
    assert len(fake_comfy.runs) == 2  # cached
    store.update(exported, lambda p: setattr(p.shots[1], "tags_caption", "1boy, solo, suitcpt, sitting, bar"))
    _export(store, exported)
    pipeline.render_reg_images(exported)
    assert len(fake_comfy.runs) == 3  # the caption changed (and was exported): rendered again


def test_reg_rendering_reports_progress_and_stops(pipeline, store, fake_comfy, exported):
    _export(store, exported)
    seen = []
    with pytest.raises(InterruptedError):
        pipeline.render_reg_images(exported, progress=lambda n, total: seen.append((n, total)),
                                   should_stop=lambda: len(fake_comfy.runs) == 1)
    assert seen == [(0, 2), (1, 2)] and len(fake_comfy.runs) == 1


def _export(store, name):
    from chargen.export import export_dataset
    store.update(name, lambda p: [setattr(s, "nl_caption", "x") for s in p.shots])
    return export_dataset(store, name)


def test_reg_set_is_the_exported_dataset(pipeline, store, fake_comfy, exported):
    """Review: the set came from the live project; a shot re-approved after export had an empty caption."""
    _export(store, exported)
    store.update(exported, lambda p: setattr(p.shots[0], "rejected", True))  # after the export: still trained
    assert [sid for sid, _ in pipeline.render_reg_images(exported)] == ["s001", "s002"]
    store.update(exported, lambda p: setattr(p.shots[1], "tags_caption", ""))  # re-approved, not captioned yet
    with pytest.raises(Exception, match="export the dataset again"):
        pipeline.render_reg_images(exported)


def test_reg_uses_the_test_pages_model_and_escapes_weights(pipeline, store, fake_comfy, exported):
    def apply(p):
        p.grid.model, p.grid.negative = "anima-other.safetensors", "ugly"
        p.shots[0].tags_caption = "1girl, solo, suitcpt, hood (clothing)"
    store.update(exported, apply)
    _export(store, exported)
    done = dict(pipeline.render_reg_images(exported))
    wf = fake_comfy.runs[0]
    assert wf[find_node(wf, "IN_MODEL")]["inputs"]["unet_name"] == "anima-other.safetensors"
    assert wf[find_node(wf, "IN_NEGATIVE")]["inputs"]["text"] == "ugly"
    assert wf[find_node(wf, "IN_PROMPT")]["inputs"]["text"].endswith(r"hood \(clothing\)")
    assert done["s001"] == "safe, 1girl, solo, hood (clothing)"  # as the tagger wrote it, after the rating


def test_a_corrupt_sidecar_is_rendered_again(pipeline, store, fake_comfy, exported):
    _export(store, exported)
    pipeline.render_reg_images(exported)
    store.path(exported, "reg/s001.json").write_text("{", encoding="utf-8")
    pipeline.render_reg_images(exported)
    assert len(fake_comfy.runs) == 3


def test_reg_caption_drops_cast_character_triggers():
    from chargen.models import Person
    from chargen.regularize import reg_caption
    p = Project(name="x", bible=ConceptBible(concept_type="action", people=2, trigger="XyzPiggyback"))
    s = _shot(caption="1boy, 1girl, xyzpiggyback, rikachan, short hair, park")
    s.cast = [Person(gender="1boy"), Person(gender="1girl", character="Rika", trigger="RikaChan")]
    assert reg_caption(p, s) == "1boy, 1girl, short hair, park"


def test_reg_prompt_and_caption_carry_the_rating(pipeline, store, fake_comfy, exported):
    from chargen.rating import quality
    store.update(exported, lambda p: setattr(p, "rating", "explicit"))
    _export(store, exported)
    items = pipeline.render_reg_images(exported)
    assert items and all(caption.startswith("explicit, ") for _, caption in items)
    prompts = [wf[find_node(wf, "IN_PROMPT")]["inputs"]["text"] for wf in fake_comfy.runs]
    assert prompts and all(x.startswith(quality("explicit") + ", ") for x in prompts)


def test_a_safe_projects_reg_cache_key_is_unchanged(store, exported):
    from chargen.regularize import reg_job
    p = store.load(exported)
    job = reg_job(p, p.shots[0], (832, 1216))
    assert job["caption"] == "1girl, solo, smile, standing, park"  # no rating in the key: cached images stay valid
    assert job["prompt"].startswith("masterpiece, best quality, score_7, safe, ")


def test_reg_follows_the_exported_rating_not_a_later_change(pipeline, store, fake_comfy, exported):
    # e.g. the rating changed while the training waited in the queue: reg must match the dataset it trains with
    from chargen.rating import quality
    store.update(exported, lambda p: setattr(p, "rating", "nsfw"))
    _export(store, exported)
    store.update(exported, lambda p: setattr(p, "rating", "safe"))
    items = pipeline.render_reg_images(exported)
    assert all(caption.startswith("nsfw, ") for _, caption in items)
    assert all(wf[find_node(wf, "IN_PROMPT")]["inputs"]["text"].startswith(quality("nsfw") + ", ")
               for wf in fake_comfy.runs)


def test_an_export_from_before_ratings_gets_reg_captions_without_one(pipeline, store, fake_comfy, exported):
    _export(store, exported)
    (store.dir(exported) / "dataset" / "export.json").unlink()  # as written before ratings: captions have none
    items = pipeline.render_reg_images(exported)
    assert items and not any(caption.startswith("safe") for _, caption in items)


def test_reg_workflow_drops_the_lora_behind_the_guidance_node(workflows):
    from chargen.regularize import reg_workflow
    wf = reg_workflow(workflows.moss_test, {"model": "m", "prompt": "p", "negative": "n", "seed": 1, "size": [64, 64]})
    assert all(n["class_type"] != "LoraLoaderModelOnly" for n in wf.values())
    guide = next(n for n in wf.values() if n["class_type"] == "SkipLayerGuidanceDiTSimple")
    assert guide["inputs"]["model"] == [find_node(wf, "IN_MODEL"), 0]
    assert "IN_LORA" in node_titles(workflows.moss_test).values()  # the template itself is unchanged


def test_reg_images_render_with_the_models_template(pipeline, store, fake_comfy, exported):
    store.update(exported, lambda p: setattr(p.grid, "model", "hassakuMoss2.safetensors"))
    _export(store, exported)
    pipeline.render_reg_images(exported)
    classes = {n["class_type"] for n in fake_comfy.runs[0].values()}
    assert "EmptyFlux2LatentImage" in classes and "LoraLoaderModelOnly" not in classes
    assert fake_comfy.runs[0][find_node(fake_comfy.runs[0], "IN_MODEL")]["inputs"]["unet_name"] == \
        "hassakuMoss2.safetensors"


def test_template_falls_back_to_anima(pipeline, workflows):
    assert pipeline._template("hassakuMoss2.safetensors") is pipeline.wf.moss_test
    assert pipeline._template("anima-base-v1.0.safetensors") is pipeline.wf.test
    assert pipeline._template("flux1-dev.safetensors") is pipeline.wf.test
