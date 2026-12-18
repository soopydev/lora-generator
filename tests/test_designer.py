"""Drawing a character design: prompts, the adults-only guard, the LoRAs on the card, and whatever happens meanwhile."""
import json
from types import SimpleNamespace

import pytest

from chargen.designs import Change, Design, DesignLora, Trait, build_prompt, differences, record, restore, trait_change, visible
from chargen.errors import AdultsOnlyError, PipelineError
from chargen.lora_catalog import Correction, entry_id
from chargen.models import ChosenLora
from chargen.workflow import find_node, node_titles
from tests.conftest import manage

HOOD, HAT = "hood.safetensors", "Anima\\hat.safetensors"
WAI, ANIMA = "waiIllustriousSDXL_v160.safetensors", "anima-base-v1.0.safetensors"
BOTH = {"illustrious": WAI, "anima": ANIMA}


@pytest.fixture
def root(tmp_path, fake_comfy):
    root, nodes = tmp_path / "loras", tmp_path / "nodes"
    words = nodes / "Tagger" / "models" / "wd-eva02-large-tagger-v3.csv"
    words.parent.mkdir(parents=True)
    words.write_text("tag_id,name,category,count\n1,red_hair,0,9\n2,green_eyes,0,9\n3,boots,0,9\n", encoding="utf-8")
    fake_comfy.folders = {"loras": [str(root)], "custom_nodes": [str(nodes)]}
    fake_comfy.loras, fake_comfy.checkpoints, fake_comfy.unets = [HOOD, HAT], ["other.safetensors", WAI], [ANIMA]
    manage(root, HOOD, model_name="Red hood", civitai={"trainedWords": ["redhood, red hood (style)"]})
    manage(root, HAT, model_name="Hats", base_model="Anima", civitai={"trainedWords": ["bighat"]})
    return root


@pytest.fixture
def designer(pipeline, root):
    d = Design(name="mira", traits=[Trait(group="hair", tag="red hair"), Trait(group="face", tag="green eyes")])
    record(d, "new")
    pipeline.designer.store.save(d)
    return pipeline.designer


def add(designer, file=HOOD, **fields):
    designer.change("mira", "added", lambda d: [designer.lora_of(entry_id(file))])
    if fields:
        designer.store.update("mira", lambda d: [setattr(d.lora(file), k, v) for k, v in fields.items()])


def mira(designer):
    return designer.store.load("mira")


def draw(designer, checkpoints=None, count=1, **kw):
    ids = designer.queue_render("mira", checkpoints or {"illustrious": WAI}, count, **kw)
    for i in ids:
        designer.render("design:mira", i)
    return [mira(designer).image(i) for i in ids]


def seen(designer, i):
    return differences(mira(designer), i, designer.words())


def renders(fake):
    return [wf for wf in fake.runs if "OUT_IMAGE" in node_titles(wf).values()]


def loaded(wf):
    return [(n["inputs"]["lora_name"], n["inputs"]["strength_model"]) for n in wf.values() if "lora_name" in n["inputs"]]


# ---------- prompts ----------
def test_prompts_of_both_families(designer):
    add(designer), add(designer, HAT)
    designer.change("mira", "x", lambda d: [trait_change(d, "outfit", "red hood (style)", "user"),
                                            trait_change(d, "body", "tall", "user")])
    d = mira(designer)
    prompt, negative = build_prompt(d, "illustrious")
    assert prompt == ("masterpiece, best quality, amazing quality, very aesthetic, general, 1girl, solo, redhood, tall, "
                      "green eyes, red hair, red hood \\(style\\), full body, standing, looking at viewer, white background")
    assert negative.endswith(", nsfw")
    prompt, negative = build_prompt(d, "anima")
    assert prompt.startswith("masterpiece, best quality, score_7, safe, 1girl, solo, bighat, tall, ")
    assert "redhood" not in prompt and "score_1" in negative
    d.rating = "nsfw"
    assert all("child" in build_prompt(d, f)[1] for f in BOTH) and ", nsfw, 1girl" in build_prompt(d, "illustrious")[0]


def test_a_lora_switched_off_is_not_in_the_prompt(designer):
    add(designer, on=False)
    assert "redhood" not in build_prompt(mira(designer), "illustrious")[0]


def test_somebody_else_in_the_scene(designer):
    d = mira(designer)
    d.scene = "sitting, 1boy"
    assert "solo" not in build_prompt(d, "anima")[0]


def test_the_trigger_is_not_said_twice(designer):
    add(designer, trigger="redhood, red hair")
    assert build_prompt(mira(designer), "illustrious")[0].count("red hair") == 1


@pytest.mark.parametrize("tag, scene, seen", [
    ("boots", "full body, standing", True), ("boots", "cowboy shot", False), ("skirt", "cowboy shot", True),
    ("skirt", "upper body", False), ("red hair", "portrait", True), ("chest tattoo", "portrait", False),
    ("boots", "portrait", False), ("choker", "close-up", True),
    ("boots", "", True)])
def test_visible(tag, scene, seen):
    assert visible(tag, scene) is seen


# ---------- rendering ----------
def test_both_families_with_the_same_seeds(designer, fake_comfy):
    add(designer, strength=0.6), add(designer, HAT)
    images = draw(designer, BOTH, count=2, seed=7)
    assert [(i.family, i.seed, i.status) for i in images] == [
        ("illustrious", 7, "done"), ("illustrious", 8, "done"), ("anima", 7, "done"), ("anima", 8, "done")]
    sdxl, _, anima, _ = renders(fake_comfy)
    assert loaded(sdxl) == [(HOOD, 0.6)] and loaded(anima) == [(HAT, 0.8)]
    text = lambda wf, title, key: wf[find_node(wf, title)]["inputs"][key]
    assert text(sdxl, "IN_CHECKPOINT", "ckpt_name") == WAI and text(anima, "IN_MODEL", "unet_name") == ANIMA
    assert text(sdxl, "IN_PROMPT", "text") == images[0].prompt and text(anima, "IN_SEED", "seed") == 7
    assert (text(anima, "IN_LATENT", "width"), text(anima, "IN_LATENT", "height")) == (832, 1216)
    assert all((designer.store.image_dir("mira") / i.path).exists() for i in images)
    assert mira(designer).checkpoints == BOTH


def test_without_loras(designer, fake_comfy):
    assert draw(designer)[0].status == "done" and loaded(renders(fake_comfy)[0]) == []


def test_the_ai_leaves_the_card_first(designer, fake_comfy):
    fake_comfy.llm.loaded = True
    draw(designer)
    assert fake_comfy.events == ["unload", "render", "tag"]


def test_what_the_tagger_did_not_see(designer):
    designer.change("mira", "x", lambda d: [trait_change(d, "outfit", "boots", "user"), trait_change(d, "outfit", "oddthing", "user")])
    (i,) = draw(designer)  # it reads silver hair, green eyes, ...
    assert "green eyes" in i.tags and i.flags == [] and seen(designer, i)[0] == ["red hair", "boots"]
    designer.change("mira", "x", lambda d: [Change(kind="scene", before={"text": d.scene}, after={"text": "portrait"})])
    assert seen(designer, draw(designer)[0])[0] == ["red hair"]


def test_without_the_taggers_word_list_nothing_is_flagged(designer, fake_comfy):
    del fake_comfy.folders["custom_nodes"]
    assert seen(designer, draw(designer)[0])[0] == []


def test_a_failed_tagger_pass_keeps_the_image(designer, pipeline, monkeypatch):
    def broken(uploaded):
        raise RuntimeError("no tagger")
    monkeypatch.setattr(pipeline, "_read_tags", broken)
    (i,) = draw(designer)
    assert i.status == "done" and i.flags == ["the tagger did not read this image"]


def test_an_image_is_drawn_as_it_was_asked_for(designer, fake_comfy):
    add(designer)
    (iid,) = designer.queue_render("mira", {"illustrious": WAI}, 1)
    designer.store.update("mira", lambda d: (setattr(d, "traits", []), setattr(d, "loras", [])))
    designer.render("design:mira", iid)
    assert loaded(renders(fake_comfy)[0]) == [(HOOD, 0.8)] and "red hair" in mira(designer).image(iid).prompt


def test_a_lora_that_is_gone_is_left_out_and_named(designer, fake_comfy, root):
    add(designer)
    fake_comfy.loras = [HAT]
    (root / HOOD).unlink()
    (i,) = draw(designer)
    assert i.status == "done" and loaded(renders(fake_comfy)[0]) == []
    assert "drawn without LoRA Red hood: it is not in ComfyUI any more" in i.flags
    assert any("Red hood is left out: it is not in ComfyUI any more" in w for w in designer.warnings(mira(designer)))


def test_own_loras_are_linked(designer, pipeline, store, project, fake_comfy, root, monkeypatch):
    file = store.root / "final.safetensors"
    file.write_bytes(b"lora")
    chosen = ChosenLora(run_id="r1", epoch="final", backend="anima", model="", strength=0.9, trigger="demochr", rating="safe")
    store.update(project, lambda p: setattr(p, "lora", chosen))
    monkeypatch.setattr(pipeline, "chosen_lora", lambda name, p=None: (file, None))
    add(designer, "project:demo")
    (i,) = draw(designer, {"anima": ANIMA})
    ((name, strength),) = loaded(renders(fake_comfy)[0])
    assert name.replace("\\", "/") == "chargen/demo/r1/final.safetensors" and strength == 0.9 and "demochr" in i.prompt
    assert (root / "chargen" / "demo" / "r1" / "final.safetensors").exists()


@pytest.mark.parametrize("checkpoints, count, message", [
    ({}, 1, "at least one"), ({"illustrious": "gone.safetensors"}, 1, "does not have gone"), ({"anima": ""}, 1, "Anima"),
    ({"pony": WAI}, 1, "no model family"), ({"anima": ANIMA}, 0, "1 to 8"), ({"anima": ANIMA}, 9, "1 to 8")])
def test_refused_renders(designer, checkpoints, count, message):
    with pytest.raises(PipelineError, match=message):
        designer.queue_render("mira", checkpoints, count)
    assert mira(designer).images == []


def test_the_checkpoint_to_start_with(designer):
    d, listed = mira(designer), ["other.safetensors", WAI]
    assert designer.checkpoint(d, "illustrious", listed) == WAI and designer.checkpoint(d, "illustrious", []) == WAI
    assert designer.checkpoint(d, "illustrious", ["other.safetensors"]) == "other.safetensors"
    d.checkpoints = {"illustrious": "other.safetensors"}
    assert designer.checkpoint(d, "illustrious", listed) == "other.safetensors"
    assert designer.checkpoint(d, "anima", [ANIMA]) == ANIMA


# ---------- what happens meanwhile ----------
def test_failures_are_recorded_and_can_be_retried(designer, fake_comfy):
    fake_comfy.fail = True
    (i,) = draw(designer)
    assert (i.status, i.error) == ("failed", "boom")
    fake_comfy.fail = False
    assert designer.retry("mira", i.id) and not designer.retry("mira", i.id)
    designer.render("design:mira", i.id)
    assert mira(designer).image(i.id).status == "done"


def test_deleted_while_it_renders(designer, fake_comfy):
    (iid,) = designer.queue_render("mira", {"illustrious": WAI}, 1)
    fake_comfy.before_queue = lambda: designer.store.update("mira", lambda d: setattr(d, "images", []))
    designer.render("design:mira", iid)
    assert mira(designer).images == [] and not designer.store.image_dir("mira").exists()
    (iid,) = designer.queue_render("mira", {"illustrious": WAI}, 1)
    fake_comfy.before_queue = lambda: designer.store.delete("mira")
    designer.render("design:mira", iid)
    assert designer.store.names() == [] and not designer.store.image_dir("mira").exists()
    designer.render("design:mira", iid)  # deleted while it waited


def test_cancel_and_restart(designer, pipeline):
    a, b = designer.queue_render("mira", {"illustrious": WAI}, 2)
    pipeline.cancelled(SimpleNamespace(fn=designer.render, args=("design:mira", a), label="x"))
    assert [(i.status, i.error) for i in mira(designer).images] == [("failed", "cancelled"), ("queued", None)]
    (designer.store.root / "bad.json").write_text("{", encoding="utf-8")
    designer.reconcile()
    assert mira(designer).image(b).error == "interrupted - render again" and mira(designer).image(a).error == "cancelled"
    pipeline.cancelled(SimpleNamespace(fn=designer.render, args=("design:gone", a), label="x"))


def test_pin_and_delete(designer):
    i, j = draw(designer, count=2)
    designer.pin("mira", i.id)
    designer.pin("mira", j.id)
    assert mira(designer).look == j.id and mira(designer).versions[-1].look == j.id
    designer.delete_image("mira", j.id)
    d = mira(designer)
    assert d.look is None and [x.id for x in d.images] == [i.id] and not (designer.store.image_dir("mira") / j.path).exists()
    (waiting,) = designer.queue_render("mira", {"illustrious": WAI}, 1)
    for refused in (lambda: designer.pin("mira", waiting), lambda: designer.pin("mira", j.id),
                    lambda: designer.delete_image("mira", waiting)):
        with pytest.raises(PipelineError):
            refused()
    designer.pin("mira", None)


# ---------- changes ----------
def test_adding_loras(designer, pipeline):
    add(designer)
    x = mira(designer).loras[0]
    assert (x.title, x.family, x.trigger, x.strength, x.on) == ("Red hood", "illustrious", "redhood", 0.8, True)
    with pytest.raises(PipelineError, match="already in the design"):
        add(designer)
    with pytest.raises(PipelineError, match="not in the catalog"):
        designer.lora_of("nope")
    pipeline.catalog.correct(entry_id(HAT), Correction(hidden=True))
    with pytest.raises(PipelineError, match="hidden"):
        add(designer, HAT)


def test_five_loras_warn_and_more_are_the_users_risk(designer):
    def use(n, family="illustrious", **fields):
        designer.store.update("mira", put(loras=[DesignLora(file=f"project:{i}", family=family, **fields) for i in range(n)]))
        return [w for w in designer.warnings(mira(designer)) if "at once" in w]
    assert use(4, strength=5) == []  # strengths say nothing: sliders
    assert use(5) == ["Illustrious: 5 LoRAs at once. Check that they go together"]
    assert use(6, "anima") == ["Anima: 6 LoRAs at once. More than 5 is at your own risk"]
    assert use(6, on=False) == []
    designer.store.update("mira", lambda d: [setattr(x, "on", True) for x in d.loras])
    assert draw(designer)[0].status == "done"  # never refused
    designer.store.update("mira", lambda d: [setattr(x, "family", "anima") for x in d.loras[:3]])
    assert not any("at once" in w for w in designer.warnings(mira(designer)))  # the families are never drawn together


@pytest.mark.parametrize("strength", [5, -3, 0])
def test_sliders(designer, fake_comfy, pipeline, strength):
    pipeline.catalog.correct(entry_id(HOOD), Correction(strength=strength))
    add(designer)
    assert mira(designer).loras[0].strength == strength and draw(designer)[0].status == "done"
    assert loaded(renders(fake_comfy)[0]) == [(HOOD, strength)]


# ---------- adults only ----------
def put(**fields):
    return lambda d: [setattr(d, k, v) for k, v in fields.items()]


@pytest.mark.parametrize("change, where", [
    (put(traits=[Trait(group="body", tag="loli")]), "trait \\(body\\): loli"),
    (put(scene="a child, standing"), "scene: child"), (put(description="an underage girl"), "description: underage"),
    (lambda d: setattr(d.loras[0], "trigger", "schoolgirl_x, loli"), "trigger of LoRA Red hood: ")])
def test_the_guard_names_the_place(designer, fake_comfy, change, where):
    add(designer)
    designer.store.update("mira", change)
    assert draw(designer)[0].status == "done"  # a safe design with safe LoRAs
    (iid,) = designer.queue_render("mira", {"illustrious": WAI}, 1)
    designer.store.update("mira", put(rating="nsfw"))
    with pytest.raises(AdultsOnlyError, match=where):
        designer.queue_render("mira", {"illustrious": WAI}, 1)
    n = len(renders(fake_comfy))
    designer.render("design:mira", iid)  # queued before the rating changed: still refused
    assert "adults only" in mira(designer).image(iid).error and len(renders(fake_comfy)) == n


def test_an_adult_lora_makes_a_safe_design_adults_only(designer, root):
    add(designer)
    designer.store.update("mira", put(traits=[Trait(group="body", tag="child")]))
    (iid,) = designer.queue_render("mira", {"illustrious": WAI}, 1)
    manage(root, HOOD, model_name="Red hood", civitai={"model": {"nsfw": True}})  # marked while the image waits
    designer.render("design:mira", iid)
    assert "adult LoRA" in mira(designer).image(iid).error
    with pytest.raises(AdultsOnlyError, match="adult LoRA"):
        designer.queue_render("mira", {"illustrious": WAI}, 1)
    designer.store.update("mira", lambda d: setattr(d.loras[0], "on", False))
    assert designer.queue_render("mira", {"illustrious": WAI}, 1)


def test_what_a_lora_was_trained_on_counts_in_an_adult_design(designer, fake_comfy, pipeline):
    add(designer)
    fake_comfy.metadata[HOOD] = {"ss_tag_frequency": json.dumps({"a": {"red hood": 9, "child": 1}})}
    pipeline.__dict__.pop("_loras", None)
    pipeline.catalog.entries(fresh=True)
    assert designer.queue_render("mira", {"illustrious": WAI}, 1)
    designer.store.update("mira", put(rating="explicit"))
    with pytest.raises(AdultsOnlyError, match="LoRA Red hood: child"):
        designer.queue_render("mira", {"illustrious": WAI}, 1)


def test_an_own_lora_is_checked_like_its_project(designer, pipeline, store, project, monkeypatch):
    chosen = ChosenLora(run_id="r1", epoch="final", backend="anima", model="", strength=0.9, trigger="demochr", rating="safe")
    store.update(project, lambda p: (setattr(p, "lora", chosen), setattr(p.bible, "description", "a schoolgirl")))
    monkeypatch.setattr(pipeline, "chosen_lora", lambda name, p=None: (store.root / "x", None))
    add(designer, "project:demo")
    designer.guard(mira(designer))
    designer.store.update("mira", put(rating="nsfw"))
    with pytest.raises(AdultsOnlyError, match="demo: .*schoolgirl"):
        designer.guard(mira(designer))


def test_an_image_that_reads_as_a_minor_goes_no_further(designer, fake_comfy):
    fake_comfy.tags = "1girl, child, red hair"
    (i,) = draw(designer)
    designer.pin("mira", i.id)  # a safe design
    designer.store.update("mira", put(rating="nsfw", look=None))
    with pytest.raises(AdultsOnlyError, match="reads it as a minor"):
        designer.pin("mira", i.id)


def test_borderline_tags_only_warn(designer):
    designer.store.update("mira", put(rating="nsfw", traits=[Trait(group="outfit", tag="school uniform")]))
    assert "school uniform" in designer.warnings(mira(designer))[0] and draw(designer)[0].status == "done"


def test_unknown_loras_cannot_be_drawn_unchecked(designer, pipeline, fake_comfy, monkeypatch):
    from chargen.comfy import ComfyError
    add(designer)
    (iid,) = designer.queue_render("mira", {"illustrious": WAI}, 1)

    def down(*a):
        raise ComfyError("no list")
    monkeypatch.setattr(fake_comfy, "folder_paths", down)
    designer.render("design:mira", iid)
    assert "cannot be checked" in mira(designer).image(iid).error and renders(fake_comfy) == []


# ---------- ways around the guard (review of batch B) ----------
def child(designer, fake_comfy, rating="explicit", loras=()):
    """An image the tagger reads as a child, drawn for this rating."""
    fake_comfy.tags = "1girl, child, red hair"
    for file in loras:
        add(designer, file)
    designer.store.update("mira", put(rating=rating))
    return draw(designer)[0]


def test_an_image_stays_adult_when_the_rating_is_lowered(designer, fake_comfy):
    i = child(designer, fake_comfy)
    assert (i.rating, i.adult) == ("explicit", False)
    designer.store.update("mira", put(rating="safe"))
    with pytest.raises(AdultsOnlyError, match="cannot be pinned"):
        designer.pin("mira", i.id)


def test_a_retry_keeps_the_rating_it_was_asked_for(designer, fake_comfy):
    fake_comfy.fail = True
    designer.store.update("mira", put(rating="explicit"))
    (i,) = draw(designer)
    fake_comfy.fail = False
    designer.store.update("mira", put(rating="safe", traits=[Trait(group="body", tag="child")]))
    n = len(renders(fake_comfy))
    with pytest.raises(AdultsOnlyError, match="explicit designs are adults only"):
        designer.retry("mira", i.id)
    designer.store.update("mira", lambda d: setattr(d.image(i.id), "status", "queued"))
    designer.render("design:mira", i.id)
    assert mira(designer).image(i.id).status == "failed" and len(renders(fake_comfy)) == n


def test_what_an_image_was_asked_for_counts_too(designer, fake_comfy):
    """Its frozen prompt and its own LoRA, although neither is in the design any more."""
    add(designer)
    designer.store.update("mira", put(traits=[Trait(group="body", tag="child")]))
    fake_comfy.fail = True
    (i,) = draw(designer)
    designer.store.update("mira", put(rating="nsfw", traits=[], loras=[]))
    designer.guard(mira(designer))
    with pytest.raises(AdultsOnlyError, match="prompt: child"):
        designer.retry("mira", i.id)


def test_the_designs_adult_lora_counts_for_an_old_image(designer, fake_comfy, root):
    designer.store.update("mira", put(traits=[Trait(group="body", tag="child")]))
    fake_comfy.fail = True
    (i,) = draw(designer, {"anima": ANIMA})
    manage(root, HOOD, model_name="Red hood", civitai={"model": {"nsfw": True}})
    add(designer)
    with pytest.raises(AdultsOnlyError, match="adult LoRA"):
        designer.retry("mira", i.id)


def test_the_pinned_image_is_checked_whatever_made_it_the_look(designer, fake_comfy):
    i = child(designer, fake_comfy, "safe")
    designer.pin("mira", i.id)
    designer.guard(mira(designer))
    designer.store.update("mira", put(rating="explicit"))
    with pytest.raises(AdultsOnlyError, match="the pinned image: the tagger reads it as a minor"):
        designer.queue_render("mira", {"illustrious": WAI}, 1)
    designer.pin("mira", None)
    designer.guard(mira(designer))
    designer.store.update("mira", lambda d: restore(d, d.version - 1))
    assert mira(designer).look == i.id
    with pytest.raises(AdultsOnlyError, match="the pinned image"):
        designer.guard(mira(designer))


@pytest.mark.parametrize("what", ["offline", "excluded", "deleted"])
def test_a_lora_nobody_knows_any_more_still_made_the_image_adult(designer, fake_comfy, root, pipeline, monkeypatch, what):
    from chargen.comfy import ComfyOffline
    from chargen.lora_catalog import Catalog
    manage(root, HOOD, model_name="Red hood", civitai={"model": {"nsfw": True}})
    i = child(designer, fake_comfy, "safe", [HOOD])
    assert i.adult
    if what == "offline":
        def down(*a):
            raise ComfyOffline("ComfyUI unreachable")
        monkeypatch.setattr(fake_comfy, "node_info", down), monkeypatch.setattr(fake_comfy, "folder_paths", down)
        pipeline.catalog = Catalog(pipeline)  # chargen was started again
    elif what == "excluded":
        manage(root, HOOD, exclude=True)
    else:
        fake_comfy.loras = [HAT]
    if what != "offline":
        designer.store.update("mira", put(loras=[]))
        pipeline.catalog.entries(fresh=True)
        assert HOOD not in {e.file for e in pipeline.catalog.entries()}
    for adult in (True, False):  # also without the note in the image
        designer.store.update("mira", lambda d: setattr(d.image(i.id), "adult", adult))
        with pytest.raises(AdultsOnlyError):
            designer.pin("mira", i.id)


def test_the_images_own_lora_decides_about_pinning(designer, fake_comfy, root, pipeline):
    i = child(designer, fake_comfy, "safe", [HOOD])
    designer.store.update("mira", put(loras=[]))
    assert designer.image_blocks(mira(designer)) == {}
    manage(root, HOOD, model_name="Red hood", civitai={"model": {"nsfw": True}})
    pipeline.catalog.entries(fresh=True)
    assert i.id in designer.image_blocks(mira(designer))


def test_an_unread_image_is_read_again(designer, pipeline, fake_comfy, monkeypatch):
    designer.store.update("mira", put(rating="nsfw"))
    with monkeypatch.context() as m:
        m.setattr(pipeline, "_read_tags", lambda uploaded: 1 / 0)
        (i,) = draw(designer)
        with pytest.raises(ZeroDivisionError):  # the queue page shows why
            designer.read("design:mira", i.id)
    with pytest.raises(AdultsOnlyError, match="did not read"):
        designer.pin("mira", i.id)
    designer.store.update("mira", lambda d: d.image(i.id).flags.insert(0, "drawn without LoRA x"))
    designer.read("design:mira", i.id)
    i = mira(designer).image(i.id)
    assert not i.unread and "green eyes" in i.tags and i.flags == ["drawn without LoRA x"] and seen(designer, i)[0] == ["red hair"]
    designer.pin("mira", i.id)
    designer.read("design:gone", i.id)


def test_training_captions_that_name_a_minor_warn(designer, fake_comfy, pipeline):
    add(designer)
    captions = {"a little girl in a red hood": 4, "a child standing in a park": 2, "red hood": 9}
    fake_comfy.metadata[HOOD] = {"ss_tag_frequency": json.dumps({"a": captions})}
    pipeline.__dict__.pop("_loras", None)
    pipeline.catalog.entries(fresh=True)
    assert designer.warnings(mira(designer)) == []  # a safe design
    designer.store.update("mira", put(rating="explicit"))
    (w,) = designer.warnings(mira(designer))
    assert w == ("training tags of LoRA Red hood: a little girl in a red hood; a child standing in a park "
                 "(check what they mean)")
    designer.guard(mira(designer))


def test_a_lora_without_training_tags_warns(designer, fake_comfy):
    add(designer), designer.store.update("mira", put(rating="explicit"))
    assert any("no training tags" in w for w in designer.warnings(mira(designer)))


# ---------- what else changed since ----------
def test_a_render_does_not_settle_for_older_data(designer, pipeline, root, monkeypatch):
    """A page that is reading the library at that moment may have started before the change."""
    import threading
    add(designer), designer.store.update("mira", put(traits=[Trait(group="body", tag="child")]))
    (iid,) = designer.queue_render("mira", {"illustrious": WAI}, 1)
    manage(root, HOOD, model_name="Red hood", civitai={"model": {"nsfw": True}})
    pipeline.catalog._reading.acquire()
    t = threading.Thread(target=designer.render, args=("design:mira", iid))
    t.start()
    t.join(0.3)
    waited = t.is_alive()
    pipeline.catalog._reading.release()
    t.join(10)
    assert waited and "adult LoRA" in mira(designer).image(iid).error


def test_a_lora_of_another_family_now_is_left_out(designer, pipeline, fake_comfy):
    add(designer)
    pipeline.catalog.correct(entry_id(HOOD), Correction(family="anima"))
    assert "listed as Anima now" in designer.warnings(mira(designer))[0]
    (i,) = draw(designer)
    assert loaded(renders(fake_comfy)[0]) == [] and "listed as Anima now" in i.flags[0]


def test_an_excluded_lora_is_named_as_such(designer, pipeline, root):
    add(designer)
    manage(root, HOOD, exclude=True)
    pipeline.catalog.entries(fresh=True)
    assert "excluded in LoRA Manager" in designer.warnings(mira(designer))[0]


def test_a_new_trigger_of_an_own_lora_is_said(designer, pipeline, store, project, monkeypatch):
    chosen = ChosenLora(run_id="r1", epoch="final", backend="anima", model="", strength=0.9, trigger="demochr", rating="safe")
    store.update(project, lambda p: setattr(p, "lora", chosen))
    monkeypatch.setattr(pipeline, "chosen_lora", lambda name, p=None: (store.root / "x", None))
    add(designer, "project:demo")
    assert designer.warnings(mira(designer)) == []
    store.update(project, lambda p: setattr(p.lora, "trigger", "newchr"))
    assert "trained with the trigger newchr, the design uses demochr" in designer.warnings(mira(designer))[0]


def test_weights_are_said_to_be_text(designer):
    designer.store.update("mira", put(scene="(standing:1.2), park"))
    assert designer.warnings(mira(designer)) == ["weights are not used here, they are read as text: (standing:1.2)"]
    designer.store.update("mira", put(scene="standing \\(series\\), 1:1"))
    assert designer.warnings(mira(designer)) == []


def test_while_comfyui_is_down_no_lora_is_called_gone(designer, pipeline, fake_comfy, monkeypatch):
    from chargen.comfy import ComfyOffline
    from chargen.lora_catalog import Catalog
    asked = []
    add(designer)

    def down(*a):
        asked.append(a)
        raise ComfyOffline("ComfyUI unreachable")
    with monkeypatch.context() as m:
        m.setattr(fake_comfy, "node_info", down), m.setattr(fake_comfy, "folder_paths", down)
        pipeline.catalog = Catalog(pipeline)
        (w,) = designer.warnings(mira(designer))
        assert w == "nothing is known about the LoRAs now: ComfyUI unreachable"
        for _ in range(3):
            assert designer.warnings(mira(designer)) and not any(designer.checkpoints().values())
        assert len(asked) == 1  # each time costs seconds
        pipeline.catalog._down -= 60
        for _ in range(3):
            designer.checkpoints()
        assert len(asked) == 2
        with pytest.raises(PipelineError, match="cannot be read: ComfyUI unreachable"):
            designer.lora_of(entry_id(HOOD))
    pipeline.catalog._down -= 60
    assert designer.warnings(mira(designer)) == []


def test_an_image_open_elsewhere_still_leaves_the_design(designer, monkeypatch):
    from pathlib import Path
    (i,) = draw(designer)

    def held(self, missing_ok=False):
        raise PermissionError("in use")
    monkeypatch.setattr(Path, "unlink", held)
    designer.delete_image("mira", i.id)
    assert mira(designer).images == []


def test_going_back_does_not_pin_an_image_that_failed_since(designer):
    (i,) = draw(designer)
    designer.pin("mira", i.id), designer.pin("mira", None)
    designer.store.update("mira", lambda d: (setattr(d.image(i.id), "status", "failed"), restore(d, d.version - 1)))
    assert mira(designer).look is None


def test_chargen_frees_interrupted_images_at_its_start(designer, pipeline, store, workflows, fake_comfy):
    from chargen.cli import prepare_serve
    (iid,) = designer.queue_render("mira", {"illustrious": WAI}, 1)
    prepare_serve(store, fake_comfy, workflows, pipeline)
    assert mira(designer).image(iid).status == "failed"


def test_an_image_remembers_its_adult_lora(designer, fake_comfy, root, pipeline):
    add(designer)
    (iid,) = designer.queue_render("mira", {"illustrious": WAI}, 1)
    assert not mira(designer).image(iid).adult
    manage(root, HOOD, model_name="Red hood", civitai={"model": {"nsfw": True}})  # marked while the image waits
    designer.render("design:mira", iid)
    assert mira(designer).image(iid).adult and mira(designer).image(iid).status == "done"
    fake_comfy.loras = [HAT]
    pipeline.catalog.entries(fresh=True)
    designer.store.update("mira", put(loras=[], traits=[Trait(group="body", tag="child")]))
    designer.guard(mira(designer))
    with pytest.raises(AdultsOnlyError, match="trait \\(body\\): child"):  # to be drawn again
        designer.guard(mira(designer), img=mira(designer).image(iid))
    designer.pin("mira", iid)
    with pytest.raises(AdultsOnlyError, match="trait \\(body\\): child"):  # to go on from
        designer.guard(mira(designer))


def test_the_taggers_word_list_with_a_workflow_of_ones_own(pipeline, fake_comfy, tmp_path):
    nodes = tmp_path / "nodes"
    model = next(n["inputs"]["model"] for n in pipeline.wf.describe.values() if "Tagger" in n["class_type"])
    (nodes / "tagger" / "models").mkdir(parents=True)
    (nodes / "tagger" / "models" / f"{model}.csv").write_text("tag_id,name,category,count\n1,red_hair,0,9\n", encoding="utf-8")
    fake_comfy.folders = {"custom_nodes": [str(nodes)]}
    for n in pipeline.wf.describe.values():
        n.get("_meta", {}).pop("title", None) if "Tagger" in n["class_type"] else None
    assert pipeline.tagger_words() == {"red hair"}
    pipeline._tagger_words = None
    pipeline.wf.describe = {k: v for k, v in pipeline.wf.describe.items() if "Tagger" not in v["class_type"]}
    assert pipeline.tagger_words() is None
