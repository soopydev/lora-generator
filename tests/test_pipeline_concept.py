from chargen.kinds import kind_of
from chargen.models import Stage
from chargen.workflow import find_node, node_titles
from tests.conftest import CONCEPT_ANALYSIS, png_bytes, render_runs


def _prompt(wf) -> str:
    return wf[find_node(wf, "IN_PROMPT")]["inputs"]["prompt"]


def test_concept_end_to_end(pipeline, store, concept_project, fake_comfy):
    fake_comfy.llm.analysis = CONCEPT_ANALYSIS
    fake_comfy.tags = "1girl, solo, serafuku, red neckerchief, black hair, smile, white background"
    pipeline.analyze(concept_project)
    p = store.load(concept_project)
    assert p.stage is Stage.BIBLE and p.bible.trigger == "unicpt"
    assert p.bible.tags == ["serafuku", "red neckerchief"] and "black hair" in p.bible.seen_tags
    assert p.bible.description.startswith("A white sailor uniform")
    assert len([u for u in fake_comfy.uploaded if "input_ref" in u]) == 2  # both references were described

    for key in ["front", "side", "back", "front_m", "side_m", "back_m"]:
        (cid,) = pipeline.queue_candidates(concept_project, ("panel", key), 1)
        pipeline.render_panel(concept_project, key, cid)
        assert store.load(concept_project).panel(key).candidate(cid).status == "done"
        pipeline.approve(concept_project, ("panel", key), cid)
    male = _prompt(render_runs(fake_comfy)[-1])
    assert "male mannequin" in male and "<image1>" in male
    store.update(concept_project, lambda p: setattr(p.options, "shot_count", 3))
    pipeline.finish_sheet(concept_project)
    p = store.load(concept_project)
    assert len(p.shots) == 3 and all(s.panel is None and len(s.cast) == 1 for s in p.shots)
    assert store.path(concept_project, "sheet/composite.png").exists()

    s = p.shots[0]
    before = len(fake_comfy.uploaded)
    (cid,) = pipeline.queue_candidates(concept_project, ("shot", s.id), 1)
    pipeline.render_shot(concept_project, s.id, cid)
    shot_uploads = fake_comfy.uploaded[before:]
    assert shot_uploads and all("sheet_" in u for u in shot_uploads if "shots_" not in u)  # never the raw references
    assert not any("input_ref" in u for u in shot_uploads)
    assert "Dress the person in exactly this outfit" in _prompt(render_runs(fake_comfy)[-1])

    pipeline.approve(concept_project, ("shot", s.id), cid)
    fake_comfy.tags = "1girl, solo, serafuku, red neckerchief, black hair, smile, indoors"
    pipeline.caption_shot(concept_project, s.id)
    cap = store.load(concept_project).shot(s.id).tags_caption
    assert cap.startswith("1girl, solo, unicpt") and "serafuku" not in cap and "black hair" in cap


def test_analyze_failure_names_the_reference(pipeline, store, concept_project, fake_comfy):
    fake_comfy.fail = True
    pipeline.analyze(concept_project)
    assert store.load(concept_project).analyze_error == "reference 1 (input/ref1.png): boom"


def test_character_analyze_errors_are_unchanged(pipeline, store, project, fake_comfy):
    fake_comfy.fail = True
    pipeline.analyze(project)
    assert store.load(project).analyze_error == "boom"


def _action_ready(pipeline, store, fake_comfy, framing):
    """An action concept with an approved mannequin sheet and one planned shot."""
    from chargen.models import Person, Shot
    store.create_concept("hug", "action", [("a.png", png_bytes((800, 1200)))])
    fake_comfy.llm.analysis = '{"description": "A hug.", "people": 2}'
    pipeline.analyze("hug")
    fake_comfy.tags = "2girls, hug, outdoors, park"  # renders show their scene: no background fix pass
    p = store.load("hug")
    for key in kind_of(p).panel_keys(p):  # two people: one view panel per reference
        (cid,) = pipeline.queue_candidates("hug", ("panel", key), 1)
        pipeline.render_panel("hug", key, cid)
        pipeline.approve("hug", ("panel", key), cid)
    shot = Shot(id="s001", framing=framing, angle="front", pose="action", expression="smile", background="park",
                cast=[Person(), Person(gender="1boy")])
    store.update("hug", lambda p: p.shots.append(shot))
    return shot


def test_close_action_shots_render_full_body_then_zoom(pipeline, store, fake_comfy):
    """Spike 2026-12-04: close framings are ignored next to a full-body mannequin; zooming a finished image works."""
    _action_ready(pipeline, store, fake_comfy, "upper_body")
    before = len(render_runs(fake_comfy))
    (cid,) = pipeline.queue_candidates("hug", ("shot", "s001"), 1)
    pipeline.render_shot("hug", "s001", cid)
    base, zoom = render_runs(fake_comfy)[before:]
    assert "full body shot" in _prompt(base) and _prompt(zoom).startswith("Reframe <image1> as upper body shot")
    assert "the same two people" in _prompt(zoom) and "the same contact between them" in _prompt(zoom)
    assert "IN_REF_2" not in node_titles(zoom).values()  # the zoom sees only the finished full-body image
    assert any(u.endswith(f"shots_s001_{cid}_base.png") for u in fake_comfy.uploaded)
    c = store.load("hug").shot("s001").candidate(cid)
    assert c.status == "done" and c.path == f"shots/s001_{cid}.png"
    assert store.path("hug", f"shots/s001_{cid}_base.png").exists()


def test_full_body_action_shots_render_once(pipeline, store, fake_comfy):
    _action_ready(pipeline, store, fake_comfy, "full_body")
    before = len(render_runs(fake_comfy))
    (cid,) = pipeline.queue_candidates("hug", ("shot", "s001"), 1)
    pipeline.render_shot("hug", "s001", cid)
    assert len(render_runs(fake_comfy)) == before + 1


def test_deleting_a_shot_image_deletes_its_full_body_step(pipeline, store, concept_project):
    for rel in ("shots/s001_c1.png", "shots/s001_c1_base.png"):
        store.path(concept_project, rel).write_bytes(b"x")
    pipeline._delete_images(concept_project, ["shots/s001_c1.png"])
    assert not store.path(concept_project, "shots/s001_c1_base.png").exists()


def test_analyze_gives_an_interaction_one_panel_per_reference(pipeline, store, fake_comfy):
    store.create_concept("pig", "action", [("a.png", png_bytes()), ("b.png", png_bytes())])
    fake_comfy.llm.analysis = '{"description": "A piggyback ride.", "people": 2, "style": "anime"}'
    fake_comfy.tags = "1boy, 1girl, piggyback, from side"
    pipeline.analyze("pig")
    p = store.load("pig")
    assert [pl.key for pl in p.panels] == ["view1", "view2"] and p.bible.views == ["side", "side"]
    fake_comfy.llm.analysis = '{"description": "Waving.", "people": 1, "style": "anime"}'
    store.create_concept("wave", "action", [("a.png", png_bytes())])
    pipeline.analyze("wave")
    assert [pl.key for pl in store.load("wave").panels] == ["front", "three_quarter", "side"]


# ---------- interactions: portraits and cast characters (2026-12-05) ----------
from tests.conftest import anima_runs  # noqa: E402


def _rika(store):
    """A character project with a finished sheet."""
    from chargen.models import Candidate
    store.create("Rika", "rika.png", png_bytes((800, 1200)))

    def finish(p):
        for pl in p.panels:
            rel = f"sheet/{pl.key}_c.png"
            store.path("Rika", rel).write_bytes(png_bytes())
            pl.candidates = [Candidate(id="c", seed=0, status="done", path=rel)]
            pl.approved = "c"
        p.stage = Stage.SHOTLIST
        p.bible.trigger = "rikachan"
    store.update("Rika", finish)


def _interaction_shot(pipeline, store, fake_comfy, cast):
    from chargen.models import Shot
    _action_ready(pipeline, store, fake_comfy, "full_body")
    shot = Shot(id="s002", framing="full_body", angle="front", pose="action", expression="smile", background="park",
                cast=cast)
    store.update("hug", lambda p: p.shots.append(shot))
    return shot


def test_interaction_shot_renders_each_portrait_once(pipeline, store, fake_comfy):
    from chargen.models import Person
    _rika(store)
    rika = Person(gender="1girl", character="Rika", trigger="rikachan", identity=["red hair"])
    _interaction_shot(pipeline, store, fake_comfy, [Person(gender="1boy", hair_color="black hair"), rika])
    before = len(anima_runs(fake_comfy))
    for cid in pipeline.queue_candidates("hug", ("shot", "s002"), 2):
        pipeline.render_shot("hug", "s002", cid)
        assert store.load("hug").shot("s002").candidate(cid).status == "done"
    portraits = anima_runs(fake_comfy)[before:]
    assert len(portraits) == 1  # one pool person; the second candidate reuses the portrait
    assert "1boy, solo, black hair" in portraits[0][find_node(portraits[0], "IN_PROMPT")]["inputs"]["text"]
    assert any(u.startswith("chargen_Rika_sheet_front") for u in fake_comfy.uploaded)
    assert any(u.startswith("chargen_hug_shots_portrait_") for u in fake_comfy.uploaded)
    prompt = _prompt(render_runs(fake_comfy)[-1])
    assert "<image2> is a portrait of person 1." in prompt
    assert "<image3> is a full-body front view of the character who is person 2." in prompt


def test_a_missing_cast_character_fails_the_shot_by_name(pipeline, store, fake_comfy):
    from chargen.models import Person
    rika = Person(gender="1girl", character="Rika", trigger="rikachan")
    _interaction_shot(pipeline, store, fake_comfy, [Person(gender="1boy"), rika])
    (cid,) = pipeline.queue_candidates("hug", ("shot", "s002"), 1)
    pipeline.render_shot("hug", "s002", cid)
    c = store.load("hug").shot("s002").candidate(cid)
    assert c.status == "failed" and "cast character 'Rika'" in c.error


def test_a_failed_portrait_fails_the_shot(pipeline, store, fake_comfy):
    from chargen.models import Person
    _interaction_shot(pipeline, store, fake_comfy, [Person(gender="1boy"), Person()])
    (cid,) = pipeline.queue_candidates("hug", ("shot", "s002"), 1)
    fake_comfy.fail = True
    pipeline.render_shot("hug", "s002", cid)
    c = store.load("hug").shot("s002").candidate(cid)
    assert c.status == "failed" and c.error == "portrait of person 1: boom"


def test_interaction_end_to_end(pipeline, store, fake_comfy):
    """Analysis with roles and views, a cast character at 50%, view panels, shots, captions, export, reg captions."""
    import json
    from chargen.export import export_dataset
    from chargen.models import CastSlot
    from chargen.regularize import reg_caption
    _rika(store)
    store.create_concept("pig", "action", [("a.png", png_bytes()), ("b.png", png_bytes())])
    fake_comfy.llm.analysis = ('{"description": "A piggyback ride.", "people": 2, "roles": ["Carries the other on '
                           'their back.", "rides on the other\'s back"], "style": "anime"}')
    fake_comfy.tags = "1boy, 1girl, piggyback, from side"
    pipeline.analyze("pig")
    p = store.load("pig")
    assert [s.role for s in p.bible.slots] == ["carries the other on their back", "rides on the other's back"]
    assert [x.key for x in p.panels] == ["view1", "view2"] and p.bible.views == ["side", "side"]

    def cast_rika(p):
        p.bible.trigger = "xyzpiggyback"
        p.bible.tags = ["piggyback"]
        p.bible.slots = [p.bible.slots[0], CastSlot(role=p.bible.slots[1].role, character="Rika", share=50,
                                                    trigger="rikachan", subject="1girl", identity=["red hair"])]
        p.options.subject_pool = {**p.options.subject_pool, "gender": ["1boy"], "hair_color": ["black hair"]}
        p.options.shot_count = 6
        p.options.candidates_per_shot = 1
    store.update("pig", cast_rika)
    for key in ("view1", "view2"):
        (cid,) = pipeline.queue_candidates("pig", ("panel", key), 1)
        pipeline.render_panel("pig", key, cid)
        pipeline.approve("pig", ("panel", key), cid)
    pipeline.finish_sheet("pig")
    p = store.load("pig")
    assert {s.angle for s in p.shots} == {"side"}  # the only view the references show
    rika_shots = {s.id for s in p.shots if s.cast[1].character == "Rika"}
    assert len(rika_shots) == 3 and all(s.cast[0].role == "carries the other on their back" for s in p.shots)

    fake_comfy.tags = "1boy, 1girl, piggyback, red hair, black hair, smile, park, from side"
    for sid, cid in pipeline.queue_new_shots("pig"):
        pipeline.render_shot("pig", sid, cid)
        pipeline.approve("pig", ("shot", sid), cid)
    for sid in pipeline.queue_captions("pig"):
        pipeline.caption_shot("pig", sid)
    p = store.load("pig")
    for s in p.shots:
        assert s.tags_caption.startswith("1boy, 1girl, xyzpiggyback, ")
        if s.id in rika_shots:
            assert ", rikachan," in s.tags_caption and "red hair" not in s.tags_caption
            assert "rikachan" not in reg_caption(p, s) and "xyzpiggyback" not in reg_caption(p, s)
        else:
            assert "rikachan" not in s.tags_caption and "red hair" in s.tags_caption
    out = export_dataset(store, "pig")
    bible = json.loads((out / "concept_bible.json").read_text(encoding="utf-8"))
    assert bible["slots"][1]["character"] == "Rika" and bible["slots"][1]["share"] == 50


def test_portraits_are_reused_and_never_half_written(pipeline, store, fake_comfy):
    from chargen.models import Person
    from chargen.portraits import portrait_rel
    shot = _interaction_shot(pipeline, store, fake_comfy, [Person(gender="1boy"), Person()])
    pipeline.render_portraits("hug", ["s002", "s002", "gone"])
    p = store.load("hug")
    rels = [portrait_rel(p, shot, i) for i in (0, 1)]
    assert all(store.path("hug", r).exists() for r in rels)
    assert not list(store.dir("hug").glob("shots/*.tmp"))
    before = len(anima_runs(fake_comfy))
    (cid,) = pipeline.queue_candidates("hug", ("shot", "s002"), 1)
    pipeline.render_shot("hug", "s002", cid)
    assert len(anima_runs(fake_comfy)) == before  # the shot used the portraits rendered ahead


def test_cast_character_errors_name_the_character(pipeline, store, fake_comfy):
    from chargen.models import Person
    _rika(store)
    store.update("Rika", lambda p: setattr(p.panel("side"), "approved", None))
    rika = Person(gender="1girl", character="Rika", trigger="rikachan")
    _interaction_shot(pipeline, store, fake_comfy, [Person(gender="1boy"), rika])
    store.update("hug", lambda p: setattr(p.shot("s002"), "angle", "side"))
    (cid,) = pipeline.queue_candidates("hug", ("shot", "s002"), 1)
    pipeline.render_shot("hug", "s002", cid)
    assert store.load("hug").shot("s002").candidate(cid).error == \
        "cast character 'Rika': the side panel must be approved first"
    rika_c = Person(gender="1girl", character="pig", trigger="pigchan")  # a concept project, not a character
    store.create_concept("pig", "action", [("a.png", png_bytes())])
    store.update("hug", lambda p: setattr(p.shot("s002"), "cast", [Person(gender="1boy"), rika_c]))
    (cid,) = pipeline.queue_candidates("hug", ("shot", "s002"), 1)
    pipeline.render_shot("hug", "s002", cid)
    assert store.load("hug").shot("s002").candidate(cid).error == "cast character 'pig' is not a character project"


def test_close_interaction_shots_use_person_images_only_in_the_full_body_pass(pipeline, store, fake_comfy):
    from chargen.models import Person
    _interaction_shot(pipeline, store, fake_comfy, [Person(gender="1boy"), Person()])
    store.update("hug", lambda p: setattr(p.shot("s002"), "framing", "upper_body"))
    before = len(render_runs(fake_comfy))
    (cid,) = pipeline.queue_candidates("hug", ("shot", "s002"), 1)
    pipeline.render_shot("hug", "s002", cid)
    base, zoom = render_runs(fake_comfy)[before:]
    assert "IN_REF_3" in node_titles(base).values() and "<image3> is a portrait of person 2." in _prompt(base)
    assert "IN_REF_2" not in node_titles(zoom).values()


# ---------- background fix pass (interaction spike, 2026-12-06) ----------
def test_a_plain_render_of_a_scene_gets_its_background_in_a_second_edit(pipeline, store, fake_comfy):
    """Spike: the white mannequin panel and portraits pull ~70% of scene shots onto a plain background; one more
    edit of the finished image ("replace the plain background") put the scene in 16/16 and kept the people."""
    _action_ready(pipeline, store, fake_comfy, "full_body")
    fake_comfy.tags = "2girls, hug, white background, simple background"
    before = len(render_runs(fake_comfy))
    (cid,) = pipeline.queue_candidates("hug", ("shot", "s001"), 1)
    pipeline.render_shot("hug", "s001", cid)
    shot_run, fix = render_runs(fake_comfy)[before:]
    assert _prompt(fix).startswith("Replace the plain background of <image1> with a new scene: in a park")
    assert "Keep the two people exactly as they are" in _prompt(fix)
    c = store.load("hug").shot("s001").candidate(cid)
    assert c.status == "done" and store.path("hug", c.path.removesuffix(".png") + "_plain.png").exists()


def test_no_fix_pass_when_the_scene_is_there_or_a_plain_background_was_planned(pipeline, store, fake_comfy):
    _action_ready(pipeline, store, fake_comfy, "full_body")
    fake_comfy.tags = "2girls, hug, outdoors, tree, park"
    before = len(render_runs(fake_comfy))
    (cid,) = pipeline.queue_candidates("hug", ("shot", "s001"), 1)
    pipeline.render_shot("hug", "s001", cid)
    assert len(render_runs(fake_comfy)) == before + 1
    fake_comfy.tags = "2girls, hug, white background, simple background"
    store.update("hug", lambda p: setattr(p.shot("s001"), "background", "white"))
    (cid,) = pipeline.queue_candidates("hug", ("shot", "s001"), 1)
    pipeline.render_shot("hug", "s001", cid)
    assert len(render_runs(fake_comfy)) == before + 2


def test_fix_pass_uses_the_setting(pipeline, store, fake_comfy):
    _action_ready(pipeline, store, fake_comfy, "full_body")
    store.update("hug", lambda p: setattr(p.bible, "setting", "at a bar counter"))
    fake_comfy.tags = "2girls, hug, white background"
    before = len(render_runs(fake_comfy))
    (cid,) = pipeline.queue_candidates("hug", ("shot", "s001"), 1)
    pipeline.render_shot("hug", "s001", cid)
    assert "with a new scene: at a bar counter" in _prompt(render_runs(fake_comfy)[-1])
    assert len(render_runs(fake_comfy)) == before + 2


def test_portraits_render_with_the_grid_models_template(pipeline, store, fake_comfy):
    from chargen.models import Person
    _interaction_shot(pipeline, store, fake_comfy, [Person(gender="1boy"), Person()])
    store.update("hug", lambda p: setattr(p.grid, "model", "hassakuMoss2.safetensors"))
    before = len(fake_comfy.runs)  # the setup rendered with Qwen-Image
    pipeline.render_portraits("hug", ["s002"])
    latents = [n["class_type"] for wf in fake_comfy.runs[before:] for n in wf.values()
               if n["_meta"]["title"] == "IN_LATENT"]
    assert latents == ["EmptyFlux2LatentImage"] * 2



def test_portraits_fall_back_to_a_model_comfyui_has(pipeline, store, fake_comfy):
    from chargen import backends
    from chargen.models import Person
    _interaction_shot(pipeline, store, fake_comfy, [Person(gender="1boy"), Person()])
    store.update("hug", lambda p: (setattr(p.grid, "model", "hassakuMoss2.safetensors"),
                                   setattr(p.grid, "negative", backends.MOSS.negative)))
    fake_comfy.unets = ["anima-base-v1.0.safetensors"]  # an Anima-only ComfyUI
    pipeline._unets = None
    before = len(fake_comfy.runs)
    pipeline.render_portraits("hug", ["s002"])
    for wf in fake_comfy.runs[before:]:
        nodes = {n["_meta"]["title"]: n for n in wf.values()}
        assert nodes["IN_MODEL"]["inputs"]["unet_name"] == "anima-base-v1.0.safetensors"
        assert nodes["IN_LATENT"]["class_type"] == "EmptyLatentImage"
        assert nodes["IN_NEGATIVE"]["inputs"]["text"] == backends.ANIMA.negative


def test_without_mannequins_the_references_are_the_approved_panels(pipeline, store, concept_project, fake_comfy):
    import pytest
    from chargen.kinds.concept import rebuild_panels
    from chargen.pipeline import PipelineError
    fake_comfy.llm.analysis = CONCEPT_ANALYSIS
    pipeline.analyze(concept_project)
    with pytest.raises(PipelineError, match="draws a mannequin sheet"):
        pipeline.use_references(concept_project)

    def off(p):
        p.bible.mannequins = False
        rebuild_panels(p)
    store.update(concept_project, off)
    runs = len(fake_comfy.runs)
    pipeline.use_references(concept_project)
    p = store.load(concept_project)
    assert [(pl.key, pl.approved_path()) for pl in p.panels] == [("view1", p.inputs()[0]), ("view2", p.inputs()[1])]
    assert len(fake_comfy.runs) == runs  # nothing rendered
    pipeline.use_references(concept_project)  # twice is harmless
    assert all(len(pl.candidates) == 1 for pl in store.load(concept_project).panels)
    with pytest.raises(PipelineError, match="the references are the panels"):
        pipeline.queue_candidates(concept_project, ("panel", "view1"), 1)
    with pytest.raises(PipelineError, match="the references are the panels"):
        pipeline.add_upload(concept_project, ("panel", "view1"), png_bytes())
    store.update(concept_project, lambda p: setattr(p.options, "shot_count", 3))
    pipeline.finish_sheet(concept_project)  # the composite is made from the references
    p = store.load(concept_project)
    assert len(p.shots) == 3
    from chargen.concept_prompts import shot_refs
    for shot in p.shots:  # Batch A review: outfit shots looked for a front / side / back panel
        [concept] = shot_refs(p, shot)
        assert concept.panel.startswith("view") and p.panel(concept.panel).approved_path().startswith("input/")


def _references_off(store, name):
    from chargen.kinds.concept import rebuild_panels

    def off(p):
        p.bible.mannequins = False
        rebuild_panels(p)
    store.update(name, off)


def test_use_references_refuses_an_unreadable_reference(pipeline, store, concept_project, fake_comfy):
    import pytest
    from chargen.pipeline import PipelineError
    fake_comfy.llm.analysis = CONCEPT_ANALYSIS
    pipeline.analyze(concept_project)
    _references_off(store, concept_project)
    p = store.load(concept_project)
    store.path(concept_project, p.inputs()[1]).write_bytes(b"not an image")
    with pytest.raises(PipelineError, match="reference 2 cannot be read"):
        pipeline.use_references(concept_project)
    assert not any(pl.candidates for pl in store.load(concept_project).panels)  # nothing half-approved


def test_turning_the_mannequins_back_on_drops_the_references_as_panels(pipeline, store, fake_comfy):
    from chargen.kinds.concept import rebuild_panels
    store.create_concept("pair", "action", [("a.png", png_bytes()), ("b.png", png_bytes())])
    fake_comfy.llm.analysis = '{"description": "Two people hug.", "people": 2, "style": "anime"}'
    pipeline.analyze("pair")
    _references_off(store, "pair")
    pipeline.use_references("pair")
    assert all(pl.approved for pl in store.load("pair").panels)

    def on(p):
        p.bible.mannequins = True
        rebuild_panels(p)
    store.update("pair", on)
    p = store.load("pair")
    assert [pl.key for pl in p.panels] == ["view1", "view2"]  # a group's mannequin panels are view panels too
    assert all(not pl.candidates and pl.approved is None for pl in p.panels)


def _depth_on(store, name, strength=0.45):
    def on(p):
        p.bible.depth_panels = True
        p.bible.depth_strength = strength
    store.update(name, on)


def test_depth_panels_render_under_the_controlnet(pipeline, store, fake_comfy):
    store.create_concept("pair", "action", [("a.png", png_bytes()), ("b.png", png_bytes())])
    fake_comfy.llm.analysis = '{"description": "Two people hug.", "people": 2, "style": "anime"}'
    pipeline.analyze("pair")
    (cid,) = pipeline.queue_candidates("pair", ("panel", "view1"), 1)
    pipeline.render_panel("pair", "view1", cid)
    assert "IN_CONTROL" not in node_titles(render_runs(fake_comfy)[-1]).values()  # off by default

    _depth_on(store, "pair")
    p = store.load("pair")
    w, h = kind_of(p).panel_size(p, "view2")
    (cid,) = pipeline.queue_candidates("pair", ("panel", "view2"), 1)
    pipeline.render_panel("pair", "view2", cid)
    wf = render_runs(fake_comfy)[-1]
    assert wf[find_node(wf, "IN_CONTROL")]["inputs"]["image"] == f"chargen_pair_sheet_control2_view2_{w}x{h}.png"
    cn = next(n for n in wf.values() if n["class_type"] == "QwenImageDiffsynthControlnet")
    assert cn["inputs"]["strength"] == 0.45
    (depth,) = [r for r in fake_comfy.runs if "OUT_DEPTH" in node_titles(r).values()]
    assert depth[find_node(depth, "IN_IMAGE")]["inputs"]["image"] == "chargen_pair_input_ref2.png"  # reference 2
    assert store.path("pair", "input/depth_2.png").exists() and not store.path("pair", "input/depth_1.png").exists()
    assert store.load("pair").panel("view2").candidate(cid).status == "done"


def test_shots_never_get_the_controlnet(pipeline, store, fake_comfy):
    _action_ready(pipeline, store, fake_comfy, "full_body")
    _depth_on(store, "hug")
    before = len(render_runs(fake_comfy))
    (cid,) = pipeline.queue_candidates("hug", ("shot", "s001"), 1)
    pipeline.render_shot("hug", "s001", cid)
    assert all("IN_CONTROL" not in node_titles(wf).values() for wf in render_runs(fake_comfy)[before:])
