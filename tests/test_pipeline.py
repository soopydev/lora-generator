import pytest

from chargen.models import Stage
from chargen.comfy import ComfyError
from chargen.pipeline import PipelineError, check_workflows
from chargen.workflow import node_titles
from chargen.vocab import PANEL_KEYS


def test_analyze_fills_bible(pipeline, store, project):
    pipeline.analyze(project)
    p = store.load(project)
    assert p.stage is Stage.BIBLE
    assert p.bible.trigger == "demochr"
    assert "silver hair" in p.bible.tags_in("identity")
    assert p.bible.outfit == "red hoodie"


def test_panel_render_uses_front_reference(pipeline, store, project, fake_comfy):
    (cid,) = pipeline.queue_candidates(project, ("panel", "back"), 1)
    pipeline.render_panel(project, "back", cid)
    cand = store.load(project).panel("back").candidate(cid)
    assert cand.status == "failed" and "front" in cand.error

    (fid,) = pipeline.queue_candidates(project, ("panel", "front"), 1)
    pipeline.render_panel(project, "front", fid)
    pipeline.approve(project, ("panel", "front"), fid)
    (cid,) = pipeline.queue_candidates(project, ("panel", "back"), 1)
    pipeline.render_panel(project, "back", cid)
    p = store.load(project)
    cand = p.panel("back").candidate(cid)
    assert cand.status == "done" and cand.job_id
    assert store.path(project, cand.path).exists()
    from tests.conftest import render_runs
    wf = render_runs(fake_comfy)[-1]
    assert "IN_REF_3" not in {n["_meta"]["title"] for n in wf.values()}  # two refs used, slots 3-4 dropped


def test_comfy_failure_marks_candidate_failed(pipeline, store, project, fake_comfy):
    fake_comfy.fail = True
    (cid,) = pipeline.queue_candidates(project, ("panel", "front"), 1)
    pipeline.render_panel(project, "front", cid)
    assert store.load(project).panel("front").candidate(cid).error == "boom"


def _approve_all_panels(pipeline, project):
    for key in PANEL_KEYS:
        (cid,) = pipeline.queue_candidates(project, ("panel", key), 1)
        pipeline.render_panel(project, key, cid)
        pipeline.approve(project, ("panel", key), cid)


def test_finish_sheet_builds_composite_and_shot_list(pipeline, store, project):
    with pytest.raises(PipelineError):
        pipeline.finish_sheet(project)
    _approve_all_panels(pipeline, project)
    store.update(project, lambda p: setattr(p.options, "shot_count", 6))
    pipeline.finish_sheet(project)
    p = store.load(project)
    assert p.stage is Stage.SHOTLIST
    assert store.path(project, "sheet/composite.png").exists()
    assert len([s for s in p.shots if s.panel is None]) == 6
    assert [s.id for s in p.shots if s.panel] == ["sheet_front", "sheet_back", "sheet_three_quarter", "sheet_face_front"]


def test_shot_render_and_caption(pipeline, store, project):
    pipeline.analyze(project)
    _approve_all_panels(pipeline, project)
    store.update(project, lambda p: setattr(p.options, "shot_count", 2))
    pipeline.finish_sheet(project)
    sid = store.load(project).shots[0].id
    (cid,) = pipeline.queue_candidates(project, ("shot", sid), 1)
    pipeline.render_shot(project, sid, cid)
    pipeline.approve(project, ("shot", sid), cid)
    pipeline.caption_shot(project, sid)
    s = store.load(project).shot(sid)
    assert s.tags_caption.startswith("1girl, solo, demochr")
    assert "silver hair" not in s.tags_caption and "red hoodie" not in s.tags_caption
    assert s.nl_caption.startswith("demochr, a girl sits")


def test_add_upload_and_reconcile(pipeline, store, project):
    from tests.conftest import png_bytes
    cid = pipeline.add_upload(project, ("panel", "front"), png_bytes((64, 64)))
    assert store.load(project).panel("front").candidate(cid).status == "done"
    (qid,) = pipeline.queue_candidates(project, ("panel", "side"), 1)  # never rendered: simulates a crash
    pipeline.reconcile(project)
    c = store.load(project).panel("side").candidate(qid)
    assert c.status == "failed" and "interrupted" in c.error


def test_check_workflows_reports_missing_titles(workflows):
    del workflows.describe["3"]
    assert check_workflows(workflows) == ["describe.json: missing node titled OUT_TAGS"]


def test_check_workflows_reports_bad_ref_wiring(workflows):
    enc = workflows.shot["10"]["inputs"]
    enc["images.image_1"], enc["images.image_2"] = ["2", 0], ["1", 0]
    problems = check_workflows(workflows)
    assert any(p.startswith("shot.json: IN_REF_1") for p in problems)
    assert not any(p.startswith("sheet.json") for p in problems)



def _shot_list(pipeline, store, project, n=2):
    _approve_all_panels(pipeline, project)
    store.update(project, lambda p: setattr(p.options, "shot_count", n))
    pipeline.finish_sheet(project)


def test_reconcile_recovers_finished_job(pipeline, store, project, fake_comfy, workflows):
    (cid,) = pipeline.queue_candidates(project, ("panel", "front"), 1)
    store.update(project, lambda p: setattr(p.panel("front").candidate(cid), "job_id", "job9"))
    fake_comfy.histories["job9"] = {  # real ComfyUI shape: prompt = [number, id, prompt, extra, outputs]
        "status": {"status_str": "success", "completed": True, "messages": []},
        "outputs": {"16": {"images": [{"filename": "r.png", "subfolder": "", "type": "output"}]}},
        "prompt": [0, "job9", workflows.sheet, {}, ["16"]],
    }
    pipeline.reconcile(project)
    c = store.load(project).panel("front").candidate(cid)
    assert c.status == "done" and store.path(project, c.path).exists()


@pytest.mark.parametrize("entry", [
    {"status": {"completed": True}, "outputs": {}},  # no "prompt" key
    ValueError("not json"),                          # garbage /history body
])
def test_reconcile_survives_unexpected_history(pipeline, store, project, fake_comfy, entry):
    (cid,) = pipeline.queue_candidates(project, ("panel", "front"), 1)
    store.update(project, lambda p: setattr(p.panel("front").candidate(cid), "job_id", "job9"))
    fake_comfy.histories["job9"] = entry
    pipeline.reconcile(project)
    assert store.load(project).panel("front").candidate(cid).status == "failed"


@pytest.mark.parametrize("when", ["before_queue", "after_render"])
def test_shot_deleted_or_rebuilt_during_render_is_ignored(pipeline, store, project, fake_comfy, when):
    _shot_list(pipeline, store, project)
    (cid,) = pipeline.queue_candidates(project, ("shot", "s001"), 1)
    drop = lambda: store.update(project, lambda p: setattr(p, "shots", [s for s in p.shots if s.id != "s001"]))
    if when == "before_queue":
        fake_comfy.before_queue = drop
        pipeline.render_shot(project, "s001", cid)  # on_queued must not crash
    else:
        real = fake_comfy.download
        fake_comfy.download = lambda f: (drop(), real(f))[1]
        pipeline.render_shot(project, "s001", cid)
    assert not store.load(project).busy()


def test_rebuilt_shot_list_reusing_ids_does_not_take_old_results(pipeline, store, project, fake_comfy):
    _shot_list(pipeline, store, project)
    (cid,) = pipeline.queue_candidates(project, ("shot", "s001"), 1)
    fake_comfy.before_queue = lambda: pipeline.build_shot_list(project)  # new s001, same id, no candidates
    pipeline.render_shot(project, "s001", cid)
    assert store.load(project).shot("s001").candidates == []


def test_render_of_deleted_shot_is_a_no_op(pipeline, store, project):
    _shot_list(pipeline, store, project)
    (cid,) = pipeline.queue_candidates(project, ("shot", "s001"), 1)
    store.update(project, lambda p: setattr(p, "shots", [s for s in p.shots if s.id != "s001"]))
    pipeline.render_shot(project, "s001", cid)
    pipeline.caption_shot(project, "s001")


def test_unexpected_errors_still_end_in_failed(pipeline, store, project, fake_comfy):
    fake_comfy.fail = ValueError("odd response")
    (cid,) = pipeline.queue_candidates(project, ("panel", "front"), 1)
    pipeline.render_panel(project, "front", cid)
    assert store.load(project).panel("front").candidate(cid).error == "odd response"

    fake_comfy.fail = False
    (cid,) = pipeline.queue_candidates(project, ("panel", "front"), 1)
    store.path(project, f"sheet/front_{cid}.png").mkdir()  # the write will fail
    pipeline.render_panel(project, "front", cid)
    assert store.load(project).panel("front").candidate(cid).status == "failed"


def test_caption_errors_of_any_kind_are_recorded(pipeline, store, project, fake_comfy):
    _shot_list(pipeline, store, project)
    sid = "sheet_front"
    fake_comfy.fail = KeyError("prompt_id")
    pipeline.caption_shot(project, sid)
    assert "prompt_id" in store.load(project).shot(sid).caption_error


def test_finish_sheet_again_keeps_review_work(pipeline, store, project):
    _shot_list(pipeline, store, project)
    (cid,) = pipeline.queue_candidates(project, ("shot", "s001"), 1)
    pipeline.render_shot(project, "s001", cid)
    pipeline.approve(project, ("shot", "s001"), cid)
    (new_front,) = pipeline.queue_candidates(project, ("panel", "front"), 1)
    pipeline.render_panel(project, "front", new_front)
    pipeline.approve(project, ("panel", "front"), new_front)
    pipeline.finish_sheet(project)
    p = store.load(project)
    assert p.shot("s001").approved == cid
    assert p.shot("sheet_front").approved_path() == p.panel("front").approved_path()


def test_add_upload_normalizes_images(pipeline, store, project):
    import io
    from PIL import Image

    buf = io.BytesIO()
    Image.new("CMYK", (32, 48), (0, 0, 0, 0)).save(buf, "JPEG")
    cid = pipeline.add_upload(project, ("panel", "front"), buf.getvalue())
    with Image.open(store.path(project, store.load(project).panel("front").candidate(cid).path)) as im:
        assert im.mode == "RGB"
    with pytest.raises(PipelineError, match="not a usable image"):
        pipeline.add_upload(project, ("panel", "front"), b"not an image")
    with pytest.raises(KeyError):
        pipeline.add_upload(project, ("shot", "nope"), buf.getvalue())
    assert not list(store.dir(project).glob("shots/nope_*"))


def test_compose_sheet_puts_transparency_on_white(tmp_path):
    from PIL import Image
    from chargen.pipeline import compose_sheet

    a, b = tmp_path / "a.png", tmp_path / "b.png"
    Image.new("RGBA", (100, 150), (0, 0, 0, 0)).save(a)
    Image.new("RGB", (200, 200), (255, 0, 0)).save(b)
    sheet = compose_sheet([a, b], height=100, gap=10)
    assert sheet.size == (10 + 67 + 10 + 100 + 10, 120)
    assert sheet.getpixel((20, 50)) == (255, 255, 255)


def test_compose_sheet_follows_exif_rotation(tmp_path):
    from PIL import Image
    from chargen.pipeline import compose_sheet

    a = tmp_path / "a.jpg"  # a phone's portrait photo: stored landscape, the EXIF says rotate 90 CW
    exif = Image.Exif()
    exif[0x0112] = 6
    Image.new("RGB", (200, 100), (255, 0, 0)).save(a, "JPEG", exif=exif)
    assert compose_sheet([a], height=100, gap=10).size == (10 + 50 + 10, 120)


def test_check_workflows_reports_template_numbering_and_duplicates(workflows):
    workflows.shot["3"]["_meta"]["title"] = "IN_REF_7"
    workflows.sheet["13"]["_meta"]["title"] = "IN_SEED"
    problems = check_workflows(workflows)
    assert any(p.startswith("shot.json") and "without gaps" in p for p in problems)
    assert any(p.startswith("sheet.json") and "2 nodes titled 'IN_SEED'" in p for p in problems)



def test_reconcile_write_failure_still_fails_every_candidate(pipeline, store, project, fake_comfy, workflows):
    recoverable, plain = pipeline.queue_candidates(project, ("panel", "front"), 2)
    store.update(project, lambda p: setattr(p.panel("front").candidate(recoverable), "job_id", "job9"))
    fake_comfy.histories["job9"] = {
        "status": {"status_str": "success", "completed": True, "messages": []},
        "outputs": {"16": {"images": [{"filename": "r.png", "subfolder": "", "type": "output"}]}},
        "prompt": [0, "job9", workflows.sheet, {}, ["16"]],
    }
    store.path(project, f"sheet/front_{recoverable}.png").mkdir()  # the recovered image cannot be written
    pipeline.reconcile(project)
    assert [c.status for c in store.load(project).panel("front").candidates] == ["failed", "failed"]


def test_reconcile_offline_skips_history(pipeline, store, project, fake_comfy):
    (cid,) = pipeline.queue_candidates(project, ("panel", "front"), 1)
    store.update(project, lambda p: setattr(p.panel("front").candidate(cid), "job_id", "job9"))
    fake_comfy.history = lambda pid: (_ for _ in ()).throw(AssertionError("must not call a hung ComfyUI"))
    pipeline.reconcile(project, online=False)
    assert store.load(project).panel("front").candidate(cid).status == "failed"


def test_finish_sheet_again_keeps_captions_of_unchanged_sheet_items(pipeline, store, project):
    _shot_list(pipeline, store, project)
    pipeline.caption_shot(project, "sheet_back")
    captioned = store.load(project).shot("sheet_back").tags_caption
    assert captioned
    (new_front,) = pipeline.queue_candidates(project, ("panel", "front"), 1)
    pipeline.render_panel(project, "front", new_front)
    pipeline.approve(project, ("panel", "front"), new_front)
    pipeline.finish_sheet(project)
    p = store.load(project)
    assert p.shot("sheet_back").tags_caption == captioned  # panel unchanged: kept
    assert p.shot("sheet_front").approved_path() == p.panel("front").approved_path()  # panel changed: replaced


def test_caption_for_a_re_picked_image_reports_it(pipeline, store, project, fake_comfy):
    _shot_list(pipeline, store, project)
    first, second = pipeline.queue_candidates(project, ("shot", "s001"), 2)
    pipeline.render_shot(project, "s001", first)
    pipeline.render_shot(project, "s001", second)
    pipeline.approve(project, ("shot", "s001"), first)
    fake_comfy.before_queue = lambda: pipeline.approve(project, ("shot", "s001"), second)
    pipeline.caption_shot(project, "s001")
    s = store.load(project).shot("s001")
    assert s.tags_caption == "" and "image changed" in s.caption_error


def test_seed_goes_to_randomnoise_noise_seed(pipeline, store, project, fake_comfy, workflows):
    # The Turbo graph samples with SamplerCustomAdvanced: its seed lives on RandomNoise.noise_seed.
    workflows.sheet["14"] = {"class_type": "RandomNoise", "inputs": {"noise_seed": 0}, "_meta": {"title": "IN_SEED"}}
    (cid,) = pipeline.queue_candidates(project, ("panel", "front"), 1)
    pipeline.render_panel(project, "front", cid)
    seed = store.load(project).panel("front").candidate(cid).seed
    from tests.conftest import render_runs
    assert render_runs(fake_comfy)[-1]["14"]["inputs"] == {"noise_seed": seed}



def test_each_render_is_tagged(pipeline, store, project, fake_comfy):
    fake_comfy.tags = "1girl, solo, from behind, white_background"
    (cid,) = pipeline.queue_candidates(project, ("panel", "front"), 1)
    pipeline.render_panel(project, "front", cid)
    c = store.load(project).panel("front").candidate(cid)
    assert c.status == "done" and c.tags == ["1girl", "solo", "from behind", "white background"]
    tagger_wf = fake_comfy.runs[-1]
    assert set(node_titles(tagger_wf).values()) == {"IN_IMAGE", "Tagger", "OUT_TAGS"}


def test_tagger_failure_does_not_fail_the_render(pipeline, store, project, fake_comfy):
    real_run = fake_comfy.run

    def run(wf, on_queued=None):
        if "IN_PROMPT" not in node_titles(wf).values():
            raise ComfyError("tagger down")
        return real_run(wf, on_queued)
    fake_comfy.run = run
    (cid,) = pipeline.queue_candidates(project, ("panel", "front"), 1)
    pipeline.render_panel(project, "front", cid)
    c = store.load(project).panel("front").candidate(cid)
    assert c.status == "done" and c.tags == []


def test_analyze_error_is_recorded_and_cleared(pipeline, store, project, fake_comfy):
    fake_comfy.fail = True
    pipeline.analyze(project)
    p = store.load(project)
    assert p.analyze_error == "boom" and p.stage is Stage.NEW
    fake_comfy.fail = False
    pipeline.analyze(project)
    p = store.load(project)
    assert p.analyze_error is None and p.stage is Stage.BIBLE



def test_caption_flag_is_cleared_even_on_unexpected_errors(pipeline, store, project, monkeypatch):
    _shot_list(pipeline, store, project)
    (sid,) = pipeline.queue_captions(project, "sheet_front")
    monkeypatch.setattr("chargen.kinds.character.build_tag_caption", lambda *a: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        pipeline.caption_shot(project, sid)
    assert store.load(project).shot(sid).caption_queued is False


def test_guided_pose_renders_with_a_skeleton_reference(pipeline, store, project, fake_comfy):
    from tests.conftest import render_runs
    _shot_list(pipeline, store, project)
    store.update(project, lambda p: [setattr(p.shot("s001"), a, v) for a, v in
                                     (("pose", "walking"), ("framing", "full_body"), ("angle", "side"))])
    (cid,) = pipeline.queue_candidates(project, ("shot", "s001"), 1)
    pipeline.render_shot(project, "s001", cid)
    assert store.load(project).shot("s001").candidate(cid).status == "done"
    assert store.path(project, "shots/pose_walking_side_full_body.png").exists()
    assert any(n.endswith("shots_pose_walking_side_full_body.png") for n in fake_comfy.uploaded)
    titles = {n["_meta"]["title"] for n in render_runs(fake_comfy)[-1].values()}
    assert {"IN_REF_1", "IN_REF_2", "IN_REF_3"} <= titles and "IN_REF_4" not in titles


def test_training_models_tolerate_an_unreachable_comfy(pipeline, fake_comfy):
    def down():
        raise ComfyError("offline")
    fake_comfy.folder_paths = down
    assert pipeline.training_models() == {"DIT": None, "QWEN3": None, "VAE": None}


def test_check_workflows_skips_moss_test_without_a_moss_model(workflows):
    """An Anima-only ComfyUI: moss_test.json's models are not reported one by one (check_moss warns once)."""
    assert not any(p.startswith("moss_test.json") for p in check_workflows(workflows, {}))
    info = {"UNETLoader": {"input": {"required": {"unet_name": [["hassakuMoss2.safetensors"]]}}}}
    assert any(p.startswith("moss_test.json") for p in check_workflows(workflows, info))


def test_test_workflow_is_loaded_and_checked(workflows):
    from chargen.pipeline import check_workflows
    assert "IN_LORA" in node_titles(workflows.test).values()
    assert check_workflows(workflows) == []


# ---------- adults-only guard: nothing is generated while minor-coded tags are in an nsfw/explicit project ----------
def _minor_tagged(store, project, rating="explicit"):
    from chargen.models import Tag, TagCategory
    def apply(p):
        p.rating = rating
        p.bible.tags.append(Tag(name="loli", category=TagCategory.IDENTITY))
    store.update(project, apply)


def test_generation_is_refused_and_nothing_is_queued(pipeline, store, project):
    from chargen.pipeline import AdultsOnlyError
    _minor_tagged(store, project)
    with pytest.raises(AdultsOnlyError, match="adults only: bible: loli"):
        pipeline.queue_candidates(project, ("panel", "front"), 2)
    with pytest.raises(AdultsOnlyError):
        pipeline.queue_new_shots(project)
    p = store.load(project)
    assert not p.panel("front").candidates and p.stage is Stage.NEW  # nothing queued, nothing changed


def test_the_same_tags_are_fine_in_a_safe_project(pipeline, store, project):
    _minor_tagged(store, project, rating="safe")
    assert len(pipeline.queue_candidates(project, ("panel", "front"), 1)) == 1


def test_a_queued_candidate_fails_when_the_project_turned_unsafe_meanwhile(pipeline, store, project, fake_comfy):
    (cid,) = pipeline.queue_candidates(project, ("panel", "front"), 1)
    _minor_tagged(store, project)
    pipeline.render_panel(project, "front", cid)
    cand = store.load(project).panel("front").candidate(cid)
    assert cand.status == "failed" and "adults only" in cand.error and not fake_comfy.runs


def test_a_planned_shots_own_values_are_checked(pipeline, store, project):
    from chargen.pipeline import AdultsOnlyError
    from chargen.models import Shot
    def apply(p):
        p.rating = "nsfw"
        p.shots = [Shot(id="s001", framing="full_body", angle="front", pose="standing", expression="smile",
                        background="park", outfit="kindergarten uniform")]  # typed on the shots page
    store.update(project, apply)
    with pytest.raises(AdultsOnlyError, match="shot s001: kindergarten uniform"):
        pipeline.queue_new_shots(project)


def test_a_cast_characters_own_tags_are_checked(pipeline, store, concept_project):
    from chargen.models import CastSlot, Tag, TagCategory
    from chargen.pipeline import AdultsOnlyError
    store.create("Mia", "m.png", __import__("tests.conftest", fromlist=["png_bytes"]).png_bytes((8, 8)))
    store.update("Mia", lambda p: p.bible.tags.append(Tag(name="loli", category=TagCategory.OTHER)))

    def apply(p):
        p.rating = "explicit"
        p.bible.concept_type, p.bible.people = "action", 2
        p.bible.slots = [CastSlot(character="Mia", trigger="mia"), CastSlot()]
    store.update(concept_project, apply)
    with pytest.raises(AdultsOnlyError, match="cast character Mia: loli"):
        pipeline.queue_candidates(concept_project, ("panel", store.load(concept_project).panels[0].key), 1)


def test_training_is_refused_while_blocked(pipeline, store, project, tmp_path):
    from chargen.pipeline import AdultsOnlyError
    (store.dir(project) / "dataset").mkdir(exist_ok=True)
    (store.dir(project) / "dataset" / "dataset.toml").write_text("")
    (store.dir(project) / "dataset" / "export.json").write_text('{"rating": "explicit"}')
    pipeline.training_dir = tmp_path / "training"
    (pipeline.training_dir / "sd-scripts").mkdir(parents=True)
    _minor_tagged(store, project)
    with pytest.raises(AdultsOnlyError):
        pipeline.queue_training(project, epochs=2, dim=16, lr=1e-4)


def _imported(sid="i001", tags=("simple background", "white background")):
    from chargen.models import Candidate, Shot
    return Shot(id=sid, imported=True, framing="unknown", angle="unknown", pose="unknown", expression="unknown",
                background="unknown", candidates=[Candidate(id="import", seed=0, status="done", path=f"import/{sid}.png",
                                                            tags=list(tags))], approved="import")


def test_imported_items_have_no_plan_to_contradict(store, project):
    from chargen.captions import planned_tags
    from chargen.kinds import kind_of
    store.update(project, lambda p: p.shots.append(_imported()))
    p = store.load(project)
    s = p.shot("i001")
    assert kind_of(p).mismatches(p, s, s.candidate("import")) == []  # "plain instead of unknown" would be wrong
    assert planned_tags(s) == []


def test_rebuilding_the_shot_list_keeps_imported_items(store, pipeline, project):
    store.update(project, lambda p: p.shots.append(_imported()))
    pipeline.build_shot_list(project)
    pipeline.reroll_shot_list(project)
    assert store.load(project).shot("i001").imported


def test_imported_items_lock_nothing_on_a_concept(store, concept_project):
    from chargen.concept_prompts import shots_drawn
    from chargen.kinds import kind_of
    store.update(concept_project, lambda p: p.shots.append(_imported()))
    p = store.load(concept_project)
    assert not shots_drawn(p)  # imported images are not rendered shots: bible and sheet stay editable
    s = p.shot("i001")
    assert kind_of(p).mismatches(p, s, s.candidate("import")) == []


def test_tag_imports_reads_tags_axes_and_picks_references(store, pipeline, fake_comfy):
    from tests.conftest import png_bytes
    store.create_import("ds", "character", [("a.png", png_bytes()), ("b.png", png_bytes(color=(1, 1, 1)))])
    fake_comfy.tags = "1girl, full body, from behind, outdoors, park, tree, day"
    pipeline.tag_imports("ds")
    p = store.load("ds")
    s = p.shot("i001")
    assert "from behind" in s.candidate("import").tags
    assert (s.framing, s.angle, s.background) == ("full_body", "back", "park")
    assert p.input_images == ["import/i001.png", "import/i002.png"]


def test_tag_imports_keeps_chosen_references_and_survives_a_dead_tagger(store, pipeline, fake_comfy):
    from chargen.dataset import set_references
    from tests.conftest import png_bytes
    store.create_import("ds", "character", [("a.png", png_bytes()), ("b.png", png_bytes(color=(1, 1, 1)))])
    store.update("ds", lambda p: set_references(p, ["i002"]))
    fake_comfy.fail = True
    pipeline.tag_imports("ds")  # best effort: no exception
    p = store.load("ds")
    assert p.input_images == ["import/i002.png"] and p.shot("i001").angle == "unknown"


def test_import_then_analyze_builds_the_bible(store, pipeline):
    from tests.conftest import png_bytes
    store.create_import("ds", "character", [("a.png", png_bytes())])
    pipeline.tag_imports("ds")
    pipeline.analyze("ds")
    p = store.load("ds")
    assert p.stage == "bible" and p.bible.trigger == "dschr" and "silver hair" in p.bible.tags_in("identity")
    assert "smile" not in [t.name for t in p.bible.tags]  # per-image vocabulary is no part of the look


def test_finishing_a_concept_import_sheet_plans_nothing(store, pipeline):
    from tests.conftest import png_bytes
    from chargen.models import Candidate
    store.create_import("ci", "outfit", [("a.png", png_bytes())])
    pipeline.tag_imports("ci")

    def approve_all(p):
        p.stage = Stage.SHEET  # where Continue on the bible leaves a concept
        for panel in p.panels:
            panel.candidates = [Candidate(id="c1", seed=0, status="done", path="import/i001.png")]
            panel.approved = "c1"
    store.update("ci", approve_all)
    pipeline.finish_sheet("ci")
    p = store.load("ci")
    assert [s.id for s in p.shots] == ["i001"] and p.stage == "review"  # imported only: top-ups plan the rest


def test_tag_imports_never_writes_tags_onto_a_new_image_with_an_old_id(store, pipeline, fake_comfy):
    from tests.conftest import png_bytes
    store.create_import("ds", "character", [("a.png", png_bytes())])

    def swap():  # while the tagger reads i001, it is replaced by another image at the same path
        def apply(p):
            p.shot("i001").candidate("import").path = "import/other.png"
        store.update("ds", apply)
    fake_comfy.before_queue = swap
    pipeline.tag_imports("ds")
    assert store.load("ds").shot("i001").candidate("import").tags == []


def test_analyze_picks_references_when_the_tag_job_never_ran(store, pipeline):
    from tests.conftest import png_bytes
    store.create_import("ds", "character", [("a.png", png_bytes())])
    pipeline.analyze("ds")  # e.g. the tag job was cancelled on the queue page
    p = store.load("ds")
    assert p.input_images == ["import/i001.png"] and p.stage == "bible" and p.analyze_error is None


def test_analyze_describes_one_reference_of_an_imported_character(store, pipeline, fake_comfy):
    from tests.conftest import png_bytes
    store.create_import("ds", "character", [("a.png", png_bytes()), ("b.png", png_bytes(color=(1, 1, 1)))])
    pipeline.tag_imports("ds")
    before = len(fake_comfy.runs)
    pipeline.analyze("ds")
    assert len(fake_comfy.runs) - before == 1  # its bible uses the first description only


def test_tag_imports_stops_when_the_queue_page_stops_it(store, pipeline, fake_comfy):
    from tests.conftest import png_bytes
    store.create_import("ds", "character", [("a.png", png_bytes()), ("b.png", png_bytes(color=(1, 1, 1)))])
    fake_comfy.stop()
    pipeline.tag_imports("ds")
    p = store.load("ds")
    assert not p.input_images and not fake_comfy.runs  # no references picked from unread images


def test_imported_character_shots_need_references(store, pipeline):
    import pytest
    from chargen.kinds import kind_of
    from chargen.models import Shot
    from tests.conftest import png_bytes
    store.create_import("ds", "character", [("a.png", png_bytes())])
    p = store.load("ds")
    s = Shot(id="s001", framing="full_body", angle="front", pose="walking", expression="smile", background="park")
    with pytest.raises(ValueError, match="reference"):
        kind_of(p).shot_refs(p, s)


def _ready_import(store, pipeline, tag=True):
    """An imported character dataset past its bible (Continue moves it to REVIEW)."""
    from chargen.models import Stage
    from tests.conftest import png_bytes
    store.create_import("ds", "character", [("a.png", png_bytes())])
    if tag:
        pipeline.tag_imports("ds")
        pipeline.analyze("ds")
    store.update("ds", lambda p: setattr(p, "stage", Stage.REVIEW))


def test_top_up_plans_and_queues_the_gap(store, pipeline):
    from chargen.models import DatasetTarget
    _ready_import(store, pipeline)
    store.update("ds", lambda p: setattr(p.options, "target", DatasetTarget(min_images=3, rules={})))
    pairs = pipeline.top_up("ds")
    p = store.load("ds")
    sids = list(dict.fromkeys(sid for sid, _ in pairs))
    assert len(sids) == 3  # 2 missing x 1.5
    assert len(pairs) == 3 * p.options.candidates_per_shot
    assert p.topup_rounds == 1 and p.stage == "review"
    for sid, cid in pairs:
        pipeline.render_shot("ds", sid, cid)
    assert all(c.status == "done" for sid in sids for c in store.load("ds").shot(sid).candidates)


def test_top_up_gives_candidates_to_planned_shots_that_have_none(store, pipeline):
    from chargen.kinds import kind_of
    from chargen.models import DatasetTarget
    _ready_import(store, pipeline)
    store.update("ds", lambda p: setattr(p.options, "target", DatasetTarget(min_images=2, rules={})))
    sid = store.update("ds", lambda p: kind_of(p).fill_shot(p, None, None, None).id)  # planned, never generated
    pairs = pipeline.top_up("ds")
    assert {s for s, _ in pairs} == {sid}  # it already covers the one missing image


def test_top_up_refusals(store, pipeline):
    import pytest
    from chargen.models import DatasetTarget
    from chargen.pipeline import PipelineError
    _ready_import(store, pipeline, tag=False)
    with pytest.raises(PipelineError, match="reference"):
        pipeline.top_up("ds")  # not tagged yet: no references
    pipeline.tag_imports("ds")
    store.update("ds", lambda p: setattr(p.options, "target", DatasetTarget(min_images=1, rules={})))
    with pytest.raises(PipelineError, match="nothing to top up"):
        pipeline.top_up("ds")
    store.update("ds", lambda p: (setattr(p.options, "target", DatasetTarget(min_images=50, rules={})),
                                  setattr(p, "topup_rounds", 3)))
    with pytest.raises(PipelineError, match="3 top-ups"):
        pipeline.top_up("ds")
    assert pipeline.top_up("ds", force=True)
    assert store.load("ds").topup_rounds == 1


def test_top_up_waits_for_the_bible_and_the_sheet(store, pipeline, project):
    import pytest
    from chargen.pipeline import PipelineError
    with pytest.raises(PipelineError, match="sheet|bible"):
        pipeline.top_up(project)


def _full_import(store, pipeline, train_when_full=True):
    from chargen.models import DatasetTarget, Stage
    from tests.conftest import png_bytes
    store.create_import("ds", "character", [("a.png", png_bytes())])
    pipeline.tag_imports("ds")
    pipeline.analyze("ds")
    store.update("ds", lambda p: (setattr(p.options, "target",
                                          DatasetTarget(min_images=1, rules={}, train_when_full=train_when_full)),
                                  setattr(p, "stage", Stage.REVIEW)))


def test_dataset_filled_fires_once_per_fill(store, pipeline):
    _full_import(store, pipeline)
    store.update("ds", lambda p: setattr(p, "topup_rounds", 2))
    assert pipeline.dataset_filled("ds") is True
    assert store.load("ds").topup_rounds == 0  # full: the run of top-ups ends
    assert pipeline.dataset_filled("ds") is False  # already fired
    store.update("ds", lambda p: setattr(p, "dataset_queued", False))  # its finish_dataset job ran
    store.update("ds", lambda p: setattr(p.shot("i001"), "rejected", True))
    assert pipeline.dataset_filled("ds") is False  # not full: re-armed
    store.update("ds", lambda p: setattr(p.shot("i001"), "rejected", False))
    assert pipeline.dataset_filled("ds") is True


def test_dataset_filled_respects_the_switch_and_the_bible(store, pipeline):
    from chargen.models import Stage
    _full_import(store, pipeline, train_when_full=False)
    assert pipeline.dataset_filled("ds") is False
    store.update("ds", lambda p: (setattr(p.options.target, "train_when_full", True),
                                  setattr(p, "stage", Stage.BIBLE)))
    assert pipeline.dataset_filled("ds") is False  # its trigger word is not settled yet
    store.update("ds", lambda p: setattr(p, "stage", Stage.REVIEW))
    assert pipeline.dataset_filled("ds") is True


def test_finish_dataset_captions_exports_and_records_errors(store, pipeline, tmp_path):
    pipeline.training_dir = tmp_path  # no sd-scripts there: queue_training refuses
    _full_import(store, pipeline)
    pipeline.finish_dataset("ds")
    p = store.load("ds")
    assert p.shot("i001").tags_caption and store.path("ds", "dataset/dataset.toml").exists()
    assert p.stage == "done" and "setup-training" in p.dataset_error


def test_finish_dataset_trains_with_the_backends_defaults(store, pipeline, tmp_path, monkeypatch):
    from chargen import pipeline as pl
    (tmp_path / "sd-scripts").mkdir()
    pipeline.training_dir = tmp_path
    _full_import(store, pipeline)
    store.update("ds", lambda p: setattr(p, "dataset_error", "old"))
    runs = []
    monkeypatch.setattr(pl.Pipeline, "train", lambda self, name, run_id: runs.append((name, run_id)))
    pipeline.finish_dataset("ds")
    p = store.load("ds")
    assert runs == [("ds", p.training.id)] and p.training.status == "queued" and p.dataset_error is None


def test_stop_job_kills_the_training_of_finish_dataset(pipeline, monkeypatch):
    from types import SimpleNamespace
    from chargen import pipeline as pl
    killed = []
    monkeypatch.setattr(pl.training_proc, "cancel", killed.append)
    pipeline.stop_job(SimpleNamespace(fn=pipeline.finish_dataset, project="ds"))
    assert killed == ["ds"]


def _ready_to_train(store, pipeline, tmp_path, monkeypatch):
    """A full import with a training environment: returns the list Pipeline.train appends (name, run_id) to."""
    from chargen import pipeline as pl
    (tmp_path / "sd-scripts").mkdir(exist_ok=True)
    pipeline.training_dir = tmp_path
    _full_import(store, pipeline)
    runs = []
    monkeypatch.setattr(pl.Pipeline, "train", lambda self, name, run_id: runs.append((name, run_id)))
    return runs


def test_finish_dataset_reuses_the_last_settings_of_the_same_model(store, pipeline, tmp_path, monkeypatch):
    from chargen.models import TrainRun
    runs = _ready_to_train(store, pipeline, tmp_path, monkeypatch)
    model = store.load("ds").grid.model
    store.update("ds", lambda p: setattr(p, "training", TrainRun(status="done", epochs=7, dim=8, lr=1e-4,
                                                                 model=model)))
    pipeline.finish_dataset("ds")
    t = store.load("ds").training
    assert (t.epochs, t.dim, t.lr, t.model) == (7, 8, 1e-4, model) and runs


def test_finish_dataset_uses_the_defaults_for_another_model(store, pipeline, tmp_path, monkeypatch):
    from chargen import backends
    from chargen.models import TrainRun
    _ready_to_train(store, pipeline, tmp_path, monkeypatch)
    model = store.load("ds").grid.model
    store.update("ds", lambda p: setattr(p, "training", TrainRun(status="done", epochs=7, dim=8, lr=1e-4,
                                                                 model="other.safetensors")))
    pipeline.finish_dataset("ds")
    t, d = store.load("ds").training, backends.for_model(model).defaults
    assert (t.epochs, t.dim, t.lr, t.model) == (d.epochs, d.dim, d.lr, model)  # the Test page's model


def test_a_stop_during_finish_dataset_is_never_lost(store, pipeline, tmp_path, monkeypatch):
    from chargen import pipeline as pl
    runs = _ready_to_train(store, pipeline, tmp_path, monkeypatch)
    real_export = pl.export_dataset

    def export_then_stop(store_, name):  # the Stop button, pressed while the export runs
        out = real_export(store_, name)
        pipeline.comfy.stop()
        return out
    monkeypatch.setattr(pl, "export_dataset", export_then_stop)
    pipeline.finish_dataset("ds")
    p = store.load("ds")
    assert runs == [] and p.dataset_error == "stopped" and not p.training.active() and not p.dataset_queued


def test_a_stop_during_the_captions_stops_captioning(store, pipeline, tmp_path, monkeypatch):
    from chargen.models import Stage
    from tests.conftest import png_bytes
    runs = _ready_to_train(store, pipeline, tmp_path, monkeypatch)
    store.add_imports("ds", [("b.png", png_bytes(color=(9, 9, 9)))])
    calls = []
    monkeypatch.setattr(pipeline, "caption_shot", lambda name, sid: (calls.append(sid), pipeline.comfy.stop()))
    pipeline.finish_dataset("ds")
    assert len(calls) == 1 and runs == [] and store.load("ds").dataset_error == "stopped"


def test_finish_dataset_records_unexpected_errors(store, pipeline, monkeypatch):
    from chargen import pipeline as pl
    _full_import(store, pipeline)
    monkeypatch.setattr(pl, "export_dataset", lambda *a: (_ for _ in ()).throw(KeyError("odd")))
    pipeline.finish_dataset("ds")
    assert "odd" in store.load("ds").dataset_error


def test_finish_dataset_waits_for_the_bible(store, pipeline):
    from chargen.models import Stage
    _full_import(store, pipeline)
    store.update("ds", lambda p: setattr(p, "stage", Stage.BIBLE))
    pipeline.finish_dataset("ds")
    p = store.load("ds")
    assert "bible" in p.dataset_error and not p.shot("i001").tags_caption


def test_queue_dataset_job_once(store, pipeline):
    import pytest
    from chargen.pipeline import PipelineError
    _full_import(store, pipeline)
    pipeline.queue_dataset_job("ds")
    with pytest.raises(PipelineError, match="already queued"):
        pipeline.queue_dataset_job("ds")
    pipeline.cancelled(type("Job", (), {"fn": pipeline.finish_dataset, "args": ("ds",), "label": "x"})())
    assert not store.load("ds").dataset_queued
    pipeline.queue_dataset_job("ds")
    pipeline.reconcile("ds", online=False)
    assert not store.load("ds").dataset_queued


def test_dataset_filled_queues_behind_a_running_training(store, pipeline):
    _full_import(store, pipeline)
    store.update("ds", lambda p: setattr(p.training, "status", "running"))
    assert pipeline.dataset_filled("ds") is True  # the job waits behind the training (one worker)
    assert store.load("ds").dataset_queued
    assert pipeline.dataset_filled("ds") is False


def test_train_when_full_job(store, pipeline, monkeypatch):
    calls = []
    monkeypatch.setattr(pipeline, "finish_dataset", lambda name: calls.append(name))
    _full_import(store, pipeline)
    pipeline.train_when_full("ds")
    pipeline.train_when_full("ds")
    assert calls == ["ds"]


def test_top_up_waits_for_a_finished_sheet(store, pipeline, project):
    import pytest
    from chargen.models import Stage
    from chargen.pipeline import PipelineError
    store.update(project, lambda p: setattr(p, "stage", Stage.SHEET))
    with pytest.raises(PipelineError, match="finish the sheet"):
        pipeline.top_up(project)


def test_imports_have_no_shot_list_to_reroll(store, pipeline):
    import pytest
    from chargen.pipeline import PipelineError
    _ready_import(store, pipeline)
    with pytest.raises(PipelineError, match="imported"):
        pipeline.reroll_shot_list("ds")
