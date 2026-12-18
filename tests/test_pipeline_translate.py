"""Translating an old LoRA: library, project, probe, shots, originals (design 2026-12-13)."""
import json

import pytest

from chargen.models import Candidate, Shot, Stage
from chargen.pipeline import AdultsOnlyError, PipelineError
from chargen.workflow import find_node
from tests.conftest import source_runs

WAI, HASSAKU = "waiIllustriousSDXL_v160.safetensors", "hassakuXLIllustrious_v34.safetensors"
MONEY = "Illustrious\\concept\\money.safetensors"
XL = {"modelspec.architecture": "stable-diffusion-xl-v1-base/lora"}


def freq(**counts):
    return {"ss_tag_frequency": json.dumps({"img": {k.replace("__", " "): v for k, v in counts.items()}})}


@pytest.fixture
def library(fake_comfy):
    fake_comfy.loras = [MONEY, "blank.safetensors", "lily.safetensors", "Anima\\new.safetensors", "wan.safetensors"]
    fake_comfy.checkpoints = [WAI, HASSAKU, "sam3.safetensors"]
    fake_comfy.metadata = {
        MONEY: XL | freq(holding_money_pov=79, long__hair=54, holding=29, pov=17),
        "lily.safetensors": XL | freq(starlily=100, white__hair=90, bikini=60),
        "Anima\\new.safetensors": XL, "wan.safetensors": {"modelspec.architecture": "wan2.1"}}
    return fake_comfy


@pytest.fixture
def money(store, pipeline, library):
    pipeline.create_translation("money", "action", MONEY)
    return "money"


def probe(pipeline, name, checkpoints=(WAI, HASSAKU), strengths=(0.8,), prompt="holding_money_pov, 1girl", seed=3):
    ids = pipeline.queue_probe(name, list(checkpoints), list(strengths), prompt, seed)
    for cid in ids:
        pipeline.render_probe_cell(name, cid)
    return ids


def ready(store, pipeline, name):
    store.update(name, lambda p: setattr(p, "stage", Stage.SHEET))
    probe(pipeline, name)
    pipeline.finish_probe(name, 0.8, [WAI, HASSAKU], [])


def inputs(wf, title):
    return wf[find_node(wf, title)]["inputs"]


def test_library_lists_what_can_be_translated(pipeline, library):
    infos = {x.file: x for x in pipeline.lora_library()}
    assert list(infos) == [MONEY, "lily.safetensors", "blank.safetensors"]  # unknown ones last
    assert infos[MONEY].trigger == "holding_money_pov" and infos[MONEY].top[0] == "holding money pov"
    assert infos["blank.safetensors"].arch == "" and infos["lily.safetensors"].arch == "sdxl"


def test_library_asks_for_each_file_once(pipeline, library, monkeypatch):
    calls = []
    real = library.lora_metadata
    monkeypatch.setattr(library, "lora_metadata", lambda n: calls.append(n) or real(n))
    pipeline.lora_library()
    library.loras.append("later.safetensors")
    pipeline.lora_library()
    assert len(calls) == len(set(calls)) == 6


def test_create_fills_the_bible_from_the_file(store, pipeline, library, money):
    p = store.load(money)
    assert p.stage == Stage.BIBLE and p.source == "lora" and p.panels == [] and p.bible.camera == "pov"
    assert p.source_lora.trigger == "holding_money_pov" and p.source_lora.extra == ["pov"]
    assert p.bible.trigger == "moneycpt" and p.bible.tags == [] and "long hair" in p.bible.seen_tags
    assert p.source_lora.tags["long hair"] == 54 and p.options.reg_images
    assert p.options.style_mode == "varied"  # like an imported concept: the trigger must not learn one look
    pipeline.create_translation("lily", "character", "lily.safetensors", "sensitive")
    q = store.load("lily")
    assert q.rating == "sensitive" and [t.name for t in q.bible.tags] == ["white hair", "bikini"]
    assert q.bible.trigger == "lilychr"


def test_create_refuses_what_it_cannot_render(store, pipeline, library):
    for file in ("Anima\\new.safetensors", "nope.safetensors"):
        with pytest.raises(PipelineError):
            pipeline.create_translation("x", "action", file)
    with pytest.raises(ValueError):
        pipeline.create_translation("x", "style", MONEY)
    assert store.names() == []


def test_probe_renders_each_checkpoint_without_and_with_the_lora(store, pipeline, library, money):
    ids = probe(pipeline, money, strengths=(0.6, 1.0))
    runs = source_runs(library)
    assert len(ids) == len(runs) == 6
    got = [(inputs(w, "IN_CHECKPOINT")["ckpt_name"], inputs(w, "IN_LORA")["strength_model"]) for w in runs]
    assert got == [(c, s) for c in (WAI, HASSAKU) for s in (0, 0.6, 1.0)]  # one checkpoint load after the other
    assert {inputs(w, "IN_SEED")["seed"] for w in runs} == {3}
    assert all(inputs(w, "IN_LORA")["lora_name"] == MONEY for w in runs)
    cells = store.load(money).source_lora.probe
    assert all(c.status == "done" and c.tags and store.path(money, c.path).exists() for c in cells)


def test_probe_again_keeps_the_unchanged_images(store, pipeline, library, money):
    first = probe(pipeline, money)
    gone = store.load(money).source_lora.cell(first[3]).path
    again = probe(pipeline, money, checkpoints=(WAI,), strengths=(0.8, 1.0))
    assert len(again) == 1  # only 1.0 on the first checkpoint is new
    assert len(store.load(money).source_lora.probe) == 3 and not store.path(money, gone).exists()


def test_probe_checks_its_settings(pipeline, library, money):
    for kw in ({"checkpoints": []}, {"strengths": []}, {"strengths": [3]}, {"prompt": " "}, {"checkpoints": ["x"]}):
        with pytest.raises(PipelineError):
            probe(pipeline, money, **kw)


def test_a_failed_probe_image_says_why(store, pipeline, library, money):
    library.fail = True
    probe(pipeline, money, checkpoints=(WAI,))
    assert {(c.status, c.error) for c in store.load(money).source_lora.probe} == {("failed", "boom")}


def test_finish_probe_opens_the_dataset_page(store, pipeline, library, money):
    store.update(money, lambda p: setattr(p, "stage", Stage.SHEET))
    with pytest.raises(PipelineError, match="probe"):
        pipeline.top_up(money)
    library.tags = "1girl, money, smile"
    probe(pipeline, money)
    with pytest.raises(PipelineError):
        pipeline.finish_probe(money, 0.8, [], [])
    with pytest.raises(PipelineError):  # never rendered at 1.2
        pipeline.finish_probe(money, 1.2, [WAI], [])
    pipeline.finish_probe(money, 0.8, [HASSAKU], ["money"])
    p = store.load(money)
    assert p.stage == Stage.REVIEW and p.bible.tags == ["money"]
    assert p.source_lora.checkpoints == [HASSAKU] and p.source_lora.readable == ["money"]


def test_added_character_tags_keep_their_category(store, pipeline, library):
    pipeline.create_translation("lily", "character", "lily.safetensors")
    store.update("lily", lambda p: setattr(p, "stage", Stage.SHEET))
    probe(pipeline, "lily")
    pipeline.finish_probe("lily", 0.8, [WAI], ["purple eyes", "hat"])
    b = store.load("lily").bible
    assert "purple eyes" in [t.name for t in b.tags if t.category == "identity"]
    assert "hat" in [t.name for t in b.tags if t.category == "outfit"]


def test_top_up_draws_with_the_old_lora(store, pipeline, library, money):
    ready(store, pipeline, money)
    before = len(library.runs)
    pairs = pipeline.top_up(money)
    for sid, cid in [*pairs[:2], *pairs[-2:]]:  # sorted by checkpoint
        pipeline.render_shot(money, sid, cid)
    runs = source_runs(library)[-4:]
    p = store.load(money)
    assert {inputs(w, "IN_CHECKPOINT")["ckpt_name"] for w in runs} == {WAI, HASSAKU}
    assert all(inputs(w, "IN_LORA")["strength_clip"] == 0.8 for w in runs)
    assert all("holding_money_pov" in inputs(w, "IN_PROMPT")["text"] for w in runs)
    shot = p.shot(pairs[0][0])
    c = shot.candidate(pairs[0][1])
    assert c.status == "done" and c.tags and inputs(runs[0], "IN_SEED")["seed"] == c.seed
    assert len(library.runs) - before == 8  # a render and a tagger pass each: no edits


def test_a_shot_of_a_dropped_checkpoint_uses_a_chosen_one(store, pipeline, library, money):
    ready(store, pipeline, money)

    def apply(p):
        p.source_lora.checkpoints = [WAI]
        p.shots = [Shot(id="s001", framing="upper_body", angle="front", pose="action", expression="smile",
                        background="white", checkpoint=HASSAKU, candidates=[Candidate(id="c1", seed=5)])]
    store.update(money, apply)
    pipeline.render_shot(money, "s001", "c1")
    assert inputs(source_runs(library)[-1], "IN_CHECKPOINT")["ckpt_name"] == WAI
    assert store.load(money).shot("s001").checkpoint == WAI  # the review page shows what was used


def test_stored_minor_tags_block_an_adult_project(store, pipeline, library):
    library.metadata[MONEY] = XL | freq(holding_money_pov=79, aged__down=1)
    pipeline.create_translation("bad", "action", MONEY, "explicit")
    with pytest.raises(AdultsOnlyError, match="aged down"):
        probe(pipeline, "bad")
    pipeline.create_translation("fine", "action", MONEY, "safe")
    assert probe(pipeline, "fine")
    store.update("fine", lambda p: setattr(p, "rating", "nsfw"))  # a rating raised later is refused as well
    with pytest.raises(AdultsOnlyError):
        pipeline.queue_probe("fine", [WAI], [1.0], "x", 1)


def test_a_rare_minor_tag_survives_the_snapshot(store, pipeline, library):
    library.metadata[MONEY] = XL | freq(**{f"tag{i}": 1000 - i for i in range(600)}, aged__down=1)
    pipeline.create_translation("bad", "action", MONEY, "nsfw")
    tags = store.load("bad").source_lora.tags
    assert "aged down" in tags and len(tags) < 400


def test_a_minor_probe_prompt_is_refused(store, pipeline, library):
    pipeline.create_translation("x", "action", MONEY, "nsfw")
    with pytest.raises(AdultsOnlyError):
        pipeline.queue_probe("x", [WAI], [0.8], "a teenager", 1)


def test_restart_and_cancel_fail_queued_probe_images(store, pipeline, library, money):
    from chargen.worker import Job
    a, b = pipeline.queue_probe(money, [WAI], [0.8], "x", 1)
    pipeline.cancelled(Job(1, "x", pipeline.render_probe_cell, (money, a)))
    lora = store.load(money).source_lora
    assert (lora.cell(a).status, lora.cell(a).error) == ("failed", "cancelled") and lora.cell(b).status == "queued"
    pipeline.reconcile(money)
    assert store.load(money).source_lora.cell(b).status == "failed"


def _trained(store, name):
    lora = store.dir(name) / "lora"
    lora.mkdir(exist_ok=True)
    trigger = store.load(name).bible.trigger
    (lora / f"{trigger}.safetensors").write_bytes(b"x")
    (lora / "run.json").write_text(json.dumps({"run_id": "r1", "name": trigger, "backend": "moss",
                                               "model": "hassakuMoss2.safetensors"}), encoding="utf-8")


def test_the_grid_renders_the_old_lora_beside_the_epochs(store, pipeline, library, money, tmp_path):
    ready(store, pipeline, money)
    _trained(store, money)
    library.folders = {"loras": [str(tmp_path / "loras")]}
    head = "masterpiece, best quality, score_7, safe, 1girl, "
    store.update(money, lambda p: setattr(p.grid, "prompts", [head + "moneycpt, pov", head + "indoors"]))
    ids = pipeline.queue_test_grid(money)
    assert len(ids) == 4
    n = len(library.runs)
    for cid in ids:
        pipeline.render_test_cell(money, cid)
    old = source_runs(library)[-2:]
    assert "holding_money_pov" in inputs(old[0], "IN_PROMPT")["text"]
    assert "holding_money_pov" not in inputs(old[1], "IN_PROMPT")["text"]
    assert inputs(old[0], "IN_CHECKPOINT")["ckpt_name"] == WAI and len(library.runs) == n + 4
    g = store.load(money).grid
    assert [c.status for c in g.originals] == ["done"] * 2 and len(g.cells) == 2
    store.update(money, lambda p: setattr(p.grid, "strength", 0.5))  # the new LoRA's strength: the originals stay
    assert len(pipeline.queue_test_grid(money)) == 2
    gone = g.originals[0].path
    store.update(money, lambda p: setattr(p.source_lora, "strength", 1.0))
    pipeline.queue_test_grid(money)
    assert not store.path(money, gone).exists()


def test_other_projects_have_no_originals(store, pipeline, project):
    assert pipeline.originals_todo(store.load(project)) == ([], [])


def test_a_translated_project_has_no_shot_list(store, pipeline, library, money):
    ready(store, pipeline, money)
    with pytest.raises(PipelineError):
        pipeline.reroll_shot_list(money)
