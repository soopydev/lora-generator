"""Findings of the translator's first review (2026-12-13): the guard on every render path, triggers that are caption
text, POV viewers, unread images, and cleanup while something renders."""
import random

import pytest

from chargen.comfy import ComfyClient, ComfyError
from chargen.kinds import kind_of
from chargen.kinds.translated import original_prompt
from chargen.models import Candidate, GridCell, Person
from chargen.pipeline import AdultsOnlyError
from chargen.rating import adult_warnings, generation_block
from chargen.source_lora import added_tags, raw_trigger, suggest, trigger_tags
from tests.conftest import source_runs
from tests.test_pipeline_translate import (HASSAKU, MONEY, WAI, XL, _trained, freq, inputs, library, money,  # noqa: F401
                                           probe, ready)
from tests.test_source_lora import meta
from tests.test_translated import character, concept, prompt, shot
from tests.test_web import client  # noqa: F401


def explicit(p):
    p.rating = "explicit"


def grid_project(store, pipeline, library, name, tmp_path):
    ready(store, pipeline, name)
    _trained(store, name)
    library.folders = {"loras": [str(tmp_path / "loras")]}
    store.update(name, lambda p: setattr(p.grid, "prompts", ["1girl, moneycpt"]))


# ---------- the adults-only guard ----------
def test_phrases_in_the_old_loras_fields_block(store, money):
    store.update(money, explicit)
    for field, value in (("extra", ["loli pov"]), ("trigger", "my loli"), ("file", "x\\loli_style.safetensors")):
        p = store.load(money)
        assert generation_block(p) is None
        setattr(p.source_lora, field, value)
        assert "loli" in generation_block(p), field


def test_a_phrase_in_the_training_tags_is_a_warning(store, pipeline, library):
    library.metadata[MONEY] = XL | freq(holding_money_pov=79, **{f"t{i}": 70 for i in range(400)}, loli__style__art=1)
    pipeline.create_translation("x", "action", MONEY, "explicit")
    p = store.load("x")
    assert generation_block(p) is None and any("loli style art" in w for w in adult_warnings(p))


def test_a_file_without_training_tags_is_a_warning_in_adult_projects(store, pipeline, library):
    pipeline.create_translation("x", "action", "blank.safetensors", "explicit")
    assert any("no training tags" in w for w in adult_warnings(store.load("x")))
    pipeline.create_translation("y", "action", "blank.safetensors", "safe")
    assert adult_warnings(store.load("y")) == []


def test_a_shot_prompt_is_checked_as_it_is_sent(store, pipeline, library, money):
    ready(store, pipeline, money)
    sid, cid = pipeline.top_up(money)[0]
    # words the project-level check reads as separate, harmless fields or only as whole tags
    store.update(money, lambda p: (explicit(p), setattr(p.bible, "tags", ["loli holding money"])))
    n = len(source_runs(library))
    pipeline.render_shot(money, sid, cid)
    c = store.load(money).shot(sid).candidate(cid)
    assert c.status == "failed" and "loli" in c.error and len(source_runs(library)) == n


def test_a_rating_raised_after_queueing_stops_every_render(store, pipeline, library, money, tmp_path):
    library.metadata[MONEY] = XL | freq(holding_money_pov=79, aged__down=1)
    library_info = pipeline.__dict__.pop("_loras", None)
    assert library_info is not None
    pipeline.create_translation("bad", "action", MONEY)
    grid_project(store, pipeline, library, "bad", tmp_path)
    sid, shot_cid = pipeline.top_up("bad")[0]
    cells = pipeline.queue_test_grid("bad")
    probes = pipeline.queue_probe("bad", [WAI], [0.5], "x", 9)
    store.update("bad", explicit)
    n = len(source_runs(library))
    pipeline.render_shot("bad", sid, shot_cid)
    for cid in cells:
        pipeline.render_test_cell("bad", cid)
    for cid in probes:
        pipeline.render_probe_cell("bad", cid)
    p = store.load("bad")
    assert len(source_runs(library)) == n
    assert p.shot(sid).candidate(shot_cid).status == "failed"
    assert {c.status for c in [*p.grid.cells, *p.grid.originals, *p.source_lora.probe]} == {"failed"}
    with pytest.raises(AdultsOnlyError):
        pipeline.top_up("bad")


def test_metadata_errors_are_not_read_as_no_tags(pipeline, library, monkeypatch):
    class Reply:
        def __init__(self, status):
            self.status_code, self.text = status, "x"

        def json(self):
            return {"a": "b"}

    class Http:
        status = 404

        def request(self, *a, **kw):
            return Reply(self.status)
    http = Http()
    c = ComfyClient(http=http)
    assert c.lora_metadata("x") == {}
    http.status = 500
    with pytest.raises(ComfyError):
        c.lora_metadata("x")
    http.status = 200
    assert c.lora_metadata("x") == {"a": "b"}

    real, broken = library.lora_metadata, {MONEY}

    def metadata(name):
        if name in broken:
            raise ComfyError("500")
        return real(name)
    monkeypatch.setattr(library, "lora_metadata", metadata)
    assert MONEY not in [x.file for x in pipeline.lora_library()]  # one broken file does not hide the others
    broken.clear()
    assert MONEY in [x.file for x in pipeline.lora_library()]  # and is asked for again


# ---------- triggers that are caption text ----------
def test_a_sample_caption_is_no_trigger():
    phrase = {"modelspec.trigger_phrase": "maomao, 1girl, solo, long hair, blue eyes, green hair, smile"}
    assert raw_trigger(meta({"maomao": 50, "1girl": 50, "smile": 10}, **phrase)) == "maomao"
    assert raw_trigger(phrase) == "maomao"
    assert raw_trigger({"modelspec.trigger_phrase": "red dress"}) == "red dress"  # one phrase is kept as it is
    assert raw_trigger({"modelspec.trigger_phrase": "1girl, solo"}) == ""


def test_a_trigger_of_several_tags():
    assert trigger_tags(" Mao_Mao , 1girl, solo, from below,") == ["Mao_Mao", "from below"]
    p = concept(trigger="Mao_Mao, 1girl, solo, from below")
    text = prompt(p, shot(pose="action", cast=[Person(gender="1boy")]))
    tags = text.split(", ")
    assert "1girl" not in tags and tags.count("solo") == 1 and {"Mao_Mao", "from below"} <= set(tags)
    s = shot(pose="action", cast=[Person()], tagger_tags=["1girl", "solo", "mao mao", "from below", "smile"])
    assert kind_of(p).tag_caption(p, s) == "1girl, solo, moneycpt, smile"
    assert suggest("action", {"mao mao": 9, "facesit": 9, "hug": 9}, "Mao_Mao, facesit").core == ["hug"]


def test_original_prompt_swaps_only_the_new_trigger():
    p = concept(trigger="lily (flower)", tags=[])
    p.bible.trigger = "lily"
    assert original_prompt(p, "1girl, lily").endswith(r"1girl, lily \(flower\)")
    p = concept(trigger="holding_money_pov", tags=["holding money"])
    p.bible.trigger = "money"
    assert original_prompt(p, "1girl, money").endswith("1girl, holding_money_pov, holding money")
    assert original_prompt(p, "1girl, with money bag").endswith("1girl, with holding_money_pov bag")


# ---------- the POV's viewer ----------
def test_the_second_gender_of_a_pov_is_the_viewer():
    s = suggest("action", {"kiss pov": 100, "1girl": 100, "1boy": 98, "pov": 95, "pov hands": 80}, "kiss pov")
    assert (s.people, s.genders, s.viewer, s.extra) == (1, "women", "1boy", ["pov", "pov hands"])
    s = suggest("action", {"x pov": 100, "1girl": 40, "1boy": 90, "pov": 95}, "x pov")
    assert (s.genders, s.viewer) == ("men", "1girl")
    assert suggest("action", {"female pov": 100, "1girl": 50, "1boy": 90}, "female pov").genders == "men"
    # a viewer the tags name is not the subject, also when theirs is the more frequent tag (Female_POVILLV5)
    s = suggest("action", {"female pov": 100, "1girl": 67, "1boy": 28}, "female pov")
    assert (s.genders, s.viewer) == ("men", "1girl")
    s = suggest("action", {"male pov": 100, "1girl": 90, "1boy": 95}, "male pov")
    assert (s.genders, s.viewer) == ("women", "1boy")
    s = suggest("action", {"x pov": 100, "1girl": 90, "1boy": 5, "pov": 95}, "x pov")
    assert (s.genders, s.viewer) == ("women", "")


def test_viewer_hands_decide_whether_the_viewer_is_counted():
    viewer = Person(gender="1boy")
    s = shot(pose="action", cast=[Person()], viewer=viewer)
    hands = prompt(concept(camera="pov", extra=["pov", "pov hands"]), s).split(", ")
    plain = prompt(concept(camera="pov", extra=["pov"]), s).split(", ")
    assert "1boy" in hands and "solo" not in hands
    assert "1boy" not in plain and "solo" in plain


def test_pov_test_prompts_count_the_viewer_like_the_shots(store, money):
    p = store.load(money)
    with_hands = p.model_copy(deep=True)
    with_hands.source_lora.extra = ["pov", "pov hands"]
    rows = lambda q: kind_of(q).suggest_prompts(q)
    assert rows(p) != rows(with_hands)


# ---------- verdicts ----------
def _c(tags):
    return Candidate(id="c", seed=1, status="done", tags=[t.strip() for t in tags.split(",")])


def test_verdicts_count_each_gender():
    two = concept(people=2)
    s = shot(pose="action", cast=[Person(), Person()])
    assert kind_of(two).verdict(two, s, _c("1girl, 1boy")) == ["1 woman instead of 2"]
    assert kind_of(two).verdict(two, s, _c("2girls")) == []
    assert kind_of(two).verdict(two, s, _c("2boys")) == ["no woman, though 2 were planned"]
    pov = concept(camera="pov", extra=["pov"])
    s = shot(pose="action", cast=[Person()], viewer=Person(gender="1boy"))
    assert kind_of(pov).verdict(pov, s, _c("2girls")) == ["2 women instead of 1"]
    assert kind_of(pov).verdict(pov, s, _c("1girl, 1boy")) == []
    assert kind_of(pov).verdict(pov, s, _c("1boy")) == ["no woman, though one was planned"]


def test_character_verdicts():
    p = character()
    p.source_lora.readable = ["white hair", "purple eyes", "blue collar"]
    k = kind_of(p)
    assert k.verdict(p, shot(), _c("1girl, smile")) == ["off-model: missing white hair, purple eyes, blue collar"]
    assert k.verdict(p, shot(), _c("1girl, white hair, blue collar")) == []
    assert k.verdict(p, shot(), _c("2girls, white hair, blue collar")) == ["more than one person"]
    assert k.verdict(p, shot(), _c("1boy, white hair, blue collar")) == ["a man instead of a woman"]


# ---------- planning ----------
def test_a_setting_replaces_a_background_planned_before_it():
    text = prompt(concept(setting="at a bar counter"), shot(pose="action", background="park"))
    assert "at a bar counter" in text and "park" not in text and "outdoors" not in text


def test_rejected_shots_do_not_count_in_the_rotation():
    p = concept()
    p.shots = [shot(id=f"r{i}", checkpoint=p.source_lora.checkpoints[0], rejected=True) for i in range(5)]
    p.shots.append(shot(id="s1", checkpoint=p.source_lora.checkpoints[1]))
    assert kind_of(p).fill_shot(p, None, None, random.Random(1)).checkpoint == p.source_lora.checkpoints[0]


def test_groups_get_no_portraits():
    from chargen.concept_prompts import uses_portraits
    p = concept(people=2)
    assert not uses_portraits(p)  # an old LoRA takes no images
    p.__dict__["source"] = "illustration"
    assert uses_portraits(p)  # the same project otherwise would


def test_a_top_up_loads_each_checkpoint_once(store, pipeline, library, money):
    ready(store, pipeline, money)
    pairs = pipeline.top_up(money)
    p = store.load(money)
    order = [p.shot(sid).checkpoint for sid, _ in pairs]
    assert {WAI, HASSAKU} == set(order) and sum(a != b for a, b in zip(order, order[1:])) == 1


def test_shots_send_their_size_and_negative(store, pipeline, library, money):
    store.update(money, lambda p: (setattr(p.bible, "camera", "scene"), setattr(p.bible, "people", 2)))
    ready(store, pipeline, money)
    sid, cid = pipeline.top_up(money)[0]
    pipeline.render_shot(money, sid, cid)
    wf = source_runs(library)[-1]
    assert inputs(wf, "IN_LATENT")["width"] > inputs(wf, "IN_LATENT")["height"]  # a group is landscape
    assert "worst quality" in inputs(wf, "IN_NEGATIVE")["text"] and "nsfw" in inputs(wf, "IN_NEGATIVE")["text"]


def test_a_cast_character_is_refused(client, store, library):  # noqa: F811
    from tests.test_web_translate import BIBLE, create
    create(client)
    r = client.post("/p/money/bible", data=BIBLE | {"people": "2", "camera": "scene", "slot_role_0": "",
                                                   "slot_character_0": "rika"})
    assert r.status_code == 400 and "cast" in r.text


# ---------- images not read, or dropped while they render ----------
def test_a_probe_image_the_tagger_did_not_read_is_rendered_again(store, pipeline, library, money, monkeypatch):
    with monkeypatch.context() as m:
        m.setattr(pipeline, "_tags_or_empty", lambda name, rel: [])
        probe(pipeline, money, checkpoints=(WAI,))
    old = [c.path for c in store.load(money).source_lora.probe]
    assert len(probe(pipeline, money, checkpoints=(WAI,))) == 2
    cells = store.load(money).source_lora.probe
    assert all(c.tags for c in cells) and not any(store.path(money, x).exists() for x in old)


def test_a_probe_image_dropped_while_it_renders_leaves_no_file(store, pipeline, library, money):
    cid = pipeline.queue_probe(money, [WAI], [0.8], "x", 1)[0]
    library.before_queue = lambda: store.update(money, lambda p: setattr(p.source_lora, "probe", []))
    pipeline.render_probe_cell(money, cid)
    assert not store.path(money, f"probe/{cid}.png").exists()


def test_a_queued_original_fails_after_a_restart(store, pipeline, library, money):
    cell = GridCell(id="o1", seed=0, prompt=0, epoch="original", run_id="", text="x", model=WAI, strength=0.8)
    store.update(money, lambda p: setattr(p.grid, "originals", [cell]))
    pipeline.reconcile(money)
    assert store.load(money).grid.originals[0].status == "failed"


def test_added_tags_leave_out_every_part_of_the_trigger():
    from tests.test_translated import _probed
    p = _probed(concept(tags=[], trigger="facesit, hug"), [(0, 0, "1girl"), (0, 0.8, "1girl, hug, banknote")])
    assert added_tags(p) == ["banknote"]
