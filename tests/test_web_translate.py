"""The translator's pages (design 2026-12-13): picker, bible, probe, review and dataset extras, original column."""
import html

import pytest
from PIL import Image

from chargen.dataset import copy_flags, trust
from chargen.models import Candidate, GridCell, Shot, Stage
from tests.conftest import source_runs
from tests.test_pipeline_translate import HASSAKU, MONEY, WAI, _trained, library  # noqa: F401  (a fixture)
from tests.test_web import client  # noqa: F401  (a fixture)

pytestmark = pytest.mark.usefixtures("library")
BIBLE = {"trigger": "moneycpt", "old_trigger": "holding_money_pov", "extra_tags": "pov", "concept_tags": "money",
         "people": "1", "camera": "pov", "genders": "both", "style_mode": "varied", "alt_styles": "sketch",
         "caption_format": "multi", "seed": "5", "rating": "safe"}
CHAR = {"trigger": "lilychr", "old_trigger": "starlily", "extra_tags": "", "subject": "1girl",
        "tags_identity": "white hair", "tags_outfit": "bikini", "outfit_mode": "fixed", "style_mode": "locked",
        "caption_format": "multi", "seed": "1", "rating": "safe"}
PROBE = {"checkpoint": [WAI, HASSAKU], "strengths": "0.6, 0.8", "prompt": "holding_money_pov, 1girl", "seed": "3"}


def create(client, name="money", kind="action", file=MONEY, **extra):
    return client.post("/translate", data={"name": name, "kind": kind, "file": file} | extra, follow_redirects=False)


def to_dataset(client, name="money"):
    create(client, name)
    client.post(f"/p/{name}/bible", data=BIBLE | {"action": "continue"})
    client.post(f"/p/{name}/probe", data=PROBE)
    return client.post(f"/p/{name}/probe/done", data={"strength": "0.8", "checkpoint": [WAI, HASSAKU]},
                       follow_redirects=False)


# ---------- picker ----------
def test_picker_lists_the_library(client):
    assert 'href="/translate"' in client.get("/").text
    page = html.unescape(client.get("/translate").text)
    assert MONEY in page and "holding_money_pov" in page and "long hair" in page
    assert "Anima\\new" not in page and "wan.safetensors" not in page
    assert "unknown base" in page  # blank.safetensors


def test_picker_says_when_comfyui_is_down(client, fake_comfy, monkeypatch):
    from chargen.comfy import ComfyError

    def down(node=None):
        raise ComfyError("connection refused")
    monkeypatch.setattr(fake_comfy, "node_info", down)
    r = client.get("/translate")
    assert r.status_code == 200 and "connection refused" in r.text
    assert create(client).status_code == 503


def test_create_goes_to_the_bible(client, store):
    r = create(client, rating="sensitive")
    assert r.status_code == 303 and r.headers["location"] == "/p/money/bible"
    assert store.load("money").rating == "sensitive"
    assert create(client).status_code == 409
    for bad in (dict(name="a b"), dict(name="x", file="nope"), dict(name="x", file=""), dict(name="x", kind="style"),
                dict(name="x", rating="odd")):
        assert create(client, **bad).status_code == 400, bad
    assert store.names() == ["money"]


def test_index_shows_a_translated_project(client, store):
    create(client)
    store.update("money", lambda p: setattr(p, "stage", Stage.SHEET))
    page = client.get("/").text
    assert ">Probe</span>" in page and 'stage bad">Probe' not in page
    client.post("/p/money/probe", data=PROBE)
    cell = next(c for c in store.load("money").source_lora.probe if c.strength)
    assert f"/files/money/{cell.path}" in client.get("/").text


# ---------- bible ----------
def test_concept_bible_has_no_sheet_options(client):
    create(client)
    page = html.unescape(client.get("/p/money/bible").text)
    assert 'name="old_trigger" value="holding_money_pov"' in page and 'name="extra_tags" value="pov"' in page
    for gone in ('name="mannequins"', "mannequin_options", 'name="shot_count"', "concept sheet", "The references"):
        assert gone not in page, gone
    assert 'data-add-tag="holding"' in page and MONEY in page
    assert ">Probe</a>" in page and ">Sheet</a>" not in page and ">Shots</a>" not in page


def test_bible_of_a_group_casts_people_from_the_lists_only(client, store):
    create(client)
    client.post("/p/money/bible", data=BIBLE | {"people": "2", "camera": "scene"})
    page = client.get("/p/money/bible").text
    assert 'name="slot_gender_1"' in page and 'name="slot_character_1"' not in page


def test_bible_save_and_continue_to_the_probe(client, store):
    create(client)
    r = client.post("/p/money/bible", follow_redirects=False,
                    data=BIBLE | {"action": "continue", "old_trigger": " Holding_Money_POV ", "extra_tags": "POV, pov_hands"})
    assert r.headers["location"] == "/p/money/probe"
    p = store.load("money")
    assert p.stage == Stage.SHEET and p.bible.tags == ["money"] and p.panels == []
    assert p.source_lora.trigger == "Holding_Money_POV" and p.source_lora.extra == ["pov", "pov hands"]
    assert client.get("/p/money", follow_redirects=False).headers["location"] == "/p/money/probe"


def test_changing_the_camera_moves_the_pov_tag(client, store):
    create(client)
    client.post("/p/money/bible", data=BIBLE | {"camera": "scene"})
    assert store.load("money").source_lora.extra == []
    client.post("/p/money/bible", data=BIBLE | {"camera": "pov", "extra_tags": ""})
    assert store.load("money").source_lora.extra == ["pov"]


def test_character_bible(client, store):
    create(client, "lily", "character", "lily.safetensors")
    page = client.get("/p/lily/bible").text
    assert 'name="old_trigger" value="starlily"' in page and 'name="include_sheet"' not in page
    assert "Source illustration" not in page and 'name="shot_count"' not in page
    r = client.post("/p/lily/bible", data=CHAR | {"action": "continue"}, follow_redirects=False)
    assert r.headers["location"] == "/p/lily/probe"
    p = store.load("lily")
    assert p.options.include_sheet is False and p.stage == Stage.SHEET and p.source_lora.trigger == "starlily"


def test_core_tags_changed_after_the_probe_change_what_is_checked(client, store, fake_comfy):
    fake_comfy.tags = "1girl, money, banknote"
    to_dataset(client)
    assert store.load("money").source_lora.readable == ["money"]
    client.post("/p/money/bible", data=BIBLE | {"concept_tags": "banknote, purse"})
    assert store.load("money").source_lora.readable == ["banknote"]


# ---------- probe ----------
def test_probe_page_before_and_after_rendering(client, store, fake_comfy):
    create(client)
    client.post("/p/money/bible", data=BIBLE | {"action": "continue"})
    page = html.unescape(client.get("/p/money/probe").text)
    assert f'value="{WAI}" checked' in page and 'value="sam3.safetensors">' in page  # only the SDXL ones are chosen
    assert "holding_money_pov" in page and "probe/done" not in page
    fake_comfy.tags = "1girl, money, banknote"
    r = client.post("/p/money/probe", data=PROBE, follow_redirects=False)
    assert r.headers["location"] == "/p/money/probe" and len(source_runs(fake_comfy)) == 6
    page = client.get("/p/money/probe").text
    assert page.count("/files/money/probe/") == 6 and "without" in page and "probe/done" in page


def test_probe_offers_the_tags_the_lora_added(client, store):
    create(client)
    client.post("/p/money/bible", data=BIBLE | {"action": "continue"})
    client.post("/p/money/probe", data=PROBE)

    def read(p):
        for c in p.source_lora.probe:
            c.tags = ["1girl", "banknote"] if c.strength else ["1girl"]
    store.update("money", read)
    assert 'name="tag" value="banknote"' in client.get("/p/money/probe").text
    r = client.post("/p/money/probe/done", data={"strength": "0.6", "checkpoint": [WAI], "tag": ["banknote"]},
                    follow_redirects=False)
    assert r.headers["location"] == "/p/money/dataset"
    p = store.load("money")
    assert p.bible.tags == ["money", "banknote"] and p.source_lora.strength == 0.6 and p.stage == Stage.REVIEW


def test_probe_offers_tags_also_read_without_the_lora(client, store, fake_comfy):
    create(client)
    client.post("/p/money/bible", data=BIBLE | {"action": "continue", "concept_tags": ""})
    fake_comfy.tags = "1girl, money, holding money"
    client.post("/p/money/probe", data=PROBE)
    page = client.get("/p/money/probe").text
    assert 'name="tag" value="holding money"' in page and "also without it" in page
    client.post("/p/money/probe/done", data={"strength": "0.6", "checkpoint": [WAI], "tag": ["holding money"]})
    assert store.load("money").source_lora.readable == ["holding money"]


def test_probe_refuses_bad_settings_with_a_reason(client, store):
    create(client)
    assert client.post("/p/money/probe", data=PROBE).status_code == 409  # the bible comes first
    client.post("/p/money/bible", data=BIBLE | {"action": "continue"})
    for bad in ({"strengths": "much"}, {"strengths": "3"}, {"strengths": "nan"}, {"checkpoint": []}, {"seed": "x"}):
        assert client.post("/p/money/probe", data=PROBE | bad).status_code == 400, bad
    assert client.post("/p/money/probe/done", data={"strength": "0.8", "checkpoint": [WAI]}).status_code == 400
    assert client.post("/p/money/probe/done", data={"strength": "x"}).status_code == 400


def test_probe_is_only_for_translated_projects(client, store, project):
    assert client.get(f"/p/{project}/probe").status_code == 404
    assert client.post(f"/p/{project}/probe", data=PROBE).status_code == 404


def test_a_translated_project_has_no_sheet_page(client, store):
    create(client)
    client.post("/p/money/bible", data=BIBLE | {"action": "continue"})
    assert client.get("/p/money/sheet", follow_redirects=False).headers["location"] == "/p/money/probe"
    assert client.post("/p/money/sheet/done").status_code == 400
    assert store.load("money").stage == Stage.SHEET


# ---------- dataset and review ----------
def test_top_up_and_review(client, store, fake_comfy):
    assert to_dataset(client).headers["location"] == "/p/money/dataset"
    assert client.get("/p/money", follow_redirects=False).headers["location"] == "/p/money/dataset"
    assert client.get("/p/money/dataset").status_code == 200
    before = len(source_runs(fake_comfy))
    r = client.post("/p/money/dataset/topup", follow_redirects=False)
    assert r.headers["location"] == "/p/money/review" and len(source_runs(fake_comfy)) > before
    page = client.get("/p/money/review").text
    assert "waiIllustriousSDXL_v160" in page and page.count('<figure class="cand') == sum(len(s.candidates) for s in store.load("money").shots)


def test_the_concept_page_survives_every_stage(client, store):
    to_dataset(client)
    client.post("/p/money/dataset/topup")
    for page in ("bible", "probe", "review", "dataset", "captions", "test", "shots"):
        assert client.get(f"/p/money/{page}").status_code == 200, page


def _shots(store, *specs):
    """specs: (approved, rejected, tags) -> one shot each, with one done candidate"""
    def apply(p):
        p.source_lora.readable = ["money"]
        p.shots = [Shot(id=f"s{i:03}", framing="upper_body", angle="front", pose="action", expression="smile",
                        background="park", rejected=rejected, approved="c" if approved else None,
                        candidates=[Candidate(id="c", seed=1, status="done", path=f"shots/s{i:03}.png", tags=tags)])
                   for i, (approved, rejected, tags) in enumerate(specs, start=1)]
    store.update("money", apply)
    return store.load("money")


def test_trust_compares_the_verdicts_with_the_users_picks(client, store):
    create(client)
    good, bad = ["1girl", "money"], ["1girl"]
    p = _shots(store, (True, False, good), (False, True, good), (True, False, bad), (False, True, bad),
               (False, False, good), (True, False, []))  # undecided, and never read by the tagger: not counted
    assert trust(p) == {"passed": 2, "passed_rejected": 1, "flagged": 2, "flagged_approved": 1}
    store.update("money", lambda p: setattr(p, "stage", Stage.REVIEW))
    page = client.get("/p/money/dataset").text
    assert "You rejected 1 of the 2 images the tagger passed" in page and "approved 1 of the 2 it flagged" in page


def test_no_trust_line_elsewhere(client, store, project):
    assert trust(store.load(project)) is None
    assert "the tagger passed" not in client.get(f"/p/{project}/dataset").text


def test_a_near_copy_of_another_approved_image_is_flagged(client, store):
    create(client)
    p = _shots(store, (True, False, ["1girl", "money"]), (False, False, ["1girl", "money"]),
               (False, False, ["1girl", "money"]))
    ramp = Image.linear_gradient("L")
    for sid, im in (("s001", ramp), ("s002", ramp.resize((200, 200))), ("s003", ramp.rotate(270))):
        im.save(store.path("money", f"shots/{sid}.png"))
    flags = lambda i: copy_flags(p, p.shots[i], p.shots[i].candidates[0], lambda rel: store.path("money", rel))
    assert flags(0) == []  # not a copy of itself
    assert flags(1) == ["near-copy of s001"] and flags(2) == []
    p.shots[0].rejected = True
    assert flags(1) == []


# ---------- the original column ----------
def test_grid_shows_the_original_beside_the_epochs(client, store, fake_comfy, tmp_path):
    to_dataset(client)
    _trained(store, "money")
    fake_comfy.folders = {"loras": [str(tmp_path / "loras")]}
    form = {"prompt": ["1girl, moneycpt, pov", "1girl, indoors"], "negative": "", "strength": "1", "seed": "1",
            "model": "hassakuMoss2.safetensors", "action": "render"}
    client.post("/p/money/test", data=form)
    g = store.load("money").grid
    page = client.get("/p/money/test").text
    assert len(g.originals) == 2 and ">original" in page and "--cols: 2" in page
    assert all(f"/files/money/{c.path}" in page for c in g.originals) and "cand stale" not in page
    store.update("money", lambda p: setattr(p.source_lora, "strength", 1.0))
    assert client.get("/p/money/test").text.count("cand stale") == 2


def test_a_failed_original_can_be_retried(client, store, fake_comfy):
    to_dataset(client)
    _trained(store, "money")

    def failed(p):
        p.grid.prompts = ["1girl"]
        p.grid.originals = [GridCell(id="o1", seed=0, prompt=0, epoch="original", run_id="", status="failed", error="boom",
                                     text="1girl", model=WAI, strength=0.8)]
    store.update("money", failed)
    assert "/test/o1/retry" in client.get("/p/money/test").text
    client.post("/p/money/test/o1/retry")
    assert store.load("money").grid.originals[0].status == "done"


def test_other_projects_have_no_original_column(client, store, project):
    _trained(store, project)
    assert ">original" not in client.get(f"/p/{project}/test").text


# ---------- findings of the second review ----------
class HoldingWorker:
    """Keeps the jobs: the pages are seen while something is queued."""
    current = last_error = current_job = None

    def __init__(self):
        self.held = []

    def submit(self, label, fn, *args):
        self.held.append((fn, args))

    def jobs(self):
        return [type("J", (), {"project": a[0]}) for _, a in self.held]

    def pending(self):
        return len(self.held)


@pytest.fixture
def holding(store, pipeline, fake_comfy):
    from fastapi.testclient import TestClient
    from chargen.web.app import create_app
    worker = HoldingWorker()
    c = TestClient(create_app(store, pipeline, worker, fake_comfy, problems=[]))
    c.worker = worker
    return c


def text(r):
    return html.unescape(r.text)


def to_probe(client, name="money"):
    create(client, name)
    client.post(f"/p/{name}/bible", data=BIBLE | {"action": "continue"})


def test_the_probe_prompt_follows_the_bible_until_it_is_edited(client, store):
    from chargen.kinds.translated import probe_prompt
    to_probe(client)
    default = probe_prompt(store.load("money"))
    client.post("/p/money/probe", data=PROBE | {"prompt": default})
    assert "The bible changed" not in client.get("/p/money/probe").text
    client.post("/p/money/bible", data=BIBLE | {"old_trigger": "new_word"})
    page = text(client.get("/p/money/probe"))
    assert "new_word" in page.split('name="prompt"')[1].split("</textarea>")[0] and "The bible changed" in page
    client.post("/p/money/probe", data=PROBE | {"prompt": "my own words"})
    client.post("/p/money/bible", data=BIBLE | {"old_trigger": "third_word"})
    page = text(client.get("/p/money/probe"))
    assert "my own words" in page.split('name="prompt"')[1].split("</textarea>")[0]
    assert "third_word" in page and "The bible changed" in page


def test_save_and_go_to_the_probe_always_goes(client, store):
    to_dataset(client)
    go = lambda name, form: client.post(f"/p/{name}/bible", data=form, follow_redirects=False).headers["location"]
    assert go("money", BIBLE | {"action": "continue"}) == "/p/money/probe"
    assert go("money", BIBLE | {"action": "save"}) == "/p/money/bible"
    assert store.load("money").stage == Stage.REVIEW
    create(client, "lily", "character", "lily.safetensors")
    for _ in range(2):
        assert go("lily", CHAR | {"action": "continue"}) == "/p/lily/probe"
    create(client, "adult")  # blocked: stays, with the banner
    form = BIBLE | {"action": "continue", "rating": "explicit", "concept_tags": "loli"}
    assert go("adult", form) == "/p/adult/bible"


def test_the_choice_forms_defaults_can_be_submitted(client, store):
    to_probe(client)
    client.post("/p/money/probe", data=PROBE)

    def fail(p):
        c = next(c for c in p.source_lora.probe if (c.checkpoint, c.strength) == (HASSAKU, 0.8))
        c.status, c.path = "failed", None
    store.update("money", fail)
    page = text(client.get("/p/money/probe"))
    form = page.split('id="probe-done"')[1]
    assert 'name="strength" value="0.6" checked' in form  # both checkpoints have an image there
    assert "No image at 0.8 from hassaku" in form
    r = client.post("/p/money/probe/done", data={"strength": "0.8", "checkpoint": [WAI, HASSAKU]})
    assert r.status_code == 400 and 'id="refused"' in r.text and "hassaku" in r.text.split('id="refused"')[1][:300]
    client.post("/p/money/probe/done", data={"strength": "0.6", "checkpoint": [HASSAKU]})
    client.post("/p/money/probe", data=PROBE | {"checkpoint": [WAI], "strengths": "1.0"})  # none of the saved choice
    form = client.get("/p/money/probe").text.split('id="probe-done"')[1]
    assert f'value="{WAI}" checked' in form and 'value="1.0" checked' in form


def test_probe_refusals_are_shown_on_the_page(client, store, fake_comfy):
    to_probe(client)
    for bad, why in (({"strengths": "much"}, "Strengths are numbers"), ({"checkpoint": []}, "a checkpoint")):
        r = client.post("/p/money/probe", data=PROBE | bad)
        assert r.status_code == 400 and why in r.text.split('id="refused"')[1][:200]
    r = client.post("/p/money/probe/done", data={"strength": ""})
    assert r.status_code == 400 and "choose a strength" in r.text.split('id="refused"')[1][:200]
    store.update("money", lambda p: (setattr(p, "rating", "explicit"), setattr(p.bible, "tags", ["loli"])))
    r = client.post("/p/money/probe", data=PROBE)
    assert r.status_code == 409 and "adults only" in r.text.split('id="refused"')[1][:200]


def test_strengths_with_decimal_commas(client, store):
    to_probe(client)
    client.post("/p/money/probe", data=PROBE | {"strengths": "0,6; 0,8"})
    assert {c.strength for c in store.load("money").source_lora.probe} == {0, 0.6, 0.8}


def test_the_probe_warns_when_the_lora_changes_nothing(client, store, fake_comfy):
    to_probe(client)
    fake_comfy.tags = "1girl, solo, smile"
    client.post("/p/money/probe", data=PROBE)
    assert 'id="nothing-new"' in client.get("/p/money/probe").text

    def read(p):
        for c in p.source_lora.probe:
            c.tags = ["1girl", "money"] if c.strength else ["1girl"]  # a core tag, only with the LoRA
    store.update("money", read)
    assert 'id="nothing-new"' not in client.get("/p/money/probe").text


def test_missing_files_are_named_and_stop_the_rendering(client, store, fake_comfy):
    to_dataset(client)
    fake_comfy.checkpoints.remove(HASSAKU)
    assert HASSAKU in text(client.get("/p/money/probe")).split("Settings")[0]
    r = client.post("/p/money/dataset/topup")
    assert r.status_code == 409 and HASSAKU in r.text and store.load("money").shots == []
    fake_comfy.checkpoints.append(HASSAKU)
    fake_comfy.loras.remove(MONEY)
    page = text(client.get("/p/money/probe"))
    assert f"does not have {MONEY}" in page and "disabled>Render again" in page
    r = client.post("/p/money/probe", data=PROBE | {"seed": "99"})
    assert r.status_code == 400 and "does not have" in r.text


def test_the_probe_page_while_jobs_run(holding, store, pipeline):
    to_probe(holding)
    holding.post("/p/money/probe", data=PROBE)
    page = holding.get("/p/money/probe").text
    assert 'hx-get="/p/money/probe"' in page and "rendering" in page and "probe-done" not in page
    for fn, args in holding.worker.held:
        fn(*args)
    page = holding.get("/p/money/probe").text  # its jobs are still listed, like shots or a training would be
    assert "hx-get=\"/p/money/probe\"" not in page and 'id="probe-done"' in page


def test_the_shots_page_does_not_skip_the_probe(client, store):
    to_probe(client)
    assert client.get("/p/money/shots", follow_redirects=False).headers["location"] == "/p/money/dataset"
    client.post("/p/money/shots/add")
    assert client.post("/p/money/shots/generate").status_code == 409
    assert store.load("money").stage == Stage.SHEET


def test_search_finds_less_frequent_training_tags(client, fake_comfy):
    from tests.test_pipeline_translate import XL, freq
    fake_comfy.loras.append("many.safetensors")
    fake_comfy.metadata["many.safetensors"] = XL | freq(**{f"t{i}": 100 - i for i in range(20)}, umbrella=10, rareword=1)
    page = client.get("/translate").text
    assert "umbrella" in page and "rareword" not in page


def test_fields_a_translated_project_does_not_use_are_hidden_and_kept(client, store):
    create(client)
    store.update("money", lambda p: (setattr(p.bible, "description", "kept"), setattr(p.bible, "style", "ink")))
    page = client.get("/p/money/bible").text
    for gone in ('name="description"', 'name="style"', "role, e.g."):
        assert gone not in page, gone
    client.post("/p/money/bible", data=BIBLE)
    assert (store.load("money").bible.description, store.load("money").bible.style) == ("kept", "ink")
    create(client, "lily", "character", "lily.safetensors")
    page = client.get("/p/lily/bible").text
    assert 'name="description"' not in page and 'name="outfit"' not in page


def test_the_review_page_looks_up_each_file_once(client, store, monkeypatch):
    create(client)
    _shots(store, *[(True, False, ["1girl", "money"])] * 12)
    for i in range(1, 13):
        Image.new("RGB", (32, 32), (i, i, i)).save(store.path("money", f"shots/s{i:03}.png"))
    calls = []
    real = type(store).path
    monkeypatch.setattr(type(store), "path", lambda self, name, rel: calls.append(rel) or real(self, name, rel))
    assert client.get("/p/money/review").status_code == 200
    assert len(calls) < 40  # 12 x 12 without the per-page cache
