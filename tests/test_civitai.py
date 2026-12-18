import hashlib
import json

import pytest
from PIL import Image
from PIL.PngImagePlugin import PngInfo

from chargen import civitai
from chargen.captions import has_trigger
from chargen.models import ChosenLora, ConceptBible, GridCell, Project


def cell(cid="t1", prompt=0, text="1girl, herochr, smile", epoch="000002", run_id="r1", **kw):
    return GridCell(**{"id": cid, "seed": 7, "status": "done", "path": f"test/{cid}.png", "prompt": prompt,
                       "epoch": epoch, "run_id": run_id, "text": text, "negative": "bad", "strength": 0.9,
                       "model": "Anima\\hassakuAnima_v13.safetensors"} | kw)


def project(**kw) -> Project:
    p = Project(name="SnowHero_two", **kw)
    p.bible.trigger = "herochr"
    p.lora = ChosenLora(run_id="r1", epoch="000002", backend="anima", model="anima-base-v1.0.safetensors",
                        strength=0.9, trigger="herochr")
    return p


def safetensors(path, header: dict, body: bytes):
    head = json.dumps(header).encode()
    path.write_bytes(len(head).to_bytes(8, "little") + head + body)
    return path


def comfy_png(path, steps=30, sampler="euler", **info):
    graph = {"9": {"class_type": "KSampler", "_meta": {"title": "IN_SEED"},
                   "inputs": {"steps": steps, "cfg": 5.0, "sampler_name": sampler, "scheduler": "simple", "seed": 7}}}
    meta = PngInfo()
    meta.add_text("prompt", json.dumps(graph))
    meta.add_text("workflow", '{"path": "C:/Users/someone"}')
    im = Image.new("RGB", (16, 24), (10, 200, 30))
    im.putpixel((3, 4), (1, 2, 3))
    im.save(path, pnginfo=meta)
    return path


# ---------- suggestions ----------
def test_suggested_fields_of_a_character():
    f = civitai.suggest(project(), {"steps": 30, "sampler": "Euler", "cfg": 4.0})
    assert f.name == "Snow Hero two" and f.version == "v1.0" and f.strength == 0.9
    assert f.tags[0] == "character" and "anime" in f.tags
    assert f.trigger_words == ["herochr"] and not f.mature
    assert "herochr" in f.description and "0.9" in f.description and "Euler" in f.description
    assert "None" not in f.description


def test_unknown_sampler_values_are_left_out():
    text = civitai.suggest(project()).description
    assert "None" not in text and "Sampler" not in text


@pytest.mark.parametrize("kind, tag", [("outfit", "clothing"), ("action", "action")])
def test_category_of_a_concept(kind, tag):
    p = project(bible=ConceptBible(concept_type=kind))
    p.bible.trigger = "herochr"
    assert civitai.suggest(p).tags[0] == tag


def test_the_trigger_is_the_trained_one():
    p = project()
    p.bible.trigger = "renamed"
    assert civitai.suggest(p).trigger_words == ["herochr"]


@pytest.mark.parametrize("rating, mature", [("safe", False), ("sensitive", False), ("nsfw", True), ("explicit", True)])
def test_mature_follows_the_rating(rating, mature):
    assert civitai.suggest(project(rating=rating)).mature is mature


def test_base_model_names_are_civitais():
    assert civitai.base_model("anima") == "Anima" and civitai.base_model("moss") == "MOSS Image"
    with pytest.raises(ValueError):
        civitai.base_model("other")


# ---------- showcase ----------
def test_showcase_offers_the_chosen_epochs_finished_images_only():
    p = project()
    p.grid.cells = [cell("t2", 1), cell("t1", 0), cell("old", 0, run_id="r0"), cell("e4", 0, epoch="000004"),
                    cell("q", 2, status="queued", path=None), cell("bleed", 3, text="1girl, smile")]
    p.grid.originals = [cell("o1", 0, epoch="original", run_id="")]
    assert [c.id for c in civitai.showcase(p)] == ["t1", "t2", "bleed"]
    assert civitai.default_images(p) == ["t1", "t2"]  # the row without the trigger is a check, not a picture to show


def test_no_chosen_epoch_no_showcase():
    p = project()
    p.grid.cells, p.lora = [cell()], None
    assert civitai.showcase(p) == []


def test_has_trigger_matches_whole_words():
    assert has_trigger("1girl, herochr, smile", "herochr")
    assert not has_trigger("1girl, herochr2", "herochr") and not has_trigger("1girl", "")


# ---------- files ----------
def test_autov3_ignores_the_header(tmp_path):
    a = safetensors(tmp_path / "a.safetensors", {"__metadata__": {"x": "1"}}, b"weights" * 99)
    b = safetensors(tmp_path / "b.safetensors", {"__metadata__": {"other": "longer"}}, b"weights" * 99)
    assert civitai.autov3(a) == civitai.autov3(b) == hashlib.sha256(b"weights" * 99).hexdigest()[:12]


def test_sampler_info_comes_from_the_image(tmp_path):
    assert civitai.sampler_info(comfy_png(tmp_path / "a.png", 28, "euler_ancestral")) == {
        "steps": 28, "sampler": "Euler a", "cfg": 5.0}
    Image.new("RGB", (8, 8)).save(tmp_path / "plain.png")
    assert civitai.sampler_info(tmp_path / "plain.png") == {}


def test_parameters_text():
    text = civitai.parameters(cell(text="1girl,\nherochr"), {"steps": 30, "sampler": "Euler", "cfg": 5.0}, (832, 1216),
                              "herochr", "0123456789ab")
    assert text == ("1girl, herochr <lora:herochr:0.9>\nNegative prompt: bad\n"
                    "Steps: 30, Sampler: Euler, CFG scale: 5, Seed: 7, Size: 832x1216, Model: hassakuAnima_v13, "
                    'Lora hashes: "herochr: 0123456789ab"')
    assert "Negative prompt" not in civitai.parameters(cell(negative=""), {}, (8, 8), "herochr", "0")


@pytest.mark.parametrize("text", ["plain <lora:x:1>\nSteps: 3", "caf\u00e9 \u96ea"])
def test_clean_png_keeps_the_pixels_and_only_our_text(tmp_path, text):
    src, dest = comfy_png(tmp_path / "a.png"), tmp_path / "b.png"
    civitai.clean_png(src, dest, text)
    with Image.open(src) as a, Image.open(dest) as b:
        b.load()
        assert b.info == {"parameters": text} and a.tobytes() == b.tobytes()
    assert b"someone" not in dest.read_bytes()


# ---------- description ----------
def test_description_html_escapes_and_formats():
    html = civitai.description_html("Hello <b>you</b>\nsecond line\n\n- one\n- two & three\n\nEnd")
    assert html == ("<p>Hello &lt;b&gt;you&lt;/b&gt;<br>second line</p><ul><li>one</li><li>two &amp; three</li></ul>"
                    "<p>End</p>")
    assert civitai.description_html("Use:\n- one") == "<p>Use:</p><ul><li>one</li></ul>"


# ---------- the version's training settings ----------
HEADER = {"__metadata__": {"ss_epoch": "10", "ss_steps": "4400", "ss_network_dim": "32", "ss_learning_rate": "2e-05",
                           "ss_optimizer": "bitsandbytes.optim.adamw.AdamW8bit", "modelspec.resolution": "1024x1024",
                           "ss_clip_skip": "None"}}


def test_trained_info_reads_the_loras_header(tmp_path):
    f = safetensors(tmp_path / "a.safetensors", HEADER, b"w")
    assert civitai.trained_info(f) == {"epochs": 10, "steps": 4400, "dim": 32, "lr": 2e-5, "optimizer": "AdamW8bit",
                                       "resolution": "1024x1024"}


@pytest.mark.parametrize("content", [b"", b"abc", (10 ** 12).to_bytes(8, "little") + b"{}", (2).to_bytes(8, "little") + b"[]",
                                     (2).to_bytes(8, "little") + b"{}"])
def test_trained_info_of_an_odd_file_is_empty(tmp_path, content):
    (tmp_path / "a.safetensors").write_bytes(content)
    assert civitai.trained_info(tmp_path / "a.safetensors") == {}
    assert civitai.trained_info(tmp_path / "missing.safetensors") == {}


def test_trained_info_leaves_out_what_is_not_a_number(tmp_path):
    f = safetensors(tmp_path / "a.safetensors", {"__metadata__": {"ss_steps": "None", "ss_epoch": "-1", "ss_network_dim": 8,
                                                                  "ss_learning_rate": "nan"}}, b"w")
    assert civitai.trained_info(f) == {"dim": 8}


def test_training_settings_are_suggested_for_the_version(tmp_path):
    trained = civitai.trained_info(safetensors(tmp_path / "a.safetensors", HEADER, b"w"))
    f = civitai.suggest(project(), None, trained)
    assert f.epochs == 10 and f.steps == 4400
    for text in ("Epochs: 10", "Steps: 4400", "Rank: 32", "Learning rate: 2e-05", "Base model: Anima"):
        assert text in f.notes and text not in f.description
    assert f.min_strength is None and f.max_strength is None  # nobody tested a range


def test_without_a_header_the_project_tells_the_epochs():
    f = civitai.suggest(project())
    assert f.epochs == 2 and f.steps is None and "Epochs: 2" in f.notes and "Steps" not in f.notes


@pytest.mark.parametrize("bad", [{"min_strength": 1.0}, {"max_strength": 0.5}, {"min_strength": 1.2, "max_strength": 1.1}])
def test_the_recommended_strength_lies_in_its_range(bad):
    from pydantic import ValidationError
    from chargen.models import CivitaiFields
    CivitaiFields(name="x", version="1", strength=0.8, min_strength=0.6, max_strength=1.0)
    with pytest.raises(ValidationError):
        CivitaiFields(name="x", version="1", strength=0.8, **bad)
