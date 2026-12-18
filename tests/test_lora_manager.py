"""What LoRA Manager, the ComfyUI extension the user keeps their LoRAs with, knows: read from its files, never needed."""
import json

import pytest

from chargen import lora_manager
from tests.conftest import manage


def prompts(*texts):
    return {"model": {"nsfw": False}, "images": [{"meta": {"prompt": t}} for t in texts]}


@pytest.fixture
def root(tmp_path):
    return tmp_path / "loras"


def read(root, *names, before=None):
    return lora_manager.read([str(root)], list(names), before)


def one(root, **data):
    manage(root, "a.safetensors", **data)
    return read(root, "a.safetensors")["a.safetensors"]


def test_reads_the_file_next_to_the_lora(root):
    x = one(root, model_name="Red  hood", base_model="Anima", tags=["clothing"], favorite=True,
            modelDescription="<p>Makes a <b>red&nbsp;hood</b>.</p><p>Use 0.7</p>",
            civitai={"model": {"nsfw": True}, "trainedWords": ["redhood, 1girl", " "],
                     "images": [{"meta": {"prompt": "1girl, red hood"}}, {"meta": None}, {}]})
    assert (x.file, x.title, x.base_model, x.tags, x.words) == (
        "a.safetensors", "Red hood", "Anima", ("clothing",), ("redhood, 1girl",))
    assert x.description == "Makes a red hood. Use 0.7" and x.prompts == ("1girl, red hood",)
    assert x.adult and x.favorite and not x.excluded


def test_comfyuis_names_and_the_same_file_name_in_two_folders(root):
    manage(root, "x.safetensors", model_name="top")
    manage(root, "Anima/x.safetensors", model_name="in Anima")
    assert {f: x.title for f, x in read(root, "x.safetensors", "Anima\\x.safetensors").items()} == {
        "x.safetensors": "top", "Anima\\x.safetensors": "in Anima"}


def test_the_first_folder_wins_as_in_comfyui(root, tmp_path):
    other = tmp_path / "other"
    manage(root, "x.safetensors", model_name="second")
    manage(other, "x.safetensors", model_name="first")
    found = lora_manager.read([str(tmp_path / "gone"), str(other), str(root)], ["x.safetensors"])
    assert found["x.safetensors"].title == "first"
    (other / "x.metadata.json").unlink()  # the file ComfyUI uses has no data: the other one's must not stand in
    assert lora_manager.read([str(other), str(root)], ["x.safetensors"]) == {}


def test_loras_without_data_are_left_out(root):
    manage(root, "a.safetensors")
    (root / "b.safetensors").write_bytes(b"")
    assert list(read(root, "a.safetensors", "b.safetensors", "gone.safetensors")) == ["a.safetensors"]


def test_excluded(root):
    assert one(root, exclude=True).excluded


def test_long_texts_are_cut_but_checked_whole(root):
    x = one(root, modelDescription="word " * 500 + "loli", civitai=prompts(*["tag, " * 400] * 8, "tag, " * 400 + "child"))
    assert len(x.description) <= 600 and len(x.prompts) == 3 and all(len(p) <= 600 for p in x.prompts)
    assert x.minors == ("loli", "child")


@pytest.mark.parametrize("tips, texts, strength", [
    ('{"strength": 0.7}', ["<lora:a:0.9>"], 0.7),
    ('{"strength_min": 0.5, "strength_max": 0.9}', [], 0.7),
    ('{"strength_max": 0.8}', [], 0.8),
    ('{"strength": -2}', [], -2), ('{"strength_min": -3, "strength_max": 3}', [], None),  # sliders
    ("{}", ["<lora:a:-3>", "<lora:a:1>", "<lora:a:1>"], None), ("{}", ["<lora:a:7>"], None),
    ('{"clip_skip": 2}', ["1girl <lora:a:0.6>", "<lora:a:0.8>", "<lora:a:1>"], 0.8),
    ("{}", ["<lora:a:0.6> <lora:other:1>"], None),  # which of them was it?
    ("not json", ["1girl"], None),
    (None, [], None),
])
def test_strength(root, tips, texts, strength):
    x = one(root, usage_tips=tips, civitai=prompts(*texts))
    assert x.strength == (None if strength is None else pytest.approx(strength))


@pytest.mark.parametrize("level, marked, adult", [(1, False, False), (4, False, False), (8, False, True),
                                                   (16, None, True), (1, True, True), (0, None, False)])
def test_adult(root, level, marked, adult):
    assert one(root, preview_nsfw_level=level, civitai={"model": {"nsfw": marked}}).adult is adult


def test_preview(root):
    (root / "pic").mkdir(parents=True)
    pic = root / "pic" / "a b.jpeg"
    pic.write_bytes(b"x")
    x = one(root, preview_url=pic.as_posix())
    assert (x.preview, x.preview_time) == (pic.as_posix(), pic.stat().st_mtime_ns)
    for url in (f"{root.as_posix()}/gone.png", "https://example.com/x.png", "a b.jpeg", "", None, 3):
        assert one(root, preview_url=url).preview == ""


def test_odd_data_only_empties_that_lora(root):
    manage(root, "b.safetensors", civitai=["odd"], modelDescription=5, tags=None, base_model=None, preview_nsfw_level="x")
    manage(root, "c.safetensors", modelDescription="fine", civitai={"images": ["odd", {"meta": {"prompt": 3}}]})
    manage(root, "d.safetensors")
    (root / "d.metadata.json").write_text("[]", encoding="utf-8")
    found = read(root, "b.safetensors", "c.safetensors", "d.safetensors")
    assert [x.description for x in found.values()] == ["", "fine", ""] and found["d.safetensors"].title == "d"


def test_a_file_that_cannot_be_read_now_keeps_what_was_known(root):
    manage(root, "a.safetensors", civitai={"model": {"nsfw": True}})
    before = read(root, "a.safetensors")
    (root / "a.metadata.json").write_text("{", encoding="utf-8")
    assert read(root, "a.safetensors") == {} and read(root, "a.safetensors", before=before) == before


def test_reading_changes_nothing(root):
    manage(root, "a.safetensors", file_path="Z:/somewhere/else/a.safetensors", preview_url="Z:/gone.png")
    (root / "b.safetensors").write_bytes(b"")
    state = lambda: {f.name: (f.read_bytes(), f.stat().st_mtime_ns) for f in root.iterdir()}
    before = state()
    read(root, "a.safetensors", "b.safetensors")
    assert state() == before
