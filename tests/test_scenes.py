"""Scenes: 2-3 chosen MOSS LoRAs rendered together, one per box (MossRegionalLora)."""
import json

import pytest

from chargen.scenes import Box, Scene, SceneLora, SceneSlot, SceneStore


# ---------- model and store ----------
def test_box_geometry():
    a, b = Box(x0=0, y0=0, x1=100, y1=100), Box(x0=10, y0=10, x1=50, y1=50)
    assert a.contains(b) and not b.contains(a) and a.overlap(b) == 1600 and b.area() == 1600
    assert a.overlap(Box(x0=200, y0=0, x1=300, y1=10)) == 0
    with pytest.raises(ValueError):
        Box(x0=5, y0=0, x1=5, y1=10)


def test_scene_limits():
    box = Box(x0=0, y0=0, x1=10, y1=10)
    with pytest.raises(ValueError):
        Scene(name="x", slots=[SceneSlot(box=box)] * 4)  # 2-3 people
    with pytest.raises(ValueError):
        SceneSlot(box=box, loras=[SceneLora(project="a")] * 3)  # a character and at most one concept
    with pytest.raises(ValueError):
        Scene(name="x", width=1000)  # multiple of 16


def test_scene_store_roundtrip(tmp_path):
    st = SceneStore(tmp_path)
    assert st.names() == []
    s = Scene(name="cafe", slots=[SceneSlot(loras=[SceneLora(project="Rika")], box=Box(x0=0, y0=0, x1=10, y1=10))])
    st.save(s)
    assert st.names() == ["cafe"] and st.load("cafe").slots[0].loras[0].project == "Rika"
    assert (tmp_path / "_scenes" / "cafe.json").exists()
    st.update("cafe", lambda s: setattr(s, "prompt", "a cafe"))
    assert st.load("cafe").prompt == "a cafe"
    st.image_dir("cafe").mkdir(parents=True)
    (st.image_dir("cafe") / "i1.png").write_bytes(b"x")
    st.delete("cafe")
    assert st.names() == [] and not st.image_dir("cafe").exists()


def test_scene_names_are_checked(tmp_path):
    st = SceneStore(tmp_path)
    for bad in ("../x", "_x", "a b", ""):
        with pytest.raises(ValueError):
            st.file(bad)
    with pytest.raises(FileNotFoundError):
        st.load("missing")


def test_project_list_ignores_the_scene_folder(tmp_path):
    from chargen.store import ProjectStore
    SceneStore(tmp_path).save(Scene(name="cafe"))
    assert ProjectStore(tmp_path).names() == []


# ---------- presets and box rules ----------
from chargen.scenes import PRESETS, apply_preset, box_problems  # noqa: E402

SIZES = [(1344, 896), (896, 1344), (1024, 1024)]


@pytest.mark.parametrize("preset", list(PRESETS))
@pytest.mark.parametrize("size", SIZES)
def test_every_preset_keeps_the_box_rules(preset, size):
    s = apply_preset(Scene(name="x", width=size[0], height=size[1]), preset)
    assert len(s.slots) == PRESETS[preset].people and s.preset == preset
    errors, warnings = box_problems(s)
    assert errors == [] and warnings == []


def test_a_box_inside_another_is_an_error():
    s = Scene(name="x", slots=[SceneSlot(box=Box(x0=0, y0=0, x1=800, y1=800)),
                               SceneSlot(box=Box(x0=100, y0=100, x1=500, y1=700))])
    errors, _ = box_problems(s)
    assert errors == ["box 1 contains box 2: overlapping boxes add their LoRAs, so person 2 would get both"]


def test_big_overlap_warns_and_off_canvas_is_an_error():
    s = Scene(name="x", width=1024, height=1024, slots=[SceneSlot(box=Box(x0=0, y0=0, x1=600, y1=1024)),
                                                        SceneSlot(box=Box(x0=300, y0=0, x1=1100, y1=1024))])
    errors, warnings = box_problems(s)
    assert errors == ["box 2 leaves the canvas"] and warnings and "overlap" in warnings[0]


def test_applying_a_preset_keeps_the_slots_loras_and_captions():
    s = Scene(name="x", slots=[SceneSlot(loras=[SceneLora(project="Rika")], caption="rikachr waves",
                                         box=Box(x0=0, y0=0, x1=9, y1=9))])
    s = apply_preset(s, "side")
    assert s.slots[0].loras[0].project == "Rika" and s.slots[0].caption == "rikachr waves" and len(s.slots) == 2
    assert s.objects == []
    assert [o.caption for o in apply_preset(s, "table").objects] == ["a small round wooden table"]


def test_an_unknown_preset_is_refused():
    with pytest.raises(KeyError):
        apply_preset(Scene(name="x"), "nope")


# ---------- regions JSON and the workflow ----------
from chargen.scenes import regions_json, scene_workflow  # noqa: E402
from chargen.workflow import find_node  # noqa: E402

LAYOUT = {"text_position": "suffix", "image_order": "raster", "source_tokens": "none"}


def test_regions_json_follows_the_node_schema():
    s = apply_preset(Scene(name="x"), "table")
    s.slots[0].caption, s.slots[1].caption = "rikachr drinks", "natsumechr drinks"
    doc = json.loads(regions_json(s, [[("chargen\\Rika\\r1\\rikachr.safetensors", 1.0)],
                                      [("chargen\\Natsume\\r2\\natsumechr.safetensors", 0.8)]]))
    r1, r2, table = doc["regions"]
    assert doc["version"] == 2 and r1["label"] == "character" and table["label"] == "object"
    b = s.slots[0].box
    assert r1["bbox"] == [b.y0 - 448, b.x0 - 672, b.y1 - 448, b.x1 - 672]
    assert r1["caption"] == "rikachr drinks" and table["caption"] == "a small round wooden table"
    assert r2["loras"] == [{"lora": "chargen\\Natsume\\r2\\natsumechr.safetensors", "weight": 0.8,
                            "curve": [{"x": 0.0, "y": 1.0}, {"x": 1.0, "y": 1.0}]}]
    assert "loras" not in table
    assert len({r["id"] for r in doc["regions"]}) == 3


def test_scene_workflow_inserts_the_regional_node(workflows):
    s = apply_preset(Scene(name="x", prompt="a cafe"), "side")
    before = json.dumps(workflows.moss_test, sort_keys=True)
    wf = scene_workflow(workflows.moss_test, s, "hassakuMoss2.safetensors", "{}", 7, LAYOUT)
    assert json.dumps(workflows.moss_test, sort_keys=True) == before  # the template is untouched
    rid = next(k for k, n in wf.items() if n["class_type"] == "MossRegionalLora")
    r = wf[rid]["inputs"]
    assert r["strict"] is True and (r["width"], r["height"]) == (1344, 896) and r["text_position"] == "suffix"
    assert r["caption"].endswith("a cafe") and r["steps"] == 30 and r["regions"] == "{}"
    assert all(n["class_type"] != "LoraLoaderModelOnly" for n in wf.values())
    assert wf[find_node(wf, "IN_PROMPT")]["inputs"]["text"] == [rid, 1]
    guide = next(n for n in wf.values() if n["class_type"] == "SkipLayerGuidanceDiTSimple")
    assert guide["inputs"]["model"] == [rid, 0]
    assert r["model"] == [find_node(wf, "IN_MODEL"), 0]
    assert wf[find_node(wf, "IN_SEED")]["inputs"]["seed"] == 7
    latent = wf[find_node(wf, "IN_LATENT")]["inputs"]
    assert (latent["width"], latent["height"]) == (1344, 896)
    assert wf[find_node(wf, "IN_NEGATIVE")]["inputs"]["text"] == s.negative



# ---------- review fixes ----------
def test_a_box_almost_inside_another_is_an_error():
    s = Scene(name="x", slots=[SceneSlot(box=Box(x0=0, y0=0, x1=800, y1=800)),
                               SceneSlot(box=Box(x0=100, y0=100, x1=801, y1=700))])
    errors, warnings = box_problems(s)
    assert errors and "almost all of box 2" in errors[0] and warnings == []


def test_a_scene_file_with_another_name_is_refused(tmp_path):
    st = SceneStore(tmp_path)
    st.save(Scene(name="cafe"))
    (tmp_path / "_scenes" / "copy.json").write_text((tmp_path / "_scenes" / "cafe.json").read_text())
    with pytest.raises(ValueError, match="copy"):
        st.load("copy")
    assert st.load("CAFE").name == "cafe"  # Windows: the same file


def test_triggers_match_ignoring_case():
    from chargen.scenes import with_triggers
    assert with_triggers("Rikachr waves", ["rikachr"]) == "Rikachr waves"
    assert with_triggers("", ["a", "b", "a"]) == "a, b"


def test_a_deleted_scene_leaves_no_files_for_a_new_one(tmp_path):
    st = SceneStore(tmp_path)
    st.save(Scene(name="cafe"))
    st.image_dir("cafe").mkdir()
    (st.image_dir("cafe") / "i1.png").write_bytes(b"x")
    st.delete("cafe")
    assert not any(p.name.startswith("cafe") for p in (tmp_path / "_scenes").iterdir())
