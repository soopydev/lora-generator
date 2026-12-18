import json
from pathlib import Path

import pytest

from chargen.workflow import (
    CONTROLNET, WorkflowError, chain_loras, check_ref_wiring, drop_refs_beyond, find_node, has_node, load_workflow, node_titles,
    patched, ref_slots, set_input, validate_against, with_control,
)

FIX = Path(__file__).parent / "fixtures" / "workflows"
REAL = Path(__file__).parents[1] / "workflows"


def test_find_and_set_by_title():
    wf = patched(load_workflow(FIX / "shot.json"))
    set_input(wf, "IN_PROMPT", "prompt", "hello")
    assert wf[find_node(wf, "IN_PROMPT")]["inputs"]["prompt"] == "hello"
    with pytest.raises(WorkflowError, match="NOPE"):
        find_node(wf, "NOPE")


def test_patched_does_not_mutate_template():
    tpl = load_workflow(FIX / "shot.json")
    wf = patched(tpl)
    set_input(wf, "IN_SEED", "seed", 99)
    assert tpl["14"]["inputs"]["seed"] == 0


def test_drop_refs_beyond_removes_nodes_and_links():
    wf = patched(load_workflow(FIX / "shot.json"))
    assert ref_slots(wf) == 4
    drop_refs_beyond(wf, 2)
    assert "3" not in wf and "4" not in wf
    inputs = wf["10"]["inputs"]
    assert "images.image_1" in inputs and "images.image_2" in inputs
    assert "images.image_3" not in inputs and "images.image_4" not in inputs


def test_ui_format_is_rejected(tmp_path):
    p = tmp_path / "ui.json"
    p.write_text(json.dumps({"nodes": [], "links": []}))
    with pytest.raises(WorkflowError, match="Export \\(API\\)"):
        load_workflow(p)


def test_validate_against_object_info():
    wf = load_workflow(FIX / "shot.json")
    info = {
        "LoadImage": {"input": {"required": {"image": [["a.png"]]}}},
        "UNETLoader": {"input": {"required": {"unet_name": [["other.safetensors"]], "weight_dtype": [["default"]]}}},
        "CLIPLoader": {"input": {"required": {"clip_name": ["COMBO", {"options": ["qwen3vl_8b_int8_convrot.safetensors"]}], "type": [["qwen_image"]]}}},
    }
    problems = validate_against(wf, info)
    assert any("unet_name" in p and "qwen_image_2.1_turbo" in p for p in problems)
    assert any("missing node type TextEncodeQwenImage21" in p for p in problems)
    assert not any("clip_name" in p for p in problems)


def test_ref_wiring_contract():
    wf = load_workflow(FIX / "shot.json")
    assert check_ref_wiring(wf) == []
    swapped = patched(wf)
    swapped["10"]["inputs"]["images.image_1"], swapped["10"]["inputs"]["images.image_2"] = ["2", 0], ["1", 0]
    assert any("IN_REF_1" in p and "images.image_1" in p for p in check_ref_wiring(swapped))
    via_resize = patched(wf)
    via_resize["99"] = {"class_type": "ImageScale", "inputs": {"image": ["3", 0]}, "_meta": {"title": "resize"}}
    via_resize["10"]["inputs"]["images.image_3"] = ["99", 0]
    assert any("IN_REF_3" in p for p in check_ref_wiring(via_resize))


def test_ref_slots_rejects_gaps_and_find_node_rejects_duplicates():
    wf = patched(load_workflow(FIX / "shot.json"))
    wf["3"]["_meta"]["title"] = "IN_REF_7"
    with pytest.raises(WorkflowError, match="without gaps"):
        ref_slots(wf)
    wf["3"]["_meta"]["title"] = "IN_REF_1"
    with pytest.raises(WorkflowError, match="2 nodes titled"):
        find_node(wf, "IN_REF_1")


def test_validate_skips_lora_names_the_app_links_itself():
    from chargen.workflow import validate_against
    wf = {"2": {"class_type": "LoraLoaderModelOnly", "inputs": {"lora_name": "chargen_placeholder.safetensors"},
                "_meta": {"title": "IN_LORA"}}}
    info = {"LoraLoaderModelOnly": {"input": {"required": {"lora_name": [["a.safetensors"]]}}}}
    assert validate_against(wf, info) == []


def test_with_control_puts_the_controlnet_between_model_and_sampler():
    wf = load_workflow(REAL / "sheet.json")
    out = with_control(wf, "depth.png", strength=0.6, end=0.6)
    sampler = out[find_node(out, "IN_SEED")]
    cn = out[sampler["inputs"]["model"][0]]
    assert cn["class_type"] == "QwenImageDiffsynthControlnet" and cn["inputs"]["strength"] == 0.6
    assert cn["inputs"]["end_percent"] == 0.6 and cn["inputs"]["model"] == wf[find_node(wf, "IN_SEED")]["inputs"]["model"]
    assert out[find_node(out, "IN_CONTROL")]["inputs"]["image"] == "depth.png"
    assert out[cn["inputs"]["model_patch"][0]]["inputs"]["name"] == CONTROLNET
    assert find_node(wf, "IN_SEED") and not has_node(wf, "IN_CONTROL")  # the template is untouched


def test_with_control_on_the_turbo_graph_patches_the_guider():
    wf = load_workflow(REAL / "shot.json")
    out = with_control(wf, "d.png", 0.5)
    guider = next(n for n in out.values() if n["class_type"] == "CFGGuider")
    assert out[guider["inputs"]["model"][0]]["class_type"] == "QwenImageDiffsynthControlnet"


def test_with_control_on_a_graph_with_subgraph_node_ids():
    wf = load_workflow(REAL / "sheet.json")
    wf["57:12"] = {"class_type": "Note", "inputs": {}}  # a ComfyUI subgraph export
    out = with_control(wf, "d.png", 0.5)
    assert out[find_node(out, "IN_CONTROL")]["inputs"]["image"] == "d.png" and set(wf) < set(out)


def test_with_control_needs_one_sampler_and_one_vae():
    wf = load_workflow(REAL / "sheet.json")
    wf["99"] = {"class_type": "VAELoader", "inputs": {"vae_name": "x.safetensors"}}
    with pytest.raises(WorkflowError, match="exactly one"):
        with_control(wf, "d.png", 0.5)


def _linked(wf, title, key):
    return wf[find_node(wf, title)]["inputs"][key]


@pytest.mark.parametrize("name, users", [
    ("sdxl_lora", [("IN_SEED", "model", 0), ("CLIP skip 2", "clip", 1)]), ("test", [("IN_SEED", "model", 0)])])
@pytest.mark.parametrize("n", [0, 1, 3])
def test_chain_loras(name, users, n):
    template = load_workflow(REAL / f"{name}.json")
    before = json.dumps(template)
    wf = chain_loras(template, [(f"l{i}.safetensors", i / 10) for i in range(1, n + 1)])
    assert json.dumps(template) == before and not has_node(wf, "IN_LORA")
    assert all(str(v[0]) in wf for node in wf.values() for v in node["inputs"].values() if isinstance(v, list))
    source = find_node(wf, "IN_CHECKPOINT" if name == "sdxl_lora" else "IN_MODEL")
    for title, key, slot in users:  # back from whoever uses the result to the model, through every loader
        at, found = _linked(wf, title, key), []
        while at[0] != source:
            found.append((wf[at[0]]["inputs"]["lora_name"], wf[at[0]]["inputs"]["strength_model"]))
            assert at[1] == slot
            at = wf[at[0]]["inputs"][key]
        assert found[::-1] == [(f"l{i}.safetensors", i / 10) for i in range(1, n + 1)] and at[1] == slot
    if name == "sdxl_lora" and n:
        assert wf[find_node(wf, "LoRA 1")]["inputs"]["strength_clip"] == 0.1
