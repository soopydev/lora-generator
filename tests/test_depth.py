from PIL import Image

from chargen.depth import DA3_MODEL, check_depth, depth_workflow, letterbox
from chargen.workflow import CONTROLNET, find_node


def test_depth_workflow_reads_one_image():
    wf = depth_workflow("chargen_x_input_ref1.png")
    assert wf[find_node(wf, "IN_IMAGE")]["inputs"]["image"] == "chargen_x_input_ref1.png"
    assert {n["class_type"] for n in wf.values()} >= {"LoadDA3Model", "DA3Inference", "DA3Render", "SaveImage"}
    assert find_node(wf, "OUT_DEPTH")


def _split(size, horizontal: bool):
    """A map dark (40) on its first half and light (220) on the second, split along x or y."""
    im = Image.new("RGB", size, (40, 40, 40))
    w, h = size
    im.paste((220, 220, 220), (w // 2, 0, w, h) if horizontal else (0, h // 2, w, h))
    return im


def test_letterbox_continues_the_map_edges_into_the_bars(tmp_path):
    # black bars would be a hard "far" edge the ControlNet draws as a background rectangle (Batch C review)
    _split((100, 200), horizontal=True).save(tmp_path / "d.png")
    out = letterbox(tmp_path / "d.png", (400, 200))
    assert out.size == (400, 200)
    assert out.getpixel((10, 100)) == (40, 40, 40) and out.getpixel((390, 100)) == (220, 220, 220)
    assert out.getpixel((180, 100)) == (40, 40, 40) and out.getpixel((220, 100)) == (220, 220, 220)


def test_letterbox_continues_the_top_and_bottom_rows(tmp_path):
    _split((200, 100), horizontal=False).save(tmp_path / "d.png")
    out = letterbox(tmp_path / "d.png", (200, 400))
    assert out.getpixel((100, 10)) == (40, 40, 40) and out.getpixel((100, 390)) == (220, 220, 220)


def test_letterbox_scales_a_small_map_up(tmp_path):
    Image.new("RGB", (50, 100), "white").save(tmp_path / "d.png")
    out = letterbox(tmp_path / "d.png", (400, 200))
    assert out.getpixel((200, 2)) == (255, 255, 255) and out.getpixel((200, 197)) == (255, 255, 255)


def test_depth_map_is_made_once_and_letterboxed_per_size(pipeline, store, concept_project, fake_comfy):
    rel = pipeline.depth_map(concept_project, 0, (1536, 1024))
    assert rel == "sheet/control2_view1_1536x1024.png" and store.path(concept_project, rel).exists()
    with Image.open(store.path(concept_project, rel)) as im:
        assert im.size == (1536, 1024)
    assert store.path(concept_project, "input/depth_1.png").exists()
    runs = len(fake_comfy.runs)
    assert pipeline.depth_map(concept_project, 0, (1024, 1024)) == "sheet/control2_view1_1024x1024.png"
    assert len(fake_comfy.runs) == runs  # the raw map is cached
    assert store.load(concept_project).inputs() == ["input/ref1.png", "input/ref2.jpg"]  # not a reference


DEPTH_NODES = ("QwenImageDiffsynthControlnet", "DA3Inference", "DA3Render")


def test_check_depth_only_when_a_project_uses_depth_panels():
    info = {"ModelPatchLoader": {"input": {"required": {"name": [["anima-lllite-pose-1.safetensors"]]}}},
            "LoadDA3Model": {"input": {"required": {"model_name": ["COMBO", {"options": []}]}}},
            **{n: {"input": {}} for n in DEPTH_NODES}}
    assert check_depth(info, uses=False) == []
    problems = check_depth(info, uses=True)
    assert len(problems) == 2
    assert any(CONTROLNET in x and "alibaba-pai/Qwen-Image-2.1-Fun-Controlnet-Union" in x for x in problems)
    assert any(DA3_MODEL in x and "Comfy-Org/Depth-Anything-3" in x for x in problems)
    info["ModelPatchLoader"]["input"]["required"]["name"][0].append(CONTROLNET)
    info["LoadDA3Model"]["input"]["required"]["model_name"][1]["options"].append(DA3_MODEL)
    assert check_depth(info, uses=True) == []
    assert check_depth(None, uses=True) == []  # the node list could not be read: nothing to check


def test_check_depth_names_missing_nodes():
    problems = check_depth({}, uses=True)
    assert any("ModelPatchLoader" in x for x in problems) and any("LoadDA3Model" in x for x in problems)
    assert any("DA3Render" in x for x in problems) and any("QwenImageDiffsynthControlnet" in x for x in problems)
    assert all("update ComfyUI" in x for x in problems)
