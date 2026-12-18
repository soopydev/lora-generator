"""Depth maps for depth-guided concept panels: ComfyUI's native Depth Anything 3 (design 2026-12-08)."""
from __future__ import annotations

from pathlib import Path

from PIL import Image

from .workflow import CONTROLNET, _options

DA3_MODEL = "depth_anything_3_mono_large.safetensors"  # Comfy-Org/Depth-Anything-3, models/geometry_estimation
# node class -> (its model input, the file, where to get it)
_MODELS = {
    "ModelPatchLoader": ("name", CONTROLNET, "huggingface.co/alibaba-pai/Qwen-Image-2.1-Fun-Controlnet-Union into "
                                             "ComfyUI's models/model_patches"),
    "LoadDA3Model": ("model_name", DA3_MODEL, "huggingface.co/Comfy-Org/Depth-Anything-3 (geometry_estimation/) into "
                                              "ComfyUI's models/geometry_estimation"),
}
_NODES = ("ModelPatchLoader", "QwenImageDiffsynthControlnet", "LoadDA3Model", "DA3Inference", "DA3Render")


def check_depth(object_info: dict | None, uses: bool) -> list[str]:
    """The depth-panel setup against the running ComfyUI, only when a project uses depth panels: the ControlNet,
    Depth Anything 3 and their native nodes. object_info None: the node list could not be read, nothing is checked."""
    if not uses or object_info is None:
        return []
    problems = [f"depth-guided panels need ComfyUI's {cls} node: update ComfyUI"
                for cls in _NODES if cls not in object_info]
    for cls, (key, file, source) in _MODELS.items():
        if cls not in object_info:
            continue
        spec = object_info[cls].get("input", {})
        if file not in (_options({**spec.get("required", {}), **spec.get("optional", {})}.get(key)) or []):
            problems.append(f"depth-guided panels need {file}: download it from {source}")
    return problems


def depth_workflow(image: str) -> dict:
    """Near is white. The DA3 nodes take their dynamic-combo sub-inputs as "<input>.<sub>" (ComfyUI's
    finalize_prefix): verified on the GPU, 2026-12-09."""
    return {
        "1": {"class_type": "LoadImage", "inputs": {"image": image}, "_meta": {"title": "IN_IMAGE"}},
        "2": {"class_type": "LoadDA3Model", "inputs": {"model_name": DA3_MODEL, "weight_dtype": "default"}},
        "3": {"class_type": "DA3Inference", "inputs": {"da3_model": ["2", 0], "image": ["1", 0], "resolution": 1008,
                                                        "resize_method": "upper_bound_resize", "mode": "mono"}},
        "4": {"class_type": "DA3Render", "inputs": {"da3_geometry": ["3", 0], "output": "depth",
                                                     "output.normalization": "v2_style",
                                                     "output.apply_sky_clip": False}},
        "5": {"class_type": "SaveImage", "inputs": {"images": ["4", 0], "filename_prefix": "chargen/depth"},
              "_meta": {"title": "OUT_DEPTH"}},
    }


def letterbox(src: Path, size: tuple[int, int]) -> Image.Image:
    """The map scaled to fit inside `size` (up or down) and centred, the shape of the panel it controls. The bars
    continue the map's own edge columns (or rows): flat black bars were a hard depth edge the ControlNet drew as a
    differently toned background rectangle (GPU check, 2026-12-09)."""
    with Image.open(src) as im:
        img = im.convert("RGB")
    scale = min(size[0] / img.width, size[1] / img.height)
    img = img.resize((max(1, round(img.width * scale)), max(1, round(img.height * scale))), Image.BICUBIC)
    w, h = img.size
    x, y = (size[0] - w) // 2, (size[1] - h) // 2
    right, bottom = size[0] - x - w, size[1] - y - h
    out = Image.new("RGB", size)
    out.paste(img, (x, y))
    if x:
        out.paste(img.crop((0, 0, 1, h)).resize((x, h)), (0, y))
    if right:
        out.paste(img.crop((w - 1, 0, w, h)).resize((right, h)), (x + w, y))
    if y:
        out.paste(img.crop((0, 0, w, 1)).resize((w, y)), (x, 0))
    if bottom:
        out.paste(img.crop((0, h - 1, w, h)).resize((w, bottom)), (x, y + h))
    return out
