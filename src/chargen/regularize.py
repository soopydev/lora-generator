"""Regularization (prior-preservation) images.

Real run 2026-12-04: a concept LoRA trained only on images that all show the concept put it on people whose prompt
had no trigger too, and a lower LoRA strength did not separate the two. Kohya's fix is an is_reg subset: for each
dataset image, the base model's own rendering of the same caption without the trigger, captioned that way. The LoRA
then learns that without the trigger the people look as they did before, so the concept stays with the trigger.

The images are rendered by the training job (before the GPU is handed to training), cached per shot in reg/ with a
sidecar of what they were rendered from, and copied to dataset/reg/ for kohya."""
from __future__ import annotations

import re
import zlib
from pathlib import Path

from .captions import normalize_trigger
from .export import target_size
from .models import Project, Shot
from .rating import quality
from .workflow import find_node, patched, set_input

REG_DIR = "reg"
_MARK = "# chargen: regularization images (is_reg), rewritten by every training"


def reg_caption(p: Project, shot: Shot) -> str:
    """The shot's tag caption without any trigger (the concept's, and a cast character's): what the LoRA must leave
    as the base model draws it."""
    triggers = {normalize_trigger(p.bible.trigger)} | {normalize_trigger(c.trigger) for c in shot.cast if c.trigger}
    return ", ".join(t for t in (x.strip() for x in shot.tags_caption.split(",")) if t and t.lower() not in triggers)


def reg_job(p: Project, shot: Shot, image_size: tuple[int, int], rating: str | None = None) -> dict:
    """Everything a regularization image is rendered from (also its cache key); rating defaults to the
    project's (training passes the export's). The caption has no rating: the rating is added when the caption file
    is written, so a safe project keeps the images cached before ratings."""
    caption = reg_caption(p, shot)
    prompt = caption.replace("(", r"\(").replace(")", r"\)")  # ComfyUI reads "(...)" as a weight
    return {"caption": caption, "prompt": f"{quality(rating or p.rating)}, {prompt}", "negative": p.grid.negative,
            "model": p.grid.model, "seed": zlib.crc32(f"{p.name}:{shot.id}:{p.options.seed}".encode()),
            "size": list(target_size(*image_size))}


def without_lora(template: dict) -> dict:
    """A copy of a test template without its IN_LORA node: whatever used the LoRA's output (the sampler, or a
    guidance node in between) takes the base model directly."""
    wf = patched(template)
    lora = find_node(wf, "IN_LORA")
    source = wf[lora]["inputs"]["model"]
    for node in wf.values():
        for key, value in node.get("inputs", {}).items():
            if isinstance(value, list) and len(value) == 2 and str(value[0]) == lora:
                node["inputs"][key] = source
    del wf[lora]
    return wf


def reg_workflow(template: dict, job: dict) -> dict:
    """A test template (test.json, moss_test.json) without its LoRA, rendering the job."""
    wf = without_lora(template)
    set_input(wf, "IN_MODEL", "unet_name", job["model"])
    set_input(wf, "IN_PROMPT", "text", job["prompt"])
    set_input(wf, "IN_NEGATIVE", "text", job["negative"])
    set_input(wf, "IN_LATENT", "width", job["size"][0])
    set_input(wf, "IN_LATENT", "height", job["size"][1])
    set_input(wf, "IN_SEED", "seed", job["seed"])
    return wf


def with_reg_subset(toml: str, reg_dir: Path | None, repeats: int) -> str:
    """dataset.toml with chargen's is_reg subset replaced (reg_dir given) or removed (None); the rest is kept as is,
    including the user's own edits."""
    base = re.split(r"\n*" + re.escape(_MARK), toml, maxsplit=1)[0].rstrip("\n") + "\n"
    if reg_dir is None:
        return base
    import json
    return base + "\n".join([
        "",
        _MARK,
        "  [[datasets.subsets]]",
        f"  image_dir = {json.dumps(reg_dir.as_posix(), ensure_ascii=False)}",
        "  is_reg = true",
        f"  num_repeats = {repeats}",
        "",
    ])
