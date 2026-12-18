"""Scenes (design 2026-12-07): 2-3 projects' chosen MOSS-Image LoRAs rendered together, each LoRA only inside its
person's box (the MossRegionalLora custom node). Overlapping boxes ADD their LoRAs there, so a box must never
contain another and should overlap only where the bodies touch (MOSS spike round 2). Scenes are not tied to a
project: <projects>/_scenes/<name>.json, images in <projects>/_scenes/<name>/."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Literal

from pydantic import Field, model_validator

from .backends import MOSS
from .models import Rating, _Model
from .rating import quality
from .regularize import without_lora
from .store import JsonStore
from .workflow import find_node, set_input

SCENES_DIR = "_scenes"  # never a project name: those start with a letter or digit


class Box(_Model):
    """Canvas pixels, top-left origin."""
    x0: int
    y0: int
    x1: int
    y1: int

    @model_validator(mode="after")
    def _ordered(self):
        if self.x1 <= self.x0 or self.y1 <= self.y0:
            raise ValueError(f"empty box {self.x0},{self.y0},{self.x1},{self.y1}")
        return self

    def area(self) -> int:
        return (self.x1 - self.x0) * (self.y1 - self.y0)

    def contains(self, o: "Box") -> bool:
        return self.x0 <= o.x0 and self.y0 <= o.y0 and self.x1 >= o.x1 and self.y1 >= o.y1

    def overlap(self, o: "Box") -> int:
        w = min(self.x1, o.x1) - max(self.x0, o.x0)
        h = min(self.y1, o.y1) - max(self.y0, o.y0)
        return max(w, 0) * max(h, 0)


class SceneLora(_Model):
    project: str
    strength: float | None = Field(None, ge=0, le=2)  # None: the chosen epoch's strength


class SceneSlot(_Model):
    """One person: a character LoRA, optionally a concept LoRA (an outfit, an action) in the same box."""
    loras: list[SceneLora] = Field(default_factory=list, max_length=2)
    caption: str = ""  # the box's layout caption; starts with the triggers
    box: Box


class SceneObject(_Model):
    """A box with a caption and no LoRA (a table)."""
    caption: str
    box: Box


class SceneImage(_Model):
    id: str
    seed: int
    key: str  # settings fingerprint (Pipeline.scene_plan): images of other settings show as stale
    status: Literal["queued", "done", "failed"] = "queued"
    path: str | None = None  # file name inside _scenes/<name>/
    job_id: str | None = None
    error: str | None = None


class Scene(_Model):
    name: str
    prompt: str = ""  # the layout prompt's summary caption
    negative: str = MOSS.negative
    width: int = Field(1344, ge=256, le=2048, multiple_of=16)
    height: int = Field(896, ge=256, le=2048, multiple_of=16)
    model: str = ""  # "" = the base model the first person's LoRA was trained on
    seed: int = Field(0, ge=0)
    count: int = Field(4, ge=1, le=8)
    rating: Rating = "safe"
    preset: str = "table"
    slots: list[SceneSlot] = Field(default_factory=list, max_length=3)  # draw order: the front person last
    objects: list[SceneObject] = Field(default_factory=list, max_length=4)
    images: list[SceneImage] = Field(default_factory=list)

    def image(self, iid: str) -> SceneImage | None:
        return next((i for i in self.images if i.id == iid), None)

    def busy(self) -> bool:
        return any(i.status == "queued" for i in self.images)


class SceneStore(JsonStore[Scene]):
    folder, model, what = SCENES_DIR, Scene, "scene"


# ---------- layout presets and box rules ----------
F = tuple[float, float, float, float]  # x0, y0, x1, y1 as fractions of the canvas


@dataclass(frozen=True)
class Preset:
    label: str
    people: int
    slots: tuple[F, ...]  # draw order: the person behind first, the one in front last
    objects: tuple[tuple[str, F], ...] = ()


TABLE = ("a small round wooden table", (0.28, 0.67, 0.72, 1.0))
PRESETS: dict[str, Preset] = {
    "side": Preset("side by side", 2, ((0.06, 0.07, 0.48, 0.98), (0.52, 0.07, 0.94, 0.98))),
    "table": Preset("facing across a table", 2, ((0.06, 0.07, 0.476, 0.98), (0.524, 0.07, 0.94, 0.98)), (TABLE,)),
    "behind": Preset("one behind the other (hug)", 2, ((0.476, 0.033, 0.908, 1.0), (0.149, 0.156, 0.61, 1.0))),
    "handover": Preset("handing something over", 2, ((0.045, 0.07, 0.536, 0.98), (0.464, 0.07, 0.955, 0.98)),
                       (TABLE,)),
    "row3": Preset("three in a row", 3, ((0.03, 0.07, 0.34, 0.98), (0.345, 0.07, 0.655, 0.98),
                                         (0.66, 0.07, 0.97, 0.98))),
    "front2_back1": Preset("two in front, one behind", 3,
                           ((0.36, 0.0, 0.64, 0.6), (0.04, 0.2, 0.46, 1.0), (0.54, 0.2, 0.96, 1.0))),
}
MAX_OVERLAP = 1 / 3  # of the smaller box (the spike's working hug: ~0.29): more warns
ALMOST_INSIDE = 0.6  # of the smaller box: more is an error, like a box inside another


def _box(f: F, w: int, h: int) -> Box:
    return Box(x0=round(f[0] * w), y0=round(f[1] * h), x1=round(f[2] * w), y1=round(f[3] * h))


def apply_preset(scene: Scene, key: str) -> Scene:
    """The preset's boxes (and objects) at the scene's size; existing slots keep their LoRAs and captions, in
    order. Raises KeyError for an unknown preset."""
    pr = PRESETS[key]
    old = scene.slots
    slots = [SceneSlot(loras=old[i].loras if i < len(old) else [], caption=old[i].caption if i < len(old) else "",
                       box=_box(f, scene.width, scene.height)) for i, f in enumerate(pr.slots)]
    objects = [SceneObject(caption=c, box=_box(f, scene.width, scene.height)) for c, f in pr.objects]
    return scene.model_copy(update={"preset": key, "slots": slots, "objects": objects})


def box_problems(scene: Scene) -> tuple[list[str], list[str]]:
    """(errors, warnings) for the people's boxes. Overlapping boxes ADD their LoRAs (MossRegionalLora), so a box
    must never contain another (spike round 2: 0/4) and should share only where the bodies touch."""
    errors, warnings = [], []
    boxes = [s.box for s in scene.slots]
    for i, b in enumerate(boxes, start=1):
        if b.x0 < 0 or b.y0 < 0 or b.x1 > scene.width or b.y1 > scene.height:
            errors.append(f"box {i} leaves the canvas")
    for i, a in enumerate(boxes, start=1):
        for j, b in enumerate(boxes, start=1):
            if i >= j:
                continue
            if a.contains(b) or b.contains(a):
                outer, inner = (i, j) if a.contains(b) else (j, i)
                errors.append(f"box {outer} contains box {inner}: overlapping boxes add their LoRAs, so "
                              f"person {inner} would get both")
            elif a.overlap(b) > ALMOST_INSIDE * min(a.area(), b.area()):
                inner, outer = (i, j) if a.area() <= b.area() else (j, i)
                errors.append(f"almost all of box {inner} lies inside box {outer}: overlapping boxes add their "
                              f"LoRAs, so person {inner} would get both")
            elif a.overlap(b) > MAX_OVERLAP * min(a.area(), b.area()):
                warnings.append(f"boxes {i} and {j} overlap a lot: both LoRAs apply there (keep the overlap "
                                "to where the bodies touch)")
    return errors, warnings


def with_triggers(caption: str, triggers: list[str]) -> str:
    """The caption, with the triggers it does not mention put in front (a LoRA only works with its trigger)."""
    missing = [t for t in dict.fromkeys(triggers)
               if t and not re.search(rf"(?<!\w){re.escape(t)}(?!\w)", caption, re.IGNORECASE)]
    return ", ".join([*missing, caption] if caption.strip() else missing)


# ---------- regions JSON and the workflow ----------
FULL = [{"x": 0.0, "y": 1.0}, {"x": 1.0, "y": 1.0}]  # full strength over the whole run (the spike's setting)
REGIONAL_ID = "scene_regions"


def _centred(b: Box, w: int, h: int) -> list[int]:
    """MossRegionalLora / MOSSImageLayoutPrompt: [y_min, x_min, y_max, x_max], origin at the canvas centre."""
    return [b.y0 - h // 2, b.x0 - w // 2, b.y1 - h // 2, b.x1 - w // 2]


def regions_json(scene: Scene, loras: list[list[tuple[str, float]]]) -> str:
    """The node's region document (version 2): people in slot order (behind first), then the objects.
    loras[i]: (ComfyUI LoRA name, weight) for person i."""
    regions = []
    for i, slot in enumerate(scene.slots):
        r = {"id": f"p{i + 1}", "name": f"person {i + 1}", "bbox": _centred(slot.box, scene.width, scene.height),
             "label": "character", "caption": slot.caption, "visible": True}
        if i < len(loras) and loras[i]:
            r["loras"] = [{"lora": name, "weight": w, "curve": FULL} for name, w in loras[i]]
        regions.append(r)
    for i, ob in enumerate(scene.objects):
        regions.append({"id": f"o{i + 1}", "name": f"object {i + 1}",
                        "bbox": _centred(ob.box, scene.width, scene.height), "label": "object",
                        "caption": ob.caption, "visible": True})
    return json.dumps({"version": 2, "regions": regions}, ensure_ascii=False)


def scene_workflow(template: dict, scene: Scene, model: str, regions: str, seed: int, layout: dict) -> dict:
    """moss_test.json without its LoRA, with MossRegionalLora between the model and everything that used it; the
    node writes the layout prompt into IN_PROMPT. strict: the node refuses LoRAs while its layout is unverified."""
    wf = without_lora(template)
    src = find_node(wf, "IN_MODEL")
    for node in wf.values():
        for key, value in node.get("inputs", {}).items():
            if isinstance(value, list) and len(value) == 2 and str(value[0]) == src and value[1] == 0:
                node["inputs"][key] = [REGIONAL_ID, 0]
    wf[REGIONAL_ID] = {"class_type": "MossRegionalLora", "_meta": {"title": "Regional LoRA"}, "inputs": {
        "model": [src, 0], "width": scene.width, "height": scene.height, "regions": regions,
        "ramp_start": 0.0, "ramp_end": 0.0, "steps": wf[find_node(wf, "IN_SEED")]["inputs"]["steps"],
        "strict": True, "caption": f"{quality(scene.rating)}. {scene.prompt}".strip(" ."), **layout}}
    set_input(wf, "IN_MODEL", "unet_name", model)
    wf[find_node(wf, "IN_PROMPT")]["inputs"]["text"] = [REGIONAL_ID, 1]
    set_input(wf, "IN_NEGATIVE", "text", scene.negative)
    set_input(wf, "IN_LATENT", "width", scene.width)
    set_input(wf, "IN_LATENT", "height", scene.height)
    set_input(wf, "IN_SEED", "seed", seed)
    return wf
