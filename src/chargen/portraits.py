"""Portraits of an interaction's pool people.

Each pool person gets one image reference in the shot prompt, so their traits stay with the person they were dealt
to (concept spike 2026-12-04: with text only, genders swapped between two people). Portraits are not reviewed; they
are rendered with the grid model's test workflow minus its LoRA (regularize.reg_workflow) on first use and cached per person under a name
made from the person, the shot and the take (Person.take, bumped to draw them again): never from the Test page's model
or negative, so changing those does not swap the people of shots already reviewed."""
from __future__ import annotations

import hashlib
import zlib

from .lora_grid import QUALITY
from .models import Project, Shot

PORTRAIT_SIZE = (832, 1216)
FRAME = "full body, standing, looking at viewer, simple background, white background"


def _tags(shot: Shot, index: int) -> str:
    c = shot.cast[index]
    return ", ".join(x for x in (QUALITY, c.gender, "solo", c.age, c.body, c.skin, c.hair_color, c.hair_style,
                                 c.outfit, FRAME) if x)


def _identity(p: Project, shot: Shot, index: int) -> str:
    return f"{p.name}:{shot.id}:{index}:{shot.cast[index].take}:{_tags(shot, index)}"


def portrait_job(p: Project, shot: Shot, index: int) -> dict:
    """What person `index` of the shot is rendered from. The seed includes the shot, so two shots dealt the same
    traits still show two different people."""
    tags = _tags(shot, index)
    return {"prompt": tags.replace("(", r"\(").replace(")", r"\)"),  # ComfyUI reads "(...)" as a weight
            "negative": p.grid.negative, "model": p.grid.model,
            "seed": zlib.crc32(_identity(p, shot, index).encode()), "size": list(PORTRAIT_SIZE)}


def portrait_rel(p: Project, shot: Shot, index: int) -> str:
    digest = hashlib.blake2b(_identity(p, shot, index).encode(), digest_size=8).hexdigest()
    return f"shots/portrait_{digest}.png"
