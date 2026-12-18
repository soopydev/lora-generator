"""Qwen-Image-2.1 edit prompts. References are addressed as <image1>..<imageN> in the order they are passed.

Experiments (docs/plans/2026-11-28-spike-notes.md, tools/*_experiment.py) chose:
- shots: references = the angle-matched sheet panel, then the original illustration (variant V2), with the
  composition stated first in explicit camera wording. Adding the front panel pulled every shot to a frontal pose.
- panels: original + approved front panel, with explicit crop/turn wording (variant P1).
- shots with a pose the panel does not show (walking, sitting, jumping, ...): <image1> an OpenPose stick figure,
  <image2> the face panel, <image3> the original (pose experiment, variant Y2). The full-body panel was copied
  wholesale (standing, white background), so it is left out for these.
"""
from __future__ import annotations

import re

from .models import CharacterBible, Shot
from .poses import has_skeleton
from .refs import POSE_GUIDE, Ref, ref_lines, render
from .tags import split_tags
from .vocab import AXES, CLOSE_UP_POSES, FACE_FRAMINGS, MATCH_FRONT, PANEL_LABEL, PANEL_SPEC

ORIGINAL = "original"  # reference role of the input illustration
POSE_REF = Ref(POSE_GUIDE, "a stick-figure pose guide (an OpenPose skeleton)")
POSE_RULE = ("Give the character exactly the body pose of the stick-figure pose guide: the same arm, leg and torso "
             "positions. Do not draw the stick figure itself.")
ANGLE_PANEL = {
    "front": "front", "three_quarter": "three_quarter", "side": "side",
    "back": "back", "above": "three_quarter", "below": "three_quarter",
}
NO_EXTRAS = "Only one person in the image, no text, no watermark, no border."


def original_ref() -> Ref:
    return Ref(ORIGINAL, "the original illustration of the character", source=0)


def panel_ref(key: str) -> Ref:
    return Ref(key, f"{PANEL_LABEL[key]} of the character", panel=key)


def refs_for(*roles: str) -> list[Ref]:
    """Character references by role name, e.g. refs_for("front", ORIGINAL)."""
    return [original_ref() if r == ORIGINAL else POSE_REF if r == POSE_GUIDE else panel_ref(r) for r in roles]


def style_phrase(style_tag: str) -> str:
    return re.sub(r"\s*\(medium\)$", "", style_tag.strip())


def _face_panel(shot: Shot) -> str:
    return "face_three_quarter" if shot.angle in ("three_quarter", "side") else "face_front"


def shot_refs(shot: Shot) -> list[Ref]:
    """References for a dataset shot, in <imageN> order."""
    if has_skeleton(shot.pose, shot.framing):
        # from behind, a face close-up would contradict the shot (validation spike 3): use the back panel
        return refs_for(POSE_GUIDE, "back" if shot.angle == "back" else _face_panel(shot), ORIGINAL)
    panel = _face_panel(shot) if shot.framing in FACE_FRAMINGS else ANGLE_PANEL[shot.angle]
    return refs_for(panel, ORIGINAL)


def panel_refs(key: str) -> list[Ref]:
    """The original for the front panel; the original plus the approved front for every other panel."""
    return refs_for(ORIGINAL) if key == "front" else refs_for(ORIGINAL, "front")


def _scene(background: str) -> str:
    """The setting goes first: when it came last, full-body shots copied their white-background <image1>
    panel wholesale (background experiment, tools/bg_experiment.py: 6/10 -> 10/10)."""
    value = AXES["background"][background]
    if "simple background" in split_tags(value.tag):
        return f"Place the character {value.phrase}."
    return f"Place the character in a new scene: {value.phrase}, a fully rendered, detailed background (not a plain or white background)."


def shot_prompt(shot: Shot, bible: CharacterBible, refs: list[Ref]) -> str:
    if shot.prompt_override:
        return render(shot.prompt_override, refs)
    phrase = {axis: AXES[axis][getattr(shot, axis)].phrase for axis in AXES}
    # Never ask for what the shot cannot show: a close-up shows only the head (a look back over the shoulder or a hand
    # gesture by the face still reads), and the face is invisible from behind unless she looks back (spike 2: "face not visible" + "gentle
    # smile" produced a head twisted 180 degrees). The planner only gives portraits poses they can show.
    hidden = {"pose"} if shot.framing == "close_up" and shot.pose not in CLOSE_UP_POSES else set()
    if shot.angle == "back" and shot.pose != "looking_back":
        hidden.add("expression")
    shown = [a for a in ("framing", "angle", "pose", "expression") if a not in hidden]
    parts = [_scene(shot.background),
             "A new single illustration showing exactly one person, this character: "
             + "; ".join(phrase[a] for a in shown) + "."]
    parts += ref_lines(refs)
    alt_outfit, alt_style = split_tags(shot.outfit or ""), split_tags(shot.style or "")
    if alt_outfit:
        parts.append("Keep the face, hairstyle, hair color, eye color, body proportions and distinguishing marks identical to the references.")
        parts.append(f"The character wears {', '.join(alt_outfit)} instead of the original outfit.")
    else:
        parts.append("Keep the face, hairstyle, hair color, eye color, body proportions, distinguishing marks and the complete outfit identical to the references.")
        if bible.outfit:
            parts.append(f"Outfit: {bible.outfit}.")
    if alt_style:
        parts.append(f"Render the image in a {style_phrase(', '.join(alt_style))} style.")
    else:
        parts.append("Match the art style, line work and coloring of the references." + (f" ({bible.style})" if bible.style else ""))
    if bible.description:
        parts.append(f"Character notes: {bible.description}")
    if any(r.role == POSE_GUIDE for r in refs):
        parts.append(POSE_RULE)
    parts.append(NO_EXTRAS)
    return " ".join(parts)


def design_edit_prompt(instruction: str) -> str:
    """An edit of a design's pinned image (designer.py): the one thing to change first, then what must stay."""
    return (f"Edit <image1>: {instruction.rstrip('. ')}. Change only that. Everything else stays identical to <image1>: the face, "
            "hairstyle, hair color, eye color, body proportions, distinguishing marks, outfit, accessories, pose, framing, "
            "background, art style, line work and coloring. No text, no watermark, no border.")


def panel_prompt(key: str, notes: str, bible: CharacterBible, refs: list[Ref], override: str | None = None) -> str:
    """refs: see panel_refs (the original, plus the approved front panel for every panel except the front)."""
    if override:
        return render(override, refs)
    parts = [f"Draw {PANEL_SPEC[key]}. Plain white background, even lighting. Exactly one person."]
    parts += ref_lines(refs)
    face = "" if key == "back" else "face, "  # the back view shows no face (batch C review)
    eyes = "" if key == "back" else "eye color, "
    parts.append(f"Keep the {face}hairstyle, hair color, {eyes}body proportions, distinguishing marks and the complete outfit identical.")
    if key in ("three_quarter", "side", "back") and any(r.role == "front" for r in refs):
        parts.append(render(MATCH_FRONT, refs))
    parts.append("Match the art style of the references.")
    if bible.description:
        parts.append(f"Character notes: {bible.description}")
    if notes:
        parts.append(f"Details: {notes}")
    parts.append("No text, no watermark.")
    return " ".join(parts)
