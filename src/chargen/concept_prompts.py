"""Qwen-Image-2.1 edit prompts for concept projects (an outfit or an action).

With the mannequin sheet (the default) the panels are drawn from the uploaded references and the shots never see
those references, only the approved mannequin panels: that keeps the people in the references out of the dataset.
With the mannequins off the references are the view panels, and the shots copy them directly (design 2026-12-08)."""
from __future__ import annotations

import re
import zlib

from .concept_vocab import (POV_FACING, ACTION_AXES, ACTION_PANEL_ANGLE, CONCEPT_PANEL_LABEL, GENDER_NOUN, MALE, NUMBER, OUTFIT_AXES,
                            OUTFIT_PANEL_SPEC, POV_BODY_TAGS, POV_VIEW, SETTING_LIGHT, VIEW_PANEL_LABEL, mannequin_sex, mannequins,
                            view_index)
from .coverage import plain_instead
from .models import Panel, Person, Project, Shot, TagCategory
from .prompts import NO_EXTRAS, style_phrase
from .refs import Ref, ref_lines, render
from .tags import classify, split_tags
from .vocab import MATCH_VIEW, PANEL_LABEL

HOUSE_STYLE = "Draw it as a clean, modern anime-style illustration."
NO_BLEED = {
    1: "Do not copy the mannequin's grey skin, blank face or bald head: draw a real person with the appearance "
       "described above.",
    2: "Do not copy the mannequins' grey skin, blank faces or bald heads: draw real people with the appearance "
       "described above.",
}
# Mannequins off (design 2026-12-08): the shots copy the references, so nothing but the concept may come from them.
# Spike arm C: "do not copy their clothes" alone let the reference's white T-shirt reach ~14/16 lifters, while the
# pool outfit was already named: so the action shots name the reference clothes too.
OUTFIT_ONLY = "Take only the outfit from {concept}: not the wearer's face, hair, skin color or body."
REFS_ONLY = {
    1: "Take only the {noun} from {concept}, not the look of the person in it: draw the person with the appearance "
       "described above.",
    2: "Take only the {noun} from {concept}, not the look of the people in it: draw the people with the appearance "
       "described above.",
}
REF_CLOTHES = {
    1: "The person in {concept} wears {clothes}: nobody in the new image wears those unless their own description "
       "says so.",
    2: "The people in {concept} wear {clothes}: nobody in the new image wears those unless their own description "
       "says so.",
}


# Outfit-class tags that are not clothes to forbid (review of Batch B): props an action may be built around and
# accessories ("put on headphones" must not hear "nobody wears headphones"), and the bare garment words the tagger
# adds next to any outfit ("shirt" beside "t-shirt", "pants" beside "jeans"): forbidding those forbids the planned
# outfits too.
_NOT_CLOTHES = re.compile(
    r"\b(bag|backpack|headphones|headset|mask|glasses|eyewear|eyepatch|earrings|necklace|choker|bracelet|jewelry|"
    r"harness|headband|hairband|hairclip|hairpin)\b|\bhair (ornament|ribbon|bow|flower|band|clip|tie|bobbles)\b")
GENERIC_CLOTHES = {"shirt", "pants", "shoes", "footwear", "long sleeves", "short sleeves"}


def reference_clothes(b) -> list[str]:
    """Clothing the tagger saw on the references that is not part of the concept: garments and footwear only."""
    return [t for t in b.seen_tags if classify(t) == TagCategory.OUTFIT and t not in b.tags
            and t not in GENERIC_CLOTHES and not _NOT_CLOTHES.search(t)][:8]


def _no_bleed(p: Project, n: int, refs: list[Ref]) -> list[str]:
    """What a shot must not copy from its concept image: the mannequins' look, or (mannequins off) the look and the
    clothes of the people in the reference."""
    if not uses_references(p):
        return [NO_BLEED[min(n, 2)]]
    if p.bible.concept_type == "outfit":
        return [render(OUTFIT_ONLY, refs)]
    out = [render(REFS_ONLY[min(n, 2)].replace("{noun}", _noun(p)), refs)]
    if clothes := reference_clothes(p.bible):  # who wears them in the reference: the bible's count, not the cast's
        out.append(render(REF_CLOTHES[min(p.bible.people, 2)].replace("{clothes}", ", ".join(clothes)), refs))
    return out
_COPY = {
    "outfit": "Copy the outfit exactly from the reference images: every garment, color, pattern, emblem and accessory.",
    "action": ("Copy the action exactly from the reference images: the same body positions, the same contact points "
               "between the figures and the same spacing."),
}
# Which mannequin panel a shot angle copies from (actions have no back panel).
_OUTFIT_PANEL = {"front": "front", "three_quarter": "front", "side": "side", "back": "back", "above": "front",
                 "below": "front"}
_ACTION_PANEL = {"front": "front", "three_quarter": "three_quarter", "side": "side", "back": "three_quarter",
                 "above": "three_quarter", "below": "three_quarter"}


def is_interaction(p: Project) -> bool:
    """An action with 2-3 people, or a POV action: roles, cast characters, portraits and one mannequin panel per
    reference."""
    b = p.bible
    return b.kind == "concept" and b.concept_type == "action" and (b.people >= 2 or b.camera == "pov")


def is_pov(p: Project) -> bool:
    """A first-person action: the camera is the viewer's eyes."""
    b = p.bible
    return b.kind == "concept" and b.concept_type == "action" and b.camera == "pov"


def uses_references(p: Project) -> bool:
    """No mannequin sheet: the references are the view panels, and the shots copy them (design 2026-12-08)."""
    return p.bible.kind == "concept" and not p.bible.mannequins


def sheet_drawn(p: Project) -> bool:
    """Whether a panel has a drawn or uploaded image, or one on its way (queued). A reference approved as its own
    panel (mannequins off) does not count: nothing drawn depends on the cast size, sex or camera then, so the bible's
    locks leave them open. Nor does a failed render (final review): a missing model must not fix the options."""
    refs = set(p.inputs())
    return any(c.status != "failed" and c.path not in refs for x in p.panels for c in x.candidates)


def shots_drawn(p: Project) -> bool:
    """Whether a shot has an image, or one on its way. Its caption follows the bible's camera, and its people were
    dealt for the bible's people count: with the mannequins off (no sheet drawn) this locks them (final review)."""
    return any(c.status != "failed" for s in p.shots if not s.imported for c in s.candidates)  # imports: approved as
    # they are, never rendered from the bible (design 2026-12-09)


# The spike's depth panels kept the reference's T-shirt sleeves and trouser hems: the depth map carries their edges.
DEPTH_FEATURELESS = {1: "The mannequin is smooth and featureless: no clothing, folds, sleeves or hems.",
                     2: "The mannequins are smooth and featureless: no clothing, folds, sleeves or hems."}


def uses_depth(p: Project, key: str) -> bool:
    """A mannequin view panel drawn under the ControlNet with its reference's depth map."""
    b = p.bible
    return b.kind == "concept" and b.mannequins and b.depth_panels and view_index(key) is not None


def panel_view(p: Project, key: str) -> str:
    """The view a panel shows: a view panel's label (until the user labels it: front for an outfit, three-quarter for
    an action), else its key (a male panel keeps its female view)."""
    i = view_index(key)
    if i is None:
        return key.removesuffix(MALE)
    default = "front" if p.bible.concept_type == "outfit" else "three_quarter"
    return p.bible.views[i] if i < len(p.bible.views) else default


def concept_axes(bible) -> dict:
    axes = OUTFIT_AXES if bible.concept_type == "outfit" else ACTION_AXES
    return {**axes, "background": SETTING_LIGHT} if bible.setting else axes


def _noun(p: Project) -> str:
    return p.bible.concept_type  # "outfit" | "action"


# ---------- the mannequin sheet ----------
def source_refs(p: Project) -> list[Ref]:
    return [Ref(f"source{i}", f"reference image {i}, showing the {_noun(p)}", source=i - 1)
            for i in range(1, len(p.inputs()) + 1)]


def concept_panel_ref(p: Project, key: str, role: str | None = None) -> Ref:
    if uses_references(p):  # the panel is a reference: its people are not the dataset's
        who = ("worn by someone else" if p.bible.concept_type == "outfit"
               else "performed by someone else" if p.bible.people == 1 else "performed by other people")
        if is_pov(p):
            return Ref(role or key, f"the first-person view of the {_noun(p)}, {who}", panel=key)
        return Ref(role or key, f"{VIEW_PANEL_LABEL[panel_view(p, key)]} of the {_noun(p)}, {who}", panel=key)
    on = "a mannequin" if p.bible.people == 1 else "mannequins"
    if view_index(key) is not None and is_pov(p):
        return Ref(role or key, f"the first-person view of the {_noun(p)} on {on}", panel=key)
    if view_index(key) is not None:
        return Ref(role or key, f"{VIEW_PANEL_LABEL[panel_view(p, key)]} of the {_noun(p)} on {on}", panel=key)
    label = CONCEPT_PANEL_LABEL[key].removesuffix(", male mannequin")
    if key.endswith(MALE):
        on = "a male mannequin"
    return Ref(role or key, f"{label} of the {_noun(p)} on {on}", panel=key)


def panel_source(key: str) -> str | None:
    """The panel a panel is drawn from once approved: the front for the other views, a view for its male twin."""
    if key.endswith(MALE):
        return key.removesuffix(MALE)
    return None if key == "front" else "front"


MALE_PANEL = ("Turn the mannequin in {women} into a male mannequin: a flat male chest with no breasts, broad "
              "shoulders, a straight waist, narrow hips and an average male build. Keep the {noun} identical to "
              "{women}: every garment, material, color, seam, strap and accessory, now fitted to the male body. Keep "
              "the plain featureless grey head, the same pose, lighting and plain white background.")
# Real run: "the same camera angle" alone turned every male back panel to the front.
_MALE_VIEW = {"front": "facing the viewer directly", "side": "in an exact side profile view",
              "back": "seen directly from behind, its back to the viewer, showing the back of the outfit"}


def panel_refs(p: Project, key: str) -> list[Ref]:
    """The references for the front panel. Outfits: references plus the approved front for the other panels.
    Actions: only the approved front, rotated (with the references in, their camera wins over the requested angle).
    Interactions: each view panel only its own reference (groups do not rotate)."""
    if (i := view_index(key)) is not None:
        return [source_refs(p)[i]]
    if key == "front":
        return source_refs(p)
    if key.endswith(MALE):  # the approved female view is all it needs (experiment 2026-12-04: 8/8 male shots)
        return [concept_panel_ref(p, panel_source(key), role="women")]
    front = concept_panel_ref(p, "front")
    return [front] if p.bible.concept_type == "action" else source_refs(p) + [front]


def panel_prompt(p: Project, panel: Panel, refs: list[Ref]) -> str:
    if panel.prompt_override:
        return render(panel.prompt_override, refs)
    if is_pov(p) and view_index(panel.key) is not None:
        return _pov_panel_prompt(p, panel, refs)
    b = p.bible
    if panel.key.endswith(MALE):
        view = _MALE_VIEW[panel_source(panel.key)]
        text = [render(MALE_PANEL.replace("{noun}", _noun(p)), refs),
                f"Keep the camera exactly where it is in {render('{women}', refs)}: the mannequin "
                f"stays {view}. Do not turn the mannequin around."]
        if panel.notes:
            text.append(f"Details: {panel.notes}")
        return " ".join(text + ["No text, no watermark."])
    sex = mannequin_sex(b.concept_type, b.genders)
    if b.concept_type == "outfit":
        spec = OUTFIT_PANEL_SPEC[panel.key].format(m=mannequins(1, sex))
    else:
        figures = "figure" if b.people == 1 else "figures"
        i = view_index(panel.key)
        view = (f"seen from exactly the same camera angle and distance as {render(f'{{source{i + 1}}}', refs)}"
                if i is not None else ACTION_PANEL_ANGLE[panel.key])
        spec = (f"{mannequins(b.people, sex)} performing the action, full body, the whole {figures} visible from head to "
                f"toe, {view}")
    parts = [f"Draw {spec}. Plain white background, even lighting."]
    parts += ref_lines(refs)
    who = "mannequin" if b.people == 1 else "mannequins"
    if not any(r.source is not None for r in refs):  # an action's angle panel: rotate the approved front
        parts.append(render(f"Move the camera around the {who} in {{front}}: the same pose, the same body positions, "
                            "contact points and spacing, only seen from the new camera angle.", refs))
    else:
        parts.append(_COPY[b.concept_type])
        parts.append("Leave out jewelry, accessories and details that only one person in the references wears.")
        parts.append("Ignore the people in the reference images: do not copy their face, hair, skin color or body. "
                     f"Draw only the {who}.")
    if b.concept_type == "outfit" and any(r.role == "front" for r in refs):
        keep = f"Keep the {_noun(p)} identical to {{front}}"  # one sentence: the front image is named once
        parts.append(render(f"{keep}; {MATCH_VIEW}" if MATCH_VIEW else f"{keep}.", refs))
    if b.description:
        parts.append(f"{_noun(p).capitalize()} notes: {b.description}")
    if b.tags:
        parts.append(f"Key elements: {', '.join(b.tags)}.")
    if panel.notes:
        parts.append(f"Details: {panel.notes}")
    if uses_depth(p, panel.key):
        parts.append(DEPTH_FEATURELESS[min(b.people, 2)])
    parts.append("No text, no watermark.")
    return " ".join(parts)


# POV spike 2026-12-06, arm A: the reference's camera survived 6/6 (today's prompt lost it 6/6). Naming the count
# and the view brought back the second person of a two-person reference.
POV_PANEL = ("Redraw {src} exactly as it is: the same camera position, angle, lens, framing and crop, the same "
             "composition. It is a first-person point of view: the camera is the viewer's eyes, {view}. {count} Turn "
             "{them} into {mannequins}, in exactly the same pose and place{body}. Keep the objects {holders} "
             "exactly as they are. Replace the background with plain white.")
_POV_MANNEQUIN = {1: "a plain, featureless, smooth grey mannequin with a blank face, no hair and no clothing",
                  2: "plain, featureless, smooth grey mannequins with blank faces, no hair and no clothing"}
_POV_BODY = (", and the viewer's own hands, arms or legs at the edge of the frame into grey mannequin hands, arms or "
             "legs that stay exactly where they are")


def _pov_panel_prompt(p: Project, panel: Panel, refs: list[Ref]) -> str:
    b, n = p.bible, p.bible.people
    i = view_index(panel.key)
    body = i < len(b.viewer_body) and b.viewer_body[i]
    count = ("There is exactly one person in the image." if n == 1
             else f"There are exactly {NUMBER[n]} people in the image.")
    parts = [POV_PANEL.format(src=render(f"{{source{i + 1}}}", refs), view=POV_VIEW[panel_view(p, panel.key)],
                              count=count, them="the person" if n == 1 else "both people",
                              holders="the person holds" if n == 1 else "the people hold",
                              mannequins=_POV_MANNEQUIN[min(n, 2)], body=_POV_BODY if body else "")]
    if not body:
        parts.append("The viewer's own body is not in the image.")
    if b.description:
        parts.append(f"Action notes: {b.description}")
    if b.tags:
        parts.append(f"Key elements: {', '.join(b.tags)}.")
    if panel.notes:
        parts.append(f"Details: {panel.notes}")
    if uses_depth(p, panel.key):
        parts.append(DEPTH_FEATURELESS[min(n, 2)])
    return " ".join(parts + ["No text, no watermark."])


# ---------- dataset shots ----------
def shot_refs(p: Project, shot: Shot) -> list[Ref]:
    if p.bible.concept_type == "outfit":
        if uses_references(p):  # the reference showing the shot's angle; men copy the same one (no male twins)
            return [concept_panel_ref(p, view_panel(p, shot), role="concept")]
        key = _OUTFIT_PANEL[shot.angle]
        man = bool(shot.cast) and shot.cast[0].gender == "1boy"
        if man and any(pl.key == key + MALE for pl in p.panels):  # older projects have no male panels
            key += MALE
        return [concept_panel_ref(p, key, role="concept")]
    if any(view_index(pl.key) is not None for pl in p.panels):
        concept = concept_panel_ref(p, view_panel(p, shot), role="concept")
    else:
        concept = concept_panel_ref(p, _ACTION_PANEL[shot.angle], role="concept")
    # POV: pool people in words, no portraits. Portraits turned POV people to the front, full body and small, and had a
    # grey mannequin copied in (A/B 2026-12-06, words vs portraits: back view 2/2 vs 0/2, copied mannequin 0/4 vs
    # 3/4, plain background where a scene is planned 0/8 vs 2/8; the cost: the style drifts in about half the shots).
    return [concept, *(person_refs(shot, portraits=uses_portraits(p)) if is_interaction(p) else [])]


def uses_portraits(p: Project) -> bool:
    """Whether the pool people of this project's shots get a portrait image (interactions, not POV)."""
    return PORTRAITS and is_interaction(p) and not is_pov(p) and p.source != "lora"  # an old LoRA takes no images


PORTRAITS = True  # a portrait reference per pool person; the spike's text-only arm sets this False
# A cast character's sheet panel per shot angle (character sheets have no view from above or below).
CHARACTER_PANEL = {"front": "front", "three_quarter": "three_quarter", "side": "side", "back": "back",
                   "above": "front", "below": "front"}


def person_refs(shot: Shot, portraits: bool = True) -> list[Ref]:
    """An image per person of an interaction: a cast character's sheet panel for the shot's angle, or a portrait of
    a pool person (rendered on first use). The roles person1..3 follow the cast order, i.e. the slots."""
    out = []
    for i, c in enumerate(shot.cast, start=1):
        if c.is_character():
            key = CHARACTER_PANEL[shot.angle]
            out.append(Ref(f"person{i}", f"{PANEL_LABEL[key]} of the character who is person {i}", panel=key,
                           project=c.character))
        elif PORTRAITS and portraits:
            out.append(Ref(f"person{i}", f"a portrait of person {i}", portrait=i - 1))
    return out


# An angle no view panel shows (a shot planned before a relabel): the nearest view that one does show.
_NEAREST = {"front": ["three_quarter", "above", "below", "side", "back"],
            "three_quarter": ["front", "side", "above", "below", "back"],
            "side": ["three_quarter", "back", "front", "above", "below"],
            "back": ["side", "three_quarter", "above", "below", "front"],
            "above": ["front", "three_quarter", "below", "side", "back"],
            "below": ["front", "three_quarter", "above", "side", "back"]}


def view_panel(p: Project, shot: Shot) -> str:
    """The view panel a shot copies: one showing its angle (else the nearest view shown). Same-view variants are
    picked by the shot's own id, so deleting or editing other shots never moves a shot to another panel."""
    views = {pl.key: panel_view(p, pl.key) for pl in p.panels if view_index(pl.key) is not None}
    for view in [shot.angle, *_NEAREST[shot.angle]]:
        if same := [k for k, v in views.items() if v == view]:
            return same[zlib.crc32(shot.id.encode()) % len(same)]
    raise ValueError("this interaction has no view panels")


def viewer_shows(p: Project, shot: Shot) -> bool:
    """Whether the viewer's hands (arms, legs) show in this POV shot: as in the reference its panel copies."""
    if p.source_lora is not None:  # no panel to look at: the tags every prompt of the old LoRA carries say it
        return is_pov(p) and bool(POV_BODY_TAGS & set(p.source_lora.extra))
    if not is_pov(p) or not any(view_index(pl.key) is not None for pl in p.panels):
        return False  # (a project switched to POV by hand, before its panels were rebuilt)
    i = view_index(view_panel(p, shot))
    return i is not None and i < len(p.bible.viewer_body) and p.bible.viewer_body[i]


REFRAME = ("Reframe <image1> as {framing}: the camera moves closer, parts of the body outside the new framing are out "
           "of frame. Keep everything else exactly the same: the same {who}, faces, hair, skin, clothing, the same "
           "pose{contact}, the same place, lighting and art style. No text, no watermark.")


def reframe_prompt(p: Project, shot: Shot) -> str | None:
    """Action shots closer than full body: rendered full body first, then zoomed. Spike 2026-12-04: next to a
    full-body mannequin Qwen ignores close framings, but zooming a finished image keeps people, pose and place."""
    if p.bible.concept_type != "action" or shot.framing == "full_body" or shot.prompt_override or is_pov(p):
        return None
    n = max(1, len(shot.cast))
    who = "person" if n == 1 else f"{NUMBER[n]} people"
    contact = "" if n == 1 else " and the same contact between them"
    return REFRAME.format(framing=ACTION_AXES["framing"][shot.framing].phrase, who=who, contact=contact)


BACKGROUND_FIX = ("Replace the plain background of <image1> with a new scene: {scene}, a fully rendered, detailed "
                  "background that fills the whole picture. Keep the {who} exactly as they are: the same {faces}, "
                  "hair, skin, clothing, pose, positions and art style. No text, no watermark.")


def background_fix_prompt(p: Project, shot: Shot, tags: list[str]) -> str | None:
    """A second edit of a finished shot the tagger reads as plain where the plan has a scene. Interaction spike
    2026-12-06: the white mannequin panel and portraits pulled ~70% of scene shots onto a plain background; stronger
    wording only reached 6/10 and hurt the action, this pass 16/16 with the people unchanged."""
    if not tags or not plain_instead(shot.background, tags):
        return None
    b = p.bible
    bg = concept_axes(b)["background"].get(shot.background)
    if b.setting:
        scene = b.setting + (f", {bg.phrase}" if bg else "")
    elif bg is not None:
        scene = bg.phrase
    else:
        return None
    n = max(1, len(shot.cast))
    who = "person" if n == 1 else f"{NUMBER[n]} people"
    if viewer_shows(p, shot):
        who += " and the viewer's hands"
    return BACKGROUND_FIX.format(scene=scene, who=who, faces="face" if n == 1 else "faces")


def _person(person: Person, dressed: bool) -> str:
    return person.describe() + (f", wearing {person.outfit}" if dressed and person.outfit else "")


PERSON_IMAGES = ("Draw each person exactly as in their image: face, hair, skin, body and clothes. Take nothing else "
                 "from those images: not their pose, camera angle or plain background.")


def _people_lines(cast: list[Person], refs: list[Ref], dressed: bool) -> str:
    """One sentence per person of a group: their image when they have one (a pool person's traits stay as a backup),
    and the role they were dealt."""
    roles = {r.role for r in refs}
    lines = []
    for i, c in enumerate(cast, start=1):
        if f"person{i}" not in roles:
            who = _person(c, dressed)
        elif c.is_character():
            who = f"the character in {{person{i}}}"
        else:
            who = f"the person in {{person{i}}} ({_person(c, dressed)})"
        lines.append(f"Person {i} is {who}" + (f" and {c.role}" if c.role else "") + ".")
    return render(" ".join(lines), refs)


def _scene(p: Project, shot: Shot, who: str) -> str:
    """The first sentence of a shot prompt: where the person / people are."""
    b = p.bible
    axes = concept_axes(b)
    bg = axes["background"].get(shot.background)
    if bg is None and not b.setting:  # planned for a setting that has been cleared since
        bg = next(iter(axes["background"].values()))
    if b.setting:
        light = f", {bg.phrase}" if bg else ""  # a shot planned before the setting was set: just the place
        return (f"Place the {who} {b.setting}{light}, a fully rendered, detailed background (not a plain or white "
                "background).")
    if "simple background" in split_tags(bg.tag):
        return f"Place the {who} {bg.phrase}."
    return (f"Place the {who} in a new scene: {bg.phrase}, a fully rendered, detailed background "
            "(not a plain or white background).")


def viewer_phrase(v: Person | None) -> str:
    """The viewer as their hands show them: gender, skin, sleeves (no hair or build: those are not in the image)."""
    if v is None:
        return "a person"
    return (f"a {GENDER_NOUN.get(v.gender, 'person')}" + (f" with {v.skin}" if v.skin else "")
            + (f", wearing {v.outfit}" if v.outfit else ""))


def _pov_shot_prompt(p: Project, shot: Shot, refs: list[Ref]) -> str:
    """Spike 2026-12-06 (hand-written prompt, `pov` 12/12, `pov hands` 8/8): the panel's camera exactly, no framing
    or angle of its own; the people as in interactions, the viewer in words."""
    b = p.bible
    cast = shot.cast or [Person()]
    n = len(cast)
    shows = viewer_shows(p, shot)
    parts = [_scene(p, shot, "person" if n == 1 else "people"),
             render("A new single illustration from a first-person point of view: the camera is the viewer's eyes, "
                    "with exactly the camera position, angle, framing and crop of {concept}.", refs)]
    i = view_index(view_panel(p, shot))
    view = b.views[i] if i is not None and i < len(b.views) else shot.angle
    facing = POV_FACING.get(view, POV_FACING["front"])[min(n, 2) - 1]
    refs_mode = uses_references(p)  # mannequins off: the concept image is the reference, its people someone else
    if refs_mode:
        pose = "the pose of the person in {concept}" if n == 1 else "the poses of the people in {concept}"
    else:
        pose = "the mannequin's pose" if n == 1 else "the mannequins' poses"
    parts.append(render(f"Exactly as in {{concept}}, {facing}, in exactly {pose}.", refs))
    if shot.angle != "back":  # as for other shots: no expression where the face cannot be seen
        parts.append(f"Expression: {concept_axes(b)['expression'][shot.expression].phrase}.")
    parts.append(_people_lines(cast, refs, True))
    if shows:
        v = shot.viewer
        role = f"; the viewer {v.role}" if v and v.role else ""
        # hands only: "hands, arms or legs" drew the viewer's knees into most shots (real run 2026-12-06)
        hands = "the viewer's hands" if refs_mode else "the viewer's grey mannequin hands"
        parts.append(render(f"The viewer is {viewer_phrase(v)}: only their hands and forearms show, exactly where "
                            f"{hands} are at the edge of {{concept}}, and nothing else of the viewer's body (no legs, "
                            f"knees or lap){role}.", refs))
    else:
        parts.append("The viewer's body is not visible: no hands, arms or legs of the viewer in the image.")
    parts += ref_lines(refs)
    if any(r.role.startswith("person") for r in refs):
        parts.append(PERSON_IMAGES)
    if refs_mode:
        on = ", performed by someone else" if n == 1 else ", performed by other people"
        does = ("The person performs exactly that action, in exactly the place and pose of the person in {concept}"
                if n == 1 else
                "The people perform exactly that action, in exactly the places and poses of the people in {concept}")
    else:
        on = " on a grey mannequin" if n == 1 else " on grey mannequins"
        does = ("The person performs exactly that action, in exactly the mannequin's place and pose" if n == 1 else
                "The people perform exactly that action, in exactly the mannequins' places and poses")
    parts.append(render(f"{{concept}} shows the action{on}. {does}, with the same contact points.", refs))
    parts += _no_bleed(p, n, refs)
    if b.description:
        parts.append(f"Action notes: {b.description}")
    alt = split_tags(shot.style or "")
    parts.append(f"Render the image in a {style_phrase(', '.join(alt))} style." if alt else HOUSE_STYLE)
    count = "one person" if n == 1 else f"{NUMBER[n]} people"
    parts.append(f"Exactly {count} in the image" + (", plus the viewer's hands" if shows else "")
                 + ", no text, no watermark, no border.")
    return " ".join(parts)


def shot_prompt(p: Project, shot: Shot, refs: list[Ref]) -> str:
    if shot.prompt_override:
        return render(shot.prompt_override, refs)
    if is_pov(p):
        return _pov_shot_prompt(p, shot, refs)
    b = p.bible
    outfit = b.concept_type == "outfit"
    axes = concept_axes(b)
    cast = shot.cast or [Person()]
    n = len(cast)
    who = "person" if n == 1 else "people"
    scene = _scene(p, shot, who)
    # as for characters: no expression from behind, where the face cannot be seen
    shown = ["framing", "angle"] + (["pose"] if outfit else []) + ([] if shot.angle == "back" else ["expression"])
    count = "exactly one person" if n == 1 else f"exactly {NUMBER[n]} people"
    parts = [scene, f"A new single illustration showing {count}: "
             + "; ".join(axes[a][getattr(shot, a)].phrase for a in shown) + "."]
    if n == 1:
        parts.append(f"The person is {_person(cast[0], not outfit)}.")
    else:
        parts.append(_people_lines(cast, refs, not outfit))
    parts += ref_lines(refs)
    if any(r.role.startswith("person") for r in refs):
        parts.append(PERSON_IMAGES)
    refs_mode = uses_references(p)
    if outfit:
        on = "worn by someone else" if refs_mode else "on a mannequin"
        parts.append(render(f"{{concept}} shows the outfit {on}. Dress the person in exactly this outfit: the same "
                            "garments, colors, patterns and emblems.", refs))
    else:
        if refs_mode:
            verb = ("The person performs exactly the action shown in {concept}" if n == 1 else
                    "The people perform exactly the action shown in {concept}")
        else:
            verb = ("The person performs exactly the action the mannequin shows in {concept}" if n == 1 else
                    "The people perform exactly the action the mannequins show in {concept}")
        concept = next(r for r in refs if r.role == "concept")
        if view_index(concept.panel or "") is not None and panel_view(p, concept.panel) == shot.angle:
            # an interaction's view panel already shows the shot's angle: copy it (review: forbidding it fought it)
            view = "seen from the same camera angle as {concept}"
        else:
            view = "but seen from the camera angle and framing given above, not from the angle of {concept}"
        parts.append(render(f"{verb}: the same body positions, contact points and spacing, {view}.", refs))
    if shot.framing != "full_body":
        parts.append("Parts of the body outside the framing are out of frame: do not draw the whole figure.")
    noun = "outfit" if outfit else "action"
    if n == 1:
        not_theirs = "those of the person in {concept}" if refs_mode else "the mannequin's"
        parts.append(render(f"Fit the {noun} to the person's own body: their gender, build and proportions as "
                            f"described, not {not_theirs}; hands, feet and face are the person's own.", refs))
    else:
        not_theirs = "those of the people in {concept}" if refs_mode else "the mannequins'"
        parts.append(render(f"Fit the {noun} to the people's own bodies: each one's gender, build and proportions as "
                            f"described, not {not_theirs}; hands, feet and faces are their own.", refs))
    parts += _no_bleed(p, n, refs)
    if b.description:
        parts.append(f"{b.concept_type.capitalize()} notes: {b.description}")
    alt = split_tags(shot.style or "")
    parts.append(f"Render the image in a {style_phrase(', '.join(alt))} style." if alt else HOUSE_STYLE)
    parts.append(NO_EXTRAS if n == 1 else f"Exactly {NUMBER[n]} people in the image, no text, no watermark, no border.")
    return " ".join(parts)
