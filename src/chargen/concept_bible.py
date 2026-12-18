"""Turn tagger + VLM readings of the concept references into an editable concept bible."""
from __future__ import annotations

from collections import Counter

from .bible import _text, parse_json_block
from .captions import normalize_trigger
from .concept_vocab import GENDER_NOUN, MAX_PEOPLE, MAX_POV_PEOPLE, POV_BODY_TAGS, POV_TAGS, view_from_tags
from .models import CastSlot, ConceptBible, Project, TagCategory
from .tags import classify, count_people, is_count_tag, split_tags
from .vocab import ANGLE, BACKGROUND, EXPRESSION, FRAMING

_WHAT = {
    "outfit": "only the outfit (every garment and accessory, with colors, patterns and emblems)",
    "action": "only the action or pose the people perform (body positions, where they touch each other)",
}
# Composition tags every image has: never part of a concept.
_NOT_CONCEPT = {t for axis in (FRAMING, ANGLE, EXPRESSION, BACKGROUND) for v in axis.values() for t in split_tags(v.tag)}
_NOT_CONCEPT |= {"looking at viewer", "standing", "simple background", "white background", "grey background", "day",
                 "indoors", "outdoors"}
_NOT_CONCEPT |= POV_TAGS  # the camera, not the action: POV captions keep these explicit
# Scene nouns the tagger reports that are never an action (a single action reference keeps every OTHER tag).
_SCENE = {"sky", "cloud", "blue sky", "tree", "grass", "window", "curtains", "bed", "chair", "table", "couch", "wall",
          "floor", "room", "building", "street", "road", "water", "plant", "flower", "sunlight", "night", "night sky",
          "city", "scenery", "railing", "fence", "door", "bedroom", "classroom", "desk", "pillow", "cup", "book"}


# Interactions: what each person does, when they do different things (the bible page shows them as slot roles).
_ROLES = ('"roles" (only when the people do different things: one short phrase per person saying what that person '
          'does, in the third person, e.g. "carries the other on their back", listed in the order the people stand '
          'from left to right in the image; an empty list when they all do the same), ')


# POV (design 2026-12-06): a first-person reference, and what the viewer does there.
_POV = ('"pov" (true when the image is a first-person view: the camera is the eyes of someone in the scene, whom the '
        'people look at, reach towards or touch, or whose own hands, arms or legs show at the edge of the image; false '
        'otherwise), '
        '"viewer" (only for a first-person view: what the viewer does, in the third person, e.g. "holds out banknotes '
        'to her"; an empty string when the viewer only watches), ')


def analyze_prompt(concept_type: str) -> str:
    action = concept_type == "action"
    return (f"Look at this image and describe {_WHAT[concept_type]}, not the people themselves (no face, hair, skin "
            "or body type). Answer with JSON only, using these keys: "
            '"description" (one or two sentences, only what is shared by every person showing it: leave out jewelry or '
            'accessories that only one person wears), '
            f'"people" (how many people the {concept_type} involves: 1, 2 or 3'
            + ("; in a first-person view do not count the viewer" if action else "") + "), "
            + (_ROLES + _POV if action else "")
            + '"style" (one sentence: art style, line work, coloring).')


def _candidate(concept_type: str, tag: str) -> bool:
    if is_count_tag(tag) or tag in _NOT_CONCEPT:
        return False
    if concept_type == "outfit":  # shared poses or props ("sitting", "chair") are not the outfit
        return classify(tag) == TagCategory.OUTFIT
    return tag not in _SCENE and classify(tag) not in {TagCategory.IDENTITY, TagCategory.STYLE, TagCategory.OUTFIT}


def preselect(concept_type: str, tag_lists: list[list[str]]) -> tuple[list[str], list[str]]:
    """(concept tags, other tags seen). With 2+ references, the concept is what a majority of them share (the same
    outfit on different people: with two references, both). With one, outfits keep the garment tags and actions
    start empty: the user picks from the tags seen."""
    seen = list(dict.fromkeys(t for tags in tag_lists for t in tags if not is_count_tag(t)))
    if len(tag_lists) >= 2:
        hits = Counter(t for tags in tag_lists for t in set(tags))
        need = len(tag_lists) // 2 + 1
        pick = [t for t in seen if hits[t] >= need and _candidate(concept_type, t)]
    elif concept_type == "outfit":
        pick = [t for t in seen if _candidate(concept_type, t)]
    else:  # one action reference: no majority to lean on, and the categories say nothing about actions
        pick = []
    return pick, [t for t in seen if t not in pick]


def _people(infos: list[dict], tag_lists: list[list[str]] | None = None, pov: bool = False) -> int:
    """The first usable "people" answer, clamped to what the app supports. POV: where the viewer's hands show, the
    VLM often counts them as a person despite the prompt (real run 2026-12-06); the tagger counts them too (as 1boy),
    so a VLM count the tagger's does not exceed includes the viewer."""
    for i, info in enumerate(infos):
        try:
            n = max(1, min(MAX_PEOPLE, int(info.get("people"))))
        except (TypeError, ValueError, OverflowError):  # json accepts Infinity
            continue
        tags = tag_lists[i] if tag_lists else []
        if pov and n > 1 and set(tags) & POV_BODY_TAGS and (seen := count_people(tags)) is not None and seen <= n:
            n -= 1
        return n
    return 1


def _roles(infos: list[dict], people: int) -> list[str]:
    """The first usable role list (strings, at least one not blank), cut to the number of people; [] when everyone
    does the same."""
    for info in infos:
        roles = info.get("roles")
        usable = isinstance(roles, list) and all(isinstance(r, str) for r in roles)
        if usable and any(r.strip() for r in roles):
            return [r.strip() for r in roles][:people]
    return []


def _pov(tag_lists: list[list[str]], infos: list[dict]) -> bool:
    """A first-person concept when at least half the references are: the tagger's "pov" or the VLM's answer."""
    votes = sum(bool(set(tags) & POV_TAGS) or info.get("pov") is True for tags, info in zip(tag_lists, infos))
    return votes * 2 >= len(tag_lists)


def build_concept_bible(concept_type: str, results: list[tuple[str, str]]) -> ConceptBible:
    """results: (tagger text, VLM text) per reference image."""
    infos = [parse_json_block(text) for _, text in results]
    tag_lists = [split_tags(tags) for tags, _ in results]
    concept, seen = preselect(concept_type, tag_lists)
    first = lambda key: next((v for i in infos if (v := _text(i.get(key)))), "")
    if concept_type == "outfit":
        return ConceptBible(concept_type=concept_type, tags=concept, seen_tags=seen, description=first("description"),
                            style=first("style"), people=1,
                            views=[view_from_tags(tags, "front") for tags in tag_lists])  # read with mannequins off
    pov = _pov(tag_lists, infos)
    people = min(_people(infos, tag_lists, pov=True), MAX_POV_PEOPLE) if pov else _people(infos)
    return ConceptBible(concept_type=concept_type, tags=concept, seen_tags=seen, description=first("description"),
                        style=first("style"), people=people,
                        slots=[CastSlot(role=r) for r in _roles(infos, people)],
                        views=[view_from_tags(tags, "front" if pov else "three_quarter") for tags in tag_lists],
                        camera="pov" if pov else "scene", viewer=CastSlot(role=first("viewer") if pov else ""),
                        viewer_body=[bool(set(tags) & POV_BODY_TAGS) for tags in tag_lists] if pov else [])


class CastError(ValueError):
    """A character that cannot be cast into an interaction (shown on the bible page)."""


CAST_PANELS = ("front", "three_quarter", "side", "back")  # every panel an interaction shot can ask a character for


def character_slot(character: Project, role: str = "", share: int = 100) -> CastSlot:
    """A slot played by this character project, with the snapshot captions need (its trigger, subject and identity
    tags): captions never load another project, and a later edit of the character does not relabel rendered shots."""
    name = character.name
    if character.kind != "character":
        raise CastError(f"{name} is not a character project")
    if not normalize_trigger(character.bible.trigger):
        raise CastError(f"{name} has no trigger word")
    panels = {pl.key: pl for pl in character.panels}
    for key in CAST_PANELS:
        if key not in panels or not panels[key].approved_path():
            raise CastError(f"{name}: approve its {key.replace('_', '-')} panel first")
    b = character.bible
    if b.subject not in GENDER_NOUN:  # it becomes the person's count tag (1girl / 1boy / 1other)
        raise CastError(f"{name}: its subject {b.subject!r} is not one of {', '.join(GENDER_NOUN)}")
    return CastSlot(role=role, character=name, share=share, trigger=normalize_trigger(b.trigger), subject=b.subject,
                    identity=b.tags_in(TagCategory.IDENTITY), design_image=character.design_image)
