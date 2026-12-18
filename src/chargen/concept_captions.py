"""Concept captions and checks: the inverse of character captions.

The trigger absorbs only the concept's own tags. The people's hair, skin and build stay explicit, so the LoRA does
not tie the outfit or action to one look."""
from __future__ import annotations

import re
from collections import Counter

from .captions import normalize_trigger
from .concept_vocab import GENDER_NOUN, POV_BODY_TAGS, POV_TAGS, pool_values
from .concept_prompts import is_pov, panel_view, reference_clothes, viewer_shows
from .coverage import plan_mismatches
from .models import Candidate, ConceptBible, Panel, Person, Project, RunOptions, Shot, TagCategory
from .prompts import style_phrase
from .tags import (GENDER_WORD, SUBJECT_TAGS, add_count, classify, count_people, gender_counts, is_count_tag,
                   split_tags)

_WORD = {"1girl": "girl", "1boy": "boy", "1other": "other"}
# What the tagger says when a render kept the mannequin instead of drawing a person.
_BLEED = {"grey skin", "gray skin", "colored skin", "bald", "mannequin", "faceless", "no humans", "doll joints"}


def count_tags(tagger_tags: list[str], cast: list[Person]) -> list[str]:
    """What the tagger counted (the caption describes the image); the plan only when it counted nothing."""
    seen = [t for t in tagger_tags if is_count_tag(t) and t != "solo"]
    if seen:
        return seen
    c = Counter(p.gender for p in cast)
    return [f"{c[g]}{w}{'s' if c[g] > 1 else ''}" for g, w in _WORD.items() if c[g]] or ["1other"]


def tag_caption(shot: Shot, bible: ConceptBible, options: RunOptions) -> str:
    trigger = normalize_trigger(bible.trigger)
    counts = count_tags(shot.tagger_tags, shot.cast)
    if bible.camera == "pov" and shot.viewer and set(shot.tagger_tags) & POV_BODY_TAGS:
        # the viewer's hands are a person to the tagger (spike: 1boy on 8/8): when it did not count them, the caption
        # does, so every hands image is captioned alike (and as the Test rows prompt it)
        if (seen := count_people(counts)) is not None and seen <= len(shot.cast):
            counts = add_count(counts, shot.viewer.gender)
    solo = ["solo"] if len(counts) == 1 and counts[0] in SUBJECT_TAGS else []
    alt_style = split_tags(shot.style or "")
    # A cast character's trigger absorbs its identity tags, as in its own LoRA; but not a tag another person in the
    # shot was planned with: tags cannot say whose it is, and pruning it would teach "never red hair next to Rika".
    chars = [normalize_trigger(c.trigger) for c in shot.cast if c.is_character() and c.trigger]
    planned = {t for c in shot.cast if not c.is_character() for t in c.traits()}
    identity = {t for c in shot.cast if c.is_character() for t in c.identity} - planned
    drop = set(bible.tags) | SUBJECT_TAGS | {trigger, *chars} | identity
    # Only what the tagger saw, as for characters: renders do not always follow the plan.
    body = [t for t in shot.tagger_tags
            if t not in drop and not is_count_tag(t) and (alt_style or classify(t) != TagCategory.STYLE)]
    # POV: the camera tags stay explicit, right after the triggers (prompted as "pov, paycpt"; design 2026-12-06),
    # "pov" first, then the rest as the tagger listed them
    # "pov" always (the tagger rarely says it without the viewer's hands: real run 0/20), the rest from the tagger
    camera = ["pov", *(t for t in shot.tagger_tags if t in POV_TAGS - {"pov"})] if bible.camera == "pov" else []
    return ", ".join(dict.fromkeys(t for t in [*counts, *solo, trigger, *chars, *camera, *alt_style, *body] if t))


_FACE = re.compile(r"\b(eyes|pupils|eyelashes|eyebrows|heterochromia|freckles|fang|fangs|teeth)\b")
_PRONOUNS = {"1girl": ("her", "her"), "1boy": ("him", "his")}  # object, possessive


def _cast_rules(shot: Shot) -> list[str]:
    """Interactions: who does what (the roles the people were dealt with, so a reworded bible never re-labels a
    rendered image), and the cast characters, called only by their trigger. A character without a role is named by
    gender, which is ambiguous next to someone of the same gender (spike)."""
    roles = [c.role for c in shot.cast]
    rules = []
    if any(roles):
        rules.append("Say who does what: " + "; ".join(f"one person {r}" for r in roles if r) + ".")
    for c, role in zip(shot.cast, roles):
        if not c.is_character():
            continue
        t = normalize_trigger(c.trigger)
        obj, pos = _PRONOUNS.get(c.gender, ("them", "their"))
        lead = f"The person who {role}" if role else f"The {GENDER_NOUN.get(c.gender, 'person')}"
        rules.append(f'{lead} is "{t}": call {obj} only "{t}" and do not describe {pos} appearance.')
    return rules


VIEWER_HANDS = ("If the viewer's hands show, say what they do and whose they are (for example a man's hands in black "
                "sleeves).")


def nl_instruction(shot: Shot, bible: ConceptBible, options: RunOptions) -> str:
    trigger = normalize_trigger(bible.trigger)
    n = max(1, len(shot.cast))
    outfit = bible.concept_type == "outfit"
    if outfit:
        concept = (f'The {"person wears" if n == 1 else "people wear"} the "{trigger}": call the outfit only '
                   f'"{trigger}" and do not describe its garments, colors or details.')
    else:
        group = n > 1 or bible.camera == "pov"  # a POV has roles and cast characters even alone on screen
        beyond = " beyond saying who does what" if group and any(c.role for c in shot.cast) else ""
        concept = (f'The {"person is" if n == 1 else "people are"} doing "{trigger}": call the action only '
                   f'"{trigger}" and do not describe the body positions it involves{beyond}.')
    traits = "hair color, hairstyle, skin and build" + ("" if outfit else ", and their clothing")
    chars = [c for c in shot.cast if c.is_character()]
    rules = [concept]
    if bible.camera == "pov":
        rules.append("The image is seen through the viewer's eyes: the viewer is not a person in the scene. "
                     + VIEWER_HANDS)
    if (n > 1 or bible.camera == "pov") and not outfit:
        rules += _cast_rules(shot)
    if not chars:
        rules.append(f"Describe {'the person' if n == 1 else 'each person'}'s appearance: {traits}.")
    elif len(chars) < n:
        rules.append(f"Describe the appearance of everyone else: {traits}.")
    if n - len(chars) > 1:  # two pool people: the spike's trait swaps
        rules.append("Make clear which person has which appearance.")
    alt = split_tags(shot.style or "")
    rules.append(f"Mention that the image is drawn in a {style_phrase(', '.join(alt))} style." if alt
                 else "Do not describe the art style.")
    return ("Write one to three sentences describing this image as a caption for training an image generation model. "
            "Describe the camera framing and angle, " + ("the pose, " if outfit else "")
            + "the facial expressions and the setting. " + " ".join(rules) + " Output only the caption.")


_LOOK_DIMS = ("hair_color", "hair_style", "skin", "body")  # the look the subject pool plans
_HAIR_LENGTHS = {"very short hair", "short hair", "medium hair", "long hair", "very long hair", "absurdly long hair"}


def _planned(c: Person) -> set[str]:
    return set(split_tags(", ".join(c.traits()))) | set(c.identity)


def _head(garment: str) -> str:
    return re.split(r"[ -]", garment)[-1]  # "white t-shirt" -> "shirt", "tank top" -> "top"


def _covers(garment: str, tag: str) -> bool:
    """A planned garment accounts for a tag of the same kind of garment ("white shirt" for "t-shirt", "black pants"
    for "pants"): the plan sets the garment, not its color or every word the tagger uses for it."""
    return _head(garment) == _head(tag)


# Final review (GPU check: the leak flag fired on 48/48 shots, clean ones too):
# - the pool outfits never name shoes, socks or belts, so any the render draws would flag: the prompt still names the
#   reference's, the check leaves them out;
# - a planned outer garment the render shows has something under it, which the plan does not set (the portrait draws
#   a white tee under a planned leather jacket, a shirt under a suit or overalls).
_UNCHECKED_CLOTHES = re.compile(r"\b(footwear|shoes|sneakers|boots|sandals|heels|loafers|slippers|socks|belt)\b")
_OUTER = {"jacket", "coat", "blazer", "cardigan", "hoodie", "overalls", "suit", "vest", "parka", "windbreaker",
          "raincoat", "trenchcoat"}
_UNDER = {"shirt", "top", "tee", "camisole", "undershirt", "turtleneck"}


def reference_look(p: Project, item: Shot, tags: list[str]) -> list[str]:
    """Tags of the people in the references that a shot drawn without mannequins copied, where the plan says
    otherwise (review of Batch B): seen on the references, not planned for this shot's cast (or its POV viewer), not
    part of the concept, and either
    - a look the subject pool plans (hair color and style, skin, body): eye colour or breasts are never planned, and a
      hair length only when every person's was (a ponytail implies long hair), or
    - a reference garment the prompt names (`reference_clothes`) that no planned garment accounts for: not footwear,
      socks or belts, and not a top under a planned jacket, suit or overalls the render shows. Outfit concepts leave
      clothes to their "outfit tags not in the concept" check."""
    b = p.bible
    seen = set(b.seen_tags)
    planned = set().union(*(_planned(c) for c in [*item.cast, *([item.viewer] if item.viewer else [])]))
    garments = [g for g in planned if classify(g) == TagCategory.OUTFIT]
    look = {t for dim in _LOOK_DIMS for v in pool_values(p.options.subject_pool, dim) for t in split_tags(v)}
    free_length = any(not _planned(c) & _HAIR_LENGTHS for c in item.cast)
    clothes = set() if b.concept_type == "outfit" else {
        t for t in reference_clothes(b) if not _UNCHECKED_CLOTHES.search(t)}
    shown = {_head(t) for t in tags}
    layered = any(_head(g) in _OUTER and _head(g) in shown for g in garments)  # something is drawn under it

    def leaked(t: str) -> bool:
        if t not in seen or t in planned or t in b.tags:
            return False
        if t in clothes:
            return not (any(_covers(g, t) for g in garments) or (layered and _head(t) in _UNDER))
        return t in look and not (t in _HAIR_LENGTHS and free_length)

    return [t for t in tags if leaked(t)]


def concept_mismatches(p: Project, item: Panel | Shot, cand: Candidate) -> list[str]:
    """Where the tagger's reading contradicts the plan. Panels are mannequins: only the concept is checked there."""
    if not cand.tags:
        return []
    t = set(cand.tags)
    problems = []
    missing = [x for x in p.bible.tags if x not in t]
    if missing and len(missing) * 2 > len(p.bible.tags):  # the tagger misses single tags; most missing is a miss
        problems.append("concept not rendered: missing " + ", ".join(missing[:4]))
    if isinstance(item, Panel) and is_pov(p):  # the tagger reads `pov` on mannequins unreliably (spike: 5/12)
        return problems
    if isinstance(item, Panel):  # front / three-quarter have no tag the tagger reads reliably
        view = panel_view(p, item.key)  # a male panel keeps its female view; an interaction panel has its label
        if view in ("side", "back"):
            plan = {"framing": "full_body", "angle": view, "background": "white"}
            problems += [x for x in plan_mismatches(plan, cand.tags, people=max(1, p.bible.people))
                         if x.startswith("not ")]  # the view only: a mannequin sheet is plain on purpose
        return problems
    n = max(1, len(item.cast))
    if is_pov(p):
        problems += _pov_problems(p, item, cand, n)
    else:
        plan = {a: getattr(item, a) for a in ("framing", "angle", "background")}
        problems += plan_mismatches(plan, cand.tags, people=n)
    if p.bible.mannequins:
        if bleed := sorted(t & _BLEED):
            problems.append("mannequin traits: " + ", ".join(bleed))
    elif leak := reference_look(p, item, cand.tags):  # no mannequin to copy: the reference people are the risk
        problems.append("looks like the reference people: " + ", ".join(leak[:4]))
    if not is_pov(p):
        if n > 1 and "solo" in t:
            problems.append("only one person")
        elif n > 1 and (seen := count_people(cand.tags)) is not None and seen != n:
            problems.append(f"{seen} {'person' if seen == 1 else 'people'} instead of {n}")
    for c in item.cast:
        # from behind the face cannot be seen: its tags would flag every back shot
        look = [x for x in c.identity if not (item.angle == "back" and _FACE.search(x))]
        if c.is_character() and look:
            gone = [x for x in look if x not in t]
            if len(gone) * 2 > len(look):  # the tagger misses single tags; most missing is a miss
                problems.append(f"{c.character} off-model: missing " + ", ".join(gone[:4]))
    if planned := sorted({c.hair_color for c in item.cast if c.hair_color} - t):
        problems.append("hair color not as planned: " + ", ".join(planned))
    if p.bible.concept_type == "outfit":
        # Captions prune only the concept's exact tags: other garment words would stay and split the outfit
        # between the trigger and the caption. Adding them to the concept tags fixes that.
        extra = [x for x in cand.tags if x not in p.bible.tags and classify(x) == TagCategory.OUTFIT]
        if extra:
            problems.append("outfit tags not in the concept: " + ", ".join(extra[:4]))
    return problems


def _pov_problems(p: Project, shot: Shot, cand: Candidate, n: int) -> list[str]:
    """A POV shot: the camera is its panel's, so only the background, the camera itself and who is in it are checked.
    The tagger counts the viewer's hands as a person of the viewer's gender (spike: 1boy on 8/8), or not at all."""
    t = set(cand.tags)
    shows = viewer_shows(p, shot)
    plan = {"framing": "full_body", "angle": "front", "background": shot.background}
    problems = [x for x in plan_mismatches(plan, cand.tags, people=n)
                if x.startswith("plain background") or (x == "more than one person" and not shows)]
    if shows and "pov" not in t:  # without the viewer's hands the tagger rarely says pov (real run: 0/20)
        problems.append("not a POV image")
    if shows and not t & POV_BODY_TAGS:
        problems.append("viewer's hands missing")
    if not shows and t & POV_BODY_TAGS:
        problems.append("viewer's hands drawn")
    if n > 1 and "solo" in t:
        problems.append("only one person")
    elif (seen := gender_counts(cand.tags)) is not None:
        cast = Counter(GENDER_WORD.get(c.gender, "other") for c in shot.cast)
        viewer = GENDER_WORD.get(shot.viewer.gender) if shot.viewer else None
        extra = lambda g: shows and viewer in (None, g)  # a viewer of any gender may be counted as any
        if (any(seen.get(g, 0) < k for g, k in cast.items())
                or any(k > cast[g] + extra(g) for g, k in seen.items())
                or sum(seen.values()) > n + shows):
            planned = ", ".join(count_tags([], shot.cast))
            counted = ", ".join(x for x in cand.tags if is_count_tag(x) and x != "solo")
            problems.append(f"counted {counted} instead of {planned}" + (" and the viewer" if shows else ""))
    return problems
