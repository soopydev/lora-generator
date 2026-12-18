"""Booru tag helpers following Anima's conventions (lowercase, spaces instead of underscores)."""
from __future__ import annotations

import re

from .models import TagCategory

SUBJECT_TAGS = {"1girl", "1boy", "1other", "solo"}

_OTHER_EXACT = {
    "closed eyes", "half-closed eyes", "one eye closed", "wide-eyed", "looking at viewer", "looking back",
    "looking away", "looking to the side", "looking up", "looking down", "solo",
    # expression tags that share a word with identity tags ("teeth")
    "teeth", "clenched teeth", "upper teeth only", "lower teeth only",
}
# Pose phrases ("hand in own hair", "arms behind back") would otherwise hit the identity/outfit word lists.
# Kept narrow so that "arm tattoo" or "arm ribbon" still classify by their noun.
_OTHER_PREFIX = re.compile(
    r"^(looking|holding|spoken) |^(hand|hands|arm|arms) (on|up|behind|in|at|between|under|over|to|around|out|raised|support)\b"
)
_HAIR_ACCESSORY = re.compile(r"\bhair (ornament|ribbon|bow|flower|band|clip|tie|bobbles)\b|\b(hairclip|hairband|hairpin)\b")
_STYLE = re.compile(
    r"\(medium\)$|\b(sketch|lineart|monochrome|greyscale|flat color|cel shading|realistic|photorealistic|chibi|"
    r"pixel art|official art|anime coloring|watercolor|oil painting|traditional media|painterly|3d)\b"
)
_OUTFIT_WORDS = (
    "dress shirt skirt jacket coat hoodie sweater vest uniform serafuku pants shorts jeans boots shoes sneakers "
    "sandals socks thighhighs pantyhose stockings gloves hat cap beret hood scarf necktie tie bowtie ribbon bow belt "
    "cape capelet cloak apron kimono armor earrings necklace choker bracelet glasses eyewear sleeves collar buttons "
    "pocket zipper leotard bikini swimsuit headband headphones bag backpack mask frills lace sailor pajamas suit "
    "blouse cardigan bodysuit legwear footwear jewelry warmers cuffs strap neckerchief sleeveless eyepatch harness blazer lapels"
).split()
_OUTFIT = re.compile(
    r"\b(" + "|".join(_OUTFIT_WORDS) + r"|tank top|crop top|off shoulder|heels|formal|office lady)\b"
    r"|\w(skirt|dress|shirt|coat)\b"  # compounds: miniskirt, sundress, undershirt, raincoat
)
_IDENTITY = re.compile(
    r"\b(hair|eyes|pupils|ahoge|bangs|sidelocks|braid|braids|ponytail|twintails|side up|cut|bun|ear|ears|tail|tails|"
    r"horn|horns|wings|halo|freckles|mole|mark|marks|markings|scar|skin|skinned|tanlines|fang|fangs|teeth|breasts|"
    r"chest|muscular|tattoo|heterochromia|eyelashes|eyebrows)\b"
)


_COUNT = re.compile(r"(\d+\+?|multiple) ?(girl|boy|other)s?")


_EXACT_COUNT = re.compile(r"(\d+)(girl|boy|other)s?")


def gender_counts(tags: list[str]) -> dict[str, int] | None:
    """How many people of each gender the tagger counted ({"girl": 2, "boy": 1}); None without an exact count for
    every gender it saw ("6+girls" or "multiple boys" alone, or no count tag at all)."""
    exact: dict[str, int] = {}
    vague: set[str] = set()
    for t in tags:
        if m := _EXACT_COUNT.fullmatch(t):
            exact[m.group(2)] = exact.get(m.group(2), 0) + int(m.group(1))
        elif t != "solo" and (m := _COUNT.fullmatch(t)):
            vague.add(m.group(2))
    # danbooru tags "multiple girls" next to "2girls": only a vague count without an exact one is unknown
    return exact if exact and vague <= set(exact) else None


def count_people(tags: list[str]) -> int | None:
    """How many people the tagger counted (1boy + 2girls = 3); None as for gender_counts."""
    counts = gender_counts(tags)
    return sum(counts.values()) if counts else None


GENDER_WORD = {"1girl": "girl", "1boy": "boy", "1other": "other"}


def add_count(tags: list[str], gender: str) -> list[str]:
    """Count tags with one more person of this gender ("1girl" + 1girl -> "2girls", + 1boy -> "1girl, 1boy", after
    the other count tags); "solo" goes. An unknown gender adds nothing (a POV viewer of any gender)."""
    tags = [t for t in tags if t != "solo"]
    word = GENDER_WORD.get(gender)
    if not word:
        return tags
    for i, t in enumerate(tags):
        if (m := _EXACT_COUNT.fullmatch(t)) and m.group(2) == word:
            tags[i] = f"{int(m.group(1)) + 1}{word}s"
            return tags
    last = max((i for i, t in enumerate(tags) if _COUNT.fullmatch(t)), default=-1)
    return [*tags[:last + 1], gender, *tags[last + 1:]]


def is_count_tag(tag: str) -> bool:
    """Booru subject-count tags: 1girl, 2girls, 6+boys, multiple others, solo."""
    return tag in SUBJECT_TAGS or bool(_COUNT.fullmatch(tag))


def normalize(tag: str) -> str:
    t = tag.strip().lower().replace("\\(", "(").replace("\\)", ")")
    if not t.startswith("score_"):
        t = t.replace("_", " ")
    return " ".join(t.split())


def split_tags(text: str) -> list[str]:
    out: list[str] = []
    for raw in text.split(","):
        t = normalize(raw)
        if t and t not in out:
            out.append(t)
    return out


def classify(tag: str) -> TagCategory:
    t = normalize(tag)
    if t in _OTHER_EXACT or _OTHER_PREFIX.match(t):
        return TagCategory.OTHER
    if _HAIR_ACCESSORY.search(t):
        return TagCategory.OUTFIT
    if _STYLE.search(t):
        return TagCategory.STYLE
    if _OUTFIT.search(t):
        return TagCategory.OUTFIT
    if _IDENTITY.search(t):
        return TagCategory.IDENTITY
    return TagCategory.OTHER
