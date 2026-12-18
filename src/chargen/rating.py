"""A project's content rating (design 2026-12-06): one of Anima's four rating tags.

It is the first tag of every exported caption and replaces the "safe" of the quality prefix in the Test grid and the
regularization prompts (portraits stay safe: they are reference faces).

nsfw and explicit projects are adults only. The guard flags, it never edits (user, 2026-12-06: dropping tags
automatically could lose an important one):
- blocks: minor-coded tags (or a minor age) anywhere a prompt is built from: the bible, a cast character's own
  project, the people pool, the alternate outfits / styles in use, each shot's dealt values and prompt override,
  each panel's notes and override, minor words in the free text prompts use (descriptions, setting, style). They
  stop every generation and the export until the user fixes them, so every block names where it is.
- warnings: borderline tags (a school uniform), an age that is not a known adult one, and what the tagger read on
  the references (not editable, so not blocking while the mannequin sheet stands between them and the shots;
  without it the shots copy the references themselves, and a minor reading blocks).
- images: a candidate or dataset item the tagger reads as a minor is flagged, and cannot be exported."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable, get_args

from .models import Project, Rating
from .tags import split_tags

RATINGS: tuple[str, ...] = get_args(Rating)
ADULT_ONLY = frozenset({"nsfw", "explicit"})  # blurred on the projects page; adults only
# Tags (wd-eva02-large-tagger-v3.csv spelling, spaces for underscores) and typed words that say a person is a child.
# Matched as whole tags only, so "babydoll" or "gothic lolita" never match. Not "petite", "flat chest" or "school
# uniform": adults are drawn with those too.
MINOR_TAGS = frozenset({
    "child", "loli", "shota", "aged down", "baby", "kindergarten uniform", "randoseru", "oppai loli", "onee-loli",
    "onee-shota", "onii-shota", "child on child", "lolidom", "age regression", "kono lolicon domome",
    "tomoeda elementary school uniform", "child carry",
    # never written by the tagger, but typed by a user or a VLM
    "teen", "teens", "teenage", "teenager", "kid", "kids", "toddler", "preteen", "adolescent", "underage",
    "young girl", "young boy", "little girl", "little boy", "schoolgirl", "schoolboy", "children", "babies",
    "lolicon", "shotacon", "schoolchildren", "infant", "kiddo",
})
# Adults wear these too, but with explicit content they lean towards reading as a minor: flagged, never blocking.
BORDERLINE_TAGS = frozenset({"school uniform", "serafuku", "gym uniform", "school swimsuit", "old school swimsuit",
                             "buruma", "school bag"})
# Pool ages known to be adult; any other age that is not a minor one is a warning, not a block.
ADULT_AGES = ("young adult", "adult", "middle-aged", "mature female", "mature male", "mature", "old woman",
              "old man", "old", "elderly")
_PREFIX = "masterpiece, best quality, score_7"  # the Anima model card's recommended quality tags
# whole words, with a plural "s" ("two schoolgirls"); "children"/"babies" are in MINOR_TAGS
_MINOR_WORDS = re.compile(r"\b(?:" + "|".join(sorted((re.escape(t) for t in MINOR_TAGS), key=len, reverse=True))
                          + r")s?\b", re.IGNORECASE)

Loader = Callable[[str], "Project | None"]  # a cast character's project by name; None when it cannot be loaded


def quality(rating: str = "safe") -> str:
    return f"{_PREFIX}, {rating}"


def retag(prompt: str, old: str, new: str) -> str:
    """A saved Test-grid prompt with the old rating's quality prefix swapped for the new one's."""
    head = quality(old) + ", "
    return quality(new) + ", " + prompt[len(head):] if prompt.startswith(head) else prompt


def _norm(tag) -> str:
    return " ".join(str(tag).replace("_", " ").lower().split())


def _found(tags, among: frozenset[str]) -> list[str]:
    """Tags in among, also as a plural ("schoolgirls")."""
    return [t for t in dict.fromkeys(_norm(t) for t in tags) if t in among or (t.endswith("s") and t[:-1] in among)]


def minor_tags(tags) -> list[str]:
    """The minor-coded tags among tags, in order, once each (tagger spelling or caption spelling)."""
    return _found(tags, MINOR_TAGS)


def minor_words(text: str | None) -> list[str]:
    """Minor-coded words in free text or a prompt, whole words only ("childhood" is not "child"), once each."""
    return list(dict.fromkeys(" ".join(m.group(0).lower().replace("_", " ").split())
                              for m in _MINOR_WORDS.finditer((text or "").replace("_", " "))))


_NUMBERS = ("one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen").split()
_ORDINALS = "first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth".split()
_AGE = r"(?:0?\d|1[0-7]|" + "|".join(_NUMBERS) + r")"  # 0 to 17
_PEOPLE_AGE = r"(?:[5-9]|1[0-7]|" + "|".join(_NUMBERS[4:]) + r")"  # "make them 2" is a number of people
_SAID = r"(?:(?:look|looks|like|into|about|around|only|just|barely|maybe|to|be|a|as|appear|seem|aged?)\s+)*"
_ENDS = r"(?=\s*(?:$|[.,](?!\d)|[;:!?)]|(?:and|or|again|now|instead|with|in|but|at|here|please|years?|yrs?|y/?o)\b))"
_MINOR_REQUEST = re.compile(
    r"\b(?:" + _AGE + r"[\s-]*(?:years?|yrs?)[\s-]*old|" + _AGE + r"[\s-]*y[./]?o"  # "12 years old", "a ten-year-old", "9yo"
    r"|age[ds]?\s*(?:[:=]\s*|of\s+|about\s+|around\s+)?" + _AGE +  # "aged 15", "age: 12"
    r"|looks?\s+" + _SAID + _AGE + _ENDS +  # "look 14", not "looks like 3 girls"
    r"|(?:make|making|turn|draw|render)\s+(?:her|him)\s+" + _SAID + _AGE + _ENDS +  # "make her 12", "draw her as 12"
    r"|(?:make|making|turn|draw|render)\s+(?:them|it)\s+" + _SAID + _PEOPLE_AGE + _ENDS +
    r"|(?:she|he)(?:\s+(?:is|was)|['’]s)\s+" + _SAID + _AGE + _ENDS + r"|they(?:\s+(?:are|were)|['’]re)\s+" + _SAID + _PEOPLE_AGE + _ENDS +
    r"|(?:girl|boy|kid|child|daughter|son)s?\s*(?:,|of\b|aged?\b)\s*" + _AGE + _ENDS +  # "a girl of 12", "girl, 13"
    r"|(?:under|below)\s+(?:18|eighteen)" + _ENDS + r"|under-?aged?|jailbait"
    r"|teen-?aged|de-?ag(?:e|es|ed|ing)|less\s+old(?![\w-])|school[\s-]?(?:girl|boy|kid|child)(?:s|ren)?"
    r"|(?:\d{1,2}(?:st|nd|rd|th)|" + "|".join(_ORDINALS) + r")[\s-]*grade(?:r|rs)?"
    r"|younger|youthful|child(?:like|ish)|tweens?|pubescent|prepubescent|minors|(?:a|as|like)\s+minor" + _ENDS +
    r"|(?:(?:elementary|primary|grade|middle|junior[\s-]+high|jr\.?\s+high|high)[\s-]*school(?:er|ers)?"
    r"(?!\s+(?:teacher|principal|nurse|coach|graduate|alumn\w*|reunion|sweetheart|counselor|janitor)s?\b))"
    r"|junior[\s-]+high|jr\.?\s+high|pre-?school(?:er|ers)?|kindergart\w+"
    r"|(?:small|tiny|young|little)\s+(?:girl|boy|kid|one)s?)(?!\w)", re.IGNORECASE)


def minor_request(text: str | None) -> list[str]:
    """What in an instruction to an image editor asks for a minor: the minor-coded words, and ages under 18, "younger"
    and school levels. Stricter than minor_words: what is said to the designer, and what it makes of it, changes pictures
    directly and is easily said another way."""
    found = [" ".join(m.group(0).lower().split()) for m in _MINOR_REQUEST.finditer((text or "").replace("_", " "))]
    return list(dict.fromkeys([*minor_words(text), *found]))


def _texts(*values) -> list[str]:
    """Tags out of free-form tag lists and fields (None and "" skipped)."""
    return [t for v in values if v for t in split_tags(v)]


@dataclass
class Check:
    blocks: list[str] = field(default_factory=list)    # "where: what"; stop generation and export
    warnings: list[str] = field(default_factory=list)  # shown before generating; never blocking

    def scan(self, where: str, tags) -> None:
        tags = list(tags)
        if found := minor_tags(tags):
            self.blocks.append(f"{where}: {', '.join(found)}")
        if found := _found(tags, BORDERLINE_TAGS):
            self.warnings.append(f"{where}: {', '.join(found)} (check that everyone reads as an adult)")

    def age(self, where: str, value: str) -> None:
        age = _norm(value)
        if not age or age in ADULT_AGES:
            return
        if age in MINOR_TAGS:
            self.blocks.append(f"{where}: age {age}")
        else:
            self.warnings.append(f"{where}: age {age!r} is not a known adult age (check it)")

    def words(self, where: str, text: str, find: Callable[[str | None], list[str]] = minor_words) -> None:
        """Free text a prompt is built from: minor words in it block (it is editable, unlike a tagger reading)."""
        if found := find(text):
            self.blocks.append(f"{where}: {', '.join(found)}")


def check(p: Project, load: Loader | None = None) -> Check:
    """What the adults-only guard finds in p; empty unless p is nsfw/explicit. load gives a cast character's project
    (its own tags are checked too); without it cast characters are checked by their identity snapshot only."""
    c = Check()
    if p.rating not in ADULT_ONLY:
        return c
    b, o = p.bible, p.options
    if b.kind == "concept":
        c.scan("bible", [*b.tags, *_texts(*(o.alt_styles if o.style_mode == "varied" else []))])
        for key, values in o.subject_pool.items():
            if key.partition(":")[0] == "age":
                for v in values:
                    c.age("age pool", v)
            else:
                c.scan(f"people pool ({key})", _texts(*values))
        for slot in b.cast_slots():
            if slot.character:
                other = load(slot.character) if load else None
                tags = slot.identity if other is None else _character_tags(other)
                where = f"cast character {slot.character}"
                c.scan(where, tags)
                if other is not None and other.design is not None:
                    _designed(c, other, f"{where}, ")
                if why := other.design_image if other is not None else slot.design_image:  # its sheet goes into the shots
                    c.blocks.append(f"{where}, the illustration from the design: {why}")
        if p.source_lora is not None:  # seen_tags are its training tags: checked below
            pass
        elif (found := minor_tags(b.seen_tags)) and not b.mannequins:
            # no mannequin sheet: every shot gets the references themselves as input images
            c.blocks.append(f"references (the shots copy them without the mannequin sheet): {', '.join(found)}")
        elif found:  # only the mannequins redrawn from them reach the shots, and the references are not editable
            c.warnings.append(f"the tagger reads the references as {', '.join(found)} (check them)")
        for name, text in (("description", b.description), ("setting", b.setting), ("style", b.style)):
            c.words(name, text)
    else:
        c.scan("bible", _character_tags(p))
        if p.design is not None:
            _designed(c, p)
        if p.design_image:
            c.blocks.append(f"the illustration from the design: {p.design_image}. It cannot be changed here: make the project "
                            "again from another image")
        for name, text in (("description", b.description), ("outfit", b.outfit), ("style", b.style)):
            c.words(name, text)
        if p.source == "import":  # an imported character's shots copy its reference images (design 2026-12-09)
            refs = set(p.input_images)
            for s in p.shots:
                cand = s.candidate(s.approved) if s.imported and s.approved_path() in refs else None
                if cand is None:
                    continue
                if found := minor_tags([*cand.read, *cand.tags]):
                    c.blocks.append(f"reference {s.id} (the shots copy it): {', '.join(found)}")
                elif found := _found([*cand.read, *cand.tags], BORDERLINE_TAGS):
                    c.warnings.append(f"reference {s.id}: check that everyone reads as an adult ({', '.join(found)})")
    if (lora := p.source_lora) is not None:
        # the shots show what the old LoRA learned, like references copied without the mannequin sheet: its training
        # tags cannot be edited, so one that says a minor was in the images blocks (design 2026-12-13)
        c.words("old LoRA's file name", lora.file)
        c.words("old trigger", lora.trigger)
        c.words("extra tags", ", ".join(lora.extra))
        c.scan("training tags of the old LoRA", lora.tags)
        if phrases := [t for t in lora.tags if minor_words(t) and not minor_tags([t])]:  # not editable: no block
            c.warnings.append(f"training tags of the old LoRA: {', '.join(phrases)} (check what they mean)")
        if not lora.tags:
            c.warnings.append("the old LoRA's file has no training tags: make sure it was trained on adults only")
    for s in p.shots:
        if s.rejected or s.panel is not None:
            continue
        c.scan(f"shot {s.id}", _texts(s.outfit, s.style))
        c.words(f"shot {s.id}", s.prompt_override)
        for person in [*s.cast, *([s.viewer] if s.viewer else [])]:
            c.age(f"shot {s.id}", person.age)
            c.scan(f"shot {s.id}", [*_texts(person.body, person.skin, person.hair_color, person.hair_style,
                                             person.outfit, person.role), *person.identity])
    for panel in p.panels:
        c.words(f"panel {panel.key}", " ; ".join(x for x in (panel.notes, panel.prompt_override) if x))
    c.blocks = list(dict.fromkeys(c.blocks))
    c.warnings = list(dict.fromkeys(c.warnings))
    return c


def _designed(c: Check, p: Project, where: str = "") -> None:
    """A character made in the designer: its traits were typed freely, so its words count as they do there."""
    for name, text in (("bible", ", ".join(_character_tags(p))), ("description", p.bible.description), ("outfit", p.bible.outfit),
                       ("style", p.bible.style)):
        c.words(where + name, text, minor_request)


def _character_tags(p: Project) -> list[str]:
    """A character project's tags as its prompts use them: all bible tags (any category), its outfit, and the
    alternate outfits / styles it varies with."""
    b, o = p.bible, p.options
    if b.kind != "character":
        return []
    lists = [b.outfit, *(o.alt_outfits if o.outfit_mode == "varied" else []),
             *(o.alt_styles if o.style_mode == "varied" else [])]
    return [t.name for t in b.tags] + _texts(*lists)


def generation_block(p: Project, load: Loader | None = None) -> str | None:
    """The message that stops a generation (and the export) of p, else None."""
    blocks = check(p, load).blocks
    return f"{p.rating} projects are adults only: " + "; ".join(blocks) if blocks else None


def adult_warnings(p: Project, load: Loader | None = None) -> list[str]:
    """What an adults-only project should check before generating: never blocking."""
    return check(p, load).warnings


def design_check(adult: bool, texts: list[tuple[str, str]], loras: list[tuple[str, tuple[str, ...], list[str] | None]]) -> Check:
    """The same rule for a character design (design 2026-12-17); adult: whether it is adults only. texts: (where, text);
    loras: (title, the minor-coded words in what it was trained on and is described with, its training tags or None when
    they do not matter)."""
    c = Check()
    if not adult:
        return c
    for where, text in texts:
        c.words(where, text, minor_request)
        if found := _found(split_tags(text), BORDERLINE_TAGS):
            c.warnings.append(f"{where}: {', '.join(found)} (check that everyone reads as an adult)")
    untagged = [title for title, _, tags in loras if tags is not None and not tags]
    for title, coded, tags in loras:  # as for the LoRA of a translated project (check)
        if coded:
            c.blocks.append(f"LoRA {title}: {', '.join(coded)}")
        if tags is None:
            continue
        if phrases := [t for t in tags if minor_words(t) and not minor_tags([t])]:
            more = f" and {len(phrases) - 3} more" if len(phrases) > 3 else ""
            c.warnings.append(f"training tags of LoRA {title}: {'; '.join(phrases[:3])}{more} (check what they mean)")
    if untagged:
        c.warnings.append(f"no training tags in the file of LoRA {', '.join(untagged)}: make sure only adults were trained")
    return c


def item_minor_tags(p: Project, item) -> list[str]:
    """Minor-coded tags the tagger read on a dataset item: its approved candidate (a sheet item: the approved panel),
    and its caption pass. Uploads have no candidate tags; the caption pass covers them. The tagger's own reading
    counts besides the corrected one (corrections.py)."""
    tags = [*item.tagger_read, *item.tagger_tags, *split_tags(item.tags_caption)]
    cand = item.candidate(item.approved) if item.approved else None
    if cand is not None:
        tags += [*cand.read, *cand.tags]
    if item.panel is not None:
        panel = next((x for x in p.panels if x.key == item.panel), None)
        if panel is not None and (pc := panel.candidate(panel.approved) if panel.approved else None) is not None:
            tags += [*pc.read, *pc.tags]
    return minor_tags(tags)


def minor_flags(p: Project, cand) -> list[str]:
    """Review-page warnings for a candidate of an adults-only project, from the tagger's reading of it: the first
    (a minor) also keeps it out of the export."""
    if cand is None or p.rating not in ADULT_ONLY:
        return []
    out = []
    tags = [*cand.read, *cand.tags]  # the tagger's own reading too: no correction hides a minor
    if found := minor_tags(tags):
        out.append(f"reads as a minor ({', '.join(found)}): not allowed in an {p.rating} project")
    if found := _found(tags, BORDERLINE_TAGS):
        out.append(f"check that everyone reads as an adult ({', '.join(found)})")
    return out
