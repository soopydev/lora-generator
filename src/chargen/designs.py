"""Character designs (design 2026-12-17): traits and LoRAs the user and the chat work out together, the images rendered
from them, and every state on the way. Not tied to a project: <projects>/_designs/<name>.json, images next to it."""
from __future__ import annotations

import re
import uuid
from collections.abc import Callable
from typing import Literal

from pydantic import Field

from . import backends
from .kinds.translated import AT_HEAD, in_close_up, join_tags, source_negative, source_quality
from .lora_catalog import FAMILIES, MAX_STRENGTH, MIN_STRENGTH
from .models import CharacterBible, Rating, Tag, TagCategory, _Model
from .rating import ADULT_ONLY, RATINGS, minor_tags, quality
from .source_lora import trigger_tags
from .store import JsonStore
from .tags import classify, is_count_tag, normalize, split_tags
from .vocab import AXES

DESIGNS_DIR = "_designs"
GROUPS = ("body", "face", "hair", "outfit", "accessories", "style")  # also their order in a prompt
SUBJECTS = ("1girl", "1boy", "1other")
SCENE = "full body, standing, looking at viewer, white background"
MANY_LORAS = 5  # of one family at once: warned about, never refused (user, 2026-12-17). Strengths say nothing: a slider at
# 5 leaves the other LoRAs alone
Family = Literal[tuple(FAMILIES)]


class ChangeError(ValueError):
    """A change that does not fit the design as it is now."""


def new_id(prefix: str) -> str:
    return f"{prefix}{uuid.uuid4().hex[:10]}"


class Trait(_Model):
    group: Literal[GROUPS]
    tag: str = Field(min_length=1, max_length=100)
    by: Literal["user", "chat"] = "user"  # the user's are locked against the chat


class DesignLora(_Model):
    file: str            # the catalog's name of it
    title: str = ""
    family: Family
    role: Literal["design", "image", ""] = ""  # "image" (a pose, an action, a place): never adds a trait
    trigger: str = ""
    strength: float = Field(0.8, ge=MIN_STRENGTH, le=MAX_STRENGTH)
    on: bool = True
    by: Literal["user", "chat"] = "user"  # the chat may only suggest to take out the user's


class Change(_Model):
    """One thing of the design before and after: without "before" it is new, without "after" it goes."""
    id: str = Field(default_factory=lambda: new_id("c"))
    kind: Literal["trait", "lora", "scene", "subject"]
    before: dict | None = None
    after: dict | None = None
    undone: bool = False
    why: str = ""  # the chat's reason
    place: int | None = None  # where in the list a removed one was: undoing puts it back there

    def reverse(self) -> "Change":
        return Change(kind=self.kind, before=self.after, after=self.before, place=self.place)

    def text(self) -> str:
        name = lambda d: d.get("tag") or d.get("title") or d.get("file") or d.get("text") or "nothing"
        b, a = self.before, self.after
        if self.kind in ("scene", "subject"):
            return f"{self.kind}: {name(a or {})}"
        what = "LoRA " if self.kind == "lora" else ""
        if b is None:
            return f"added {what}{name(a)}"
        if a is None:
            return f"removed {what}{name(b)}"
        if self.kind == "lora":
            said = [f"{k} {b[k]} → {a[k]}" for k in ("strength", "trigger") if b[k] != a[k]]
            return f"LoRA {name(a)}: " + ", ".join(said + ([] if b["on"] == a["on"] else ["on" if a["on"] else "off"]))
        return f"{name(b)} → {name(a)}" if b["tag"] != a["tag"] else f"{name(a)}: {'locked' if a['by'] == 'user' else 'open'}"


class Version(_Model):
    """The whole content after a change. Not the rating: going back must not change what the design is allowed to show."""
    n: int
    what: str
    subject: str
    description: str = ""
    traits: list[Trait] = Field(default_factory=list)
    loras: list[DesignLora] = Field(default_factory=list)
    scene: str = ""
    look: str | None = None


class DesignImage(_Model):
    """Drawn from what is written down here, whatever happens to the design meanwhile."""
    id: str
    status: Literal["queued", "done", "failed"] = "queued"
    error: str | None = None
    job_id: str | None = None
    path: str | None = None  # file name inside _designs/<name>/
    family: Family
    rating: Rating = "safe"  # of the design when it was asked for: its prompt says so
    adult: bool = False  # a LoRA that is or may be adult was used
    coded: list[str] = Field(default_factory=list)  # why its LoRAs may not be used for adults only: kept when their files go
    checkpoint: str
    loras: list[DesignLora] = Field(default_factory=list)
    traits: list[str] = Field(default_factory=list)  # what it should show
    scene: str = ""
    prompt: str
    negative: str = ""
    seed: int
    version: int
    parent: str | None = None  # the image this one was edited from
    instruction: str = ""
    # What stays true of an edit when the images before it are deleted:
    origin_loras: list[DesignLora] = Field(default_factory=list)  # they drew the image it goes back to
    origin_minor: list[str] = Field(default_factory=list)  # minor-coded words in what the images before it were asked for or read as
    tags: list[str] = Field(default_factory=list)   # what the tagger reads
    unread: bool = False  # the tagger could not: nobody knows what it shows
    flags: list[str] = Field(default_factory=list)  # what went differently than asked for: shown, never acted on


class Message(_Model):
    """What the user said to the chat, and the answer."""
    id: str = Field(default_factory=lambda: new_id("m"))
    text: str
    image: str | None = None  # the image of the design shown with it
    only_suggest: bool = False  # a question: whatever the answer would change needs the user's click
    status: Literal["queued", "running", "done", "failed"] = "queued"
    error: str | None = None
    reply: str = ""
    changes: list[Change] = Field(default_factory=list)      # made; undone ones are marked
    suggestions: list[Change] = Field(default_factory=list)  # need the user's click
    rejected: list[str] = Field(default_factory=list)        # what the answer wanted and could not be, with the reason
    render: bool = False  # a picture would help now
    edit: str = ""  # what could be changed on the pinned image, as an instruction
    edit_of: str | None = None  # that image: a suggestion is not for another one

    @property
    def open(self) -> bool:
        return self.status in ("queued", "running")


class Design(_Model):
    name: str
    rating: Rating = "safe"
    subject: Literal[SUBJECTS] = "1girl"
    description: str = ""
    traits: list[Trait] = Field(default_factory=list)
    loras: list[DesignLora] = Field(default_factory=list)
    scene: str = SCENE  # what an image shows besides the character
    look: str | None = None  # the pinned image
    checkpoints: dict[str, str] = Field(default_factory=dict)  # by family: last used
    images: list[DesignImage] = Field(default_factory=list)
    versions: list[Version] = Field(default_factory=list)
    messages: list[Message] = Field(default_factory=list)
    project: str | None = None  # made from it

    def image(self, iid: str | None) -> DesignImage | None:
        return next((i for i in self.images if i.id == iid), None)

    def message(self, mid: str) -> Message | None:
        return next((m for m in self.messages if m.id == mid), None)

    def trait(self, tag: str) -> Trait | None:
        return next((t for t in self.traits if normalize(t.tag) == normalize(tag)), None)

    def lora(self, file: str) -> DesignLora | None:
        return next((x for x in self.loras if x.file == file), None)

    def enabled(self, family: str = "") -> list[DesignLora]:
        return [x for x in self.loras if x.on and (not family or x.family == family)]

    def busy(self) -> bool:
        return any(i.status == "queued" for i in self.images)

    @property
    def version(self) -> int:
        return self.versions[-1].n if self.versions else 0


class DesignStore(JsonStore[Design]):
    folder, model, what = DESIGNS_DIR, Design, "design"


# ---------- changes ----------
_CONTENT = ("subject", "description", "traits", "loras", "scene", "look")


def content(d: Design) -> dict:
    return {k: v for k, v in d.model_dump().items() if k in _CONTENT}


def record(d: Design, what: str) -> None:
    """The design as it is now becomes a version, unless nothing changed."""
    now = content(d)
    if not d.versions or d.versions[-1].model_dump(include=set(_CONTENT)) != now:
        d.versions = [*d.versions, Version(n=d.version + 1, what=what, **now)]


def _same(a: _Model | None, b: dict | None) -> bool:
    return (a.model_dump() if a else None) == b


def make_change(d: Design, c: Change) -> None:
    """Make one change; ChangeError when the design is no longer as the change found it."""
    if c.kind in ("scene", "subject"):
        if c.before is not None and getattr(d, c.kind) != c.before["text"]:
            raise ChangeError(f"the {c.kind} was changed since")
        setattr(d, c.kind, c.after["text"])
        return
    trait = c.kind == "trait"
    key, items, find = ("tag", "traits", d.trait) if trait else ("file", "loras", d.lora)
    name = lambda x: x["tag"] if trait else f"LoRA {x['title'] or x['file']}"
    old = find(c.before[key]) if c.before else None
    if c.before and not _same(old, c.before):
        raise ChangeError(f"{name(c.before)} was {'changed' if old else 'removed'} since")
    new = (Trait if trait else DesignLora).model_validate(c.after) if c.after else None
    if new is not None and (there := find(getattr(new, key))) is not None and there is not old:
        raise ChangeError(f"{name(c.after)} is already in the design")
    out = list(getattr(d, items))
    if old is None:
        out.insert(len(out) if c.place is None else c.place, new)
    else:
        at = next(i for i, x in enumerate(out) if x is old)
        out[at:at + 1] = [new] if new is not None else []
        c.place = at if new is None else None
    setattr(d, items, out)


def apply(d: Design, changes: list[Change], what: str) -> list[str]:
    """Make the changes as one version; those that do not fit are left out and said why. Changes that were left out
    are marked undone."""
    refused = []
    for c in changes:
        try:
            make_change(d, c)
        except ValueError as e:  # ChangeError, or a value the models refuse
            c.undone = True
            refused.append(str(e))
    if len(refused) < len(changes):
        record(d, what)
    return refused


def _made_again(d: Design, c: Change) -> bool:
    """Whether a later message did the same: what is there now is that one's, also when it looks alike."""
    of = lambda x: {k: v for k, v in (x.before or {}).items() if k in ("tag", "file")}
    at = next((i for i, m in enumerate(d.messages) if any(x is c for x in m.changes)), len(d.messages))
    return any(not x.undone and x.kind == c.kind and x.after == c.after and (c.after is not None or of(x) == of(c))
               for m in d.messages[at + 1:] for x in m.changes)


def undo(d: Design, changes: list[Change], what: str,
         refuse: Callable[[Design, Design, Change], str] = lambda before, after, change: "") -> list[str]:
    """Take changes back, the last one first, as a new version. One whose result was changed since stays, with the
    reason: undoing never overwrites something newer. refuse: why a change may not be taken back ("": it may)."""
    refused = []
    for c in reversed(changes):
        if c.undone:
            continue
        try:
            if _made_again(d, c):
                raise ChangeError(f"{c.text()}: a later message did the same")
            trial, back = d.model_copy(deep=True), c.reverse()
            make_change(trial, back)
            if why := refuse(d, trial, back):
                raise ChangeError(f"{c.text()}: {why}")
            make_change(d, back)
            c.undone = True
        except ValueError as e:
            refused.append(str(e))
    record(d, what)
    return refused


def restore(d: Design, n: int) -> None:
    """An earlier state as a new version; the images stay as they are."""
    if (v := next((v for v in d.versions if v.n == n), None)) is None:
        raise ChangeError(f"there is no version {n}")
    for k in _CONTENT:
        setattr(d, k, getattr(v.model_copy(deep=True), k))
    if (img := d.image(d.look)) is None or img.status != "done":
        d.look = None
    record(d, f"back to version {n}")


# ---------- what the page and the chat change ----------
def trait_change(d: Design, group: str, tag: str, by: str, old: str = "") -> Change:
    """Add a tag to a group, or put it in the place of another one (old)."""
    before = d.trait(old) if old else None
    if old and before is None:
        raise ChangeError(f"{old} is not in the design")
    return Change(kind="trait", before=before.model_dump() if before else None,
                  after=Trait(group=group, tag=normalize(tag), by=by).model_dump())


def remove_trait(d: Design, tag: str) -> Change:
    if (t := d.trait(tag)) is None:
        raise ChangeError(f"{tag} is not in the design")
    return Change(kind="trait", before=t.model_dump())


def lora_change(d: Design, file: str, **fields) -> Change:
    if (x := d.lora(file)) is None:
        raise ChangeError(f"LoRA {file} is not in the design")
    return Change(kind="lora", before=x.model_dump(), after=DesignLora.model_validate(x.model_dump() | fields).model_dump())


def remove_lora(d: Design, file: str) -> Change:
    return lora_change(d, file).model_copy(update={"after": None})


def text_change(d: Design, kind: str, text: str) -> Change:
    return Change(kind=kind, before={"text": getattr(d, kind)}, after={"text": " ".join(text.split())})


# ---------- what is drawn ----------
def build_prompt(d: Design, family: str) -> tuple[str, str]:
    """(prompt, negative) of the design for a model family: booru tags, each once, the LoRAs' triggers before the traits.
    A LoRA of the other family adds nothing: what it stands for has to be a trait as well."""
    scene = split_tags(d.scene)
    alone = [] if any(is_count_tag(t) for t in scene) else ["solo"]  # the scene may bring somebody else
    traits = [t.tag for g in GROUPS for t in d.traits if t.group == g]
    lead = source_quality(d.rating) if family == "illustrious" else quality(d.rating)
    prompt = join_tags(split_tags(lead), [d.subject, *alone], [t for x in d.enabled(family) for t in trigger_tags(x.trigger)],
                       traits, scene)
    if family == "illustrious":
        return prompt, source_negative(d.rating)
    return prompt, backends.ANIMA.negative + (", child, aged down" if d.rating in ADULT_ONLY else "")


_BELOW_HIPS = re.compile(r"\b(shoes?|boots|sneakers|sandals|high heels|heels|loafers|footwear|barefoot|feet|toes|socks|kneehighs"
                         r"|ankle\w*)\b")
_BELOW_WAIST = re.compile(_BELOW_HIPS.pattern + r"|\b(skirt|miniskirt|pants|shorts|jeans|leggings|legs?|thighs?|knees?|hips?"
                          r"|thighhighs|pantyhose|legwear|garter \w+|tail)\b")


def visible(tag: str, scene: str) -> bool:
    """Whether an image of this scene can show the trait at all."""
    shown = set(split_tags(scene))
    if shown & {"portrait", "close-up", "face focus", "face"}:
        return bool(AT_HEAD.search(tag)) if classify(tag) is TagCategory.OUTFIT else in_close_up(tag)
    if "upper body" in shown:
        return not _BELOW_WAIST.search(tag)
    return not ("cowboy shot" in shown and _BELOW_HIPS.search(tag))


def not_read(traits: list[str], scene: str, tags: list[str], words: frozenset[str] | None) -> list[str]:
    """The traits the tagger did not read although it could (words: all it knows; None: nobody knows) and the scene
    shows them."""
    return [t for t in traits if words and t in words and t not in tags and visible(t, scene)] if tags else []


_FACE = re.compile(r"\b(eyes|pupils|eyelashes|eyebrows|freckles|mole|fang|fangs|teeth|heterochromia|face|eye|mouth|lips)\b")
_HAIR = re.compile(r"\b(hair|ahoge|bangs|sidelocks|braids?|ponytail|twintails|side up|(?:bob|hime|bowl|pixie|wolf) cut|undercut|bun)\b")
_ACCESSORY = re.compile(
    r"\b(hat|cap|beret|hood|ribbon|bow|belt|earrings|necklace|choker|bracelet|glasses|eyewear|headband|headphones|bag|backpack|"
    r"mask|jewelry|eyepatch|hair (ornament|flower|band|clip|tie|bobbles)|hairclip|hairband|hairpin|scarf|gloves)\b")


# Read by the tagger under a trait's words, but an action, a state or something on the picture.
_NO_TRAIT = re.compile(
    r"\b(lift|hold|pull|grab|slip|aside|tug|removed|address|inset)$|\S tan$|^(no|unworn|adjusting|covering|tying|holding|removing|between|"
    r"rolling|averting|floating|wet|bouncing|cum|playing with|hand on|hands on)\b|^upskirt$|visible through|through (hair|clothes)|\bcum\b")
# Expressions are for the shots to vary: as part of the character its LoRA would absorb them.
_EXPRESSIONS = frozenset({
    *(t.strip() for v in AXES["expression"].values() for t in v.tag.split(",")), "closed eyes", "open mouth", "closed mouth",
    "light smile", "evil smile", "seductive smile", "grin", "evil grin", "smirk", "smug", "frown", "scowl", "pout", "glaring",
    "expressionless", "serious", "crying", "tears", "happy", "annoyed", "bored", "embarrassed", "nervous", "scared", "worried",
    "disgust", "shy", "parted lips", "tongue out", "tongue", "one eye closed", "wink", "full-face blush", "light blush",
    "clenched teeth", "naughty face", "ahegao", "laughing", "shouting", "screaming", "sleepy", "tired", "determined"})


def _is_expression(tag: str) -> bool:
    return normalize(tag) in _EXPRESSIONS


def group_of(tag: str) -> str | None:
    """The group a tag the tagger read belongs to; None: no trait (a pose, an expression, the surroundings)."""
    if _NO_TRAIT.search(tag) or _is_expression(tag):
        return None
    if "armhole" in tag:
        return "outfit"
    kind = classify(tag)
    if kind is TagCategory.IDENTITY:
        return "hair" if _HAIR.search(tag) else "face" if _FACE.search(tag) else "body"
    if kind is TagCategory.OUTFIT:
        return "accessories" if _ACCESSORY.search(tag) else "outfit"
    return "style" if kind is TagCategory.STYLE else None


def differences(d: Design, img: DesignImage, words: frozenset[str] | None) -> tuple[list[str], list[tuple[str, str]]]:
    """(traits of the design that the image should show and the tagger does not see, (group, tag) of what it sees besides).
    For the user to take over: nothing follows from it by itself."""
    if img.status != "done" or img.unread:
        return [], []
    missing = [t for t in not_read(img.traits, img.scene, img.tags, words) if d.trait(t)]
    said = [set(normalize(t).split()) for t in (*(t.tag for t in d.traits), *img.traits, *split_tags(img.scene))]
    # "yellow bikini" next to the trait "gold bikini" is the same garment, unless the tagger does not see that one
    worn = {normalize(t.tag).split()[-1] for t in d.traits if t.group in ("outfit", "accessories") and t.tag not in missing}
    minor, extra = set(minor_tags(img.tags)), []
    for t in map(normalize, img.tags):
        group = group_of(t)
        if group in ("outfit", "accessories") and worn & set(t.split()):
            continue
        if group and not is_count_tag(t) and t not in minor and not any(set(t.split()) <= x for x in said):
            extra.append((group, t))
    plain = lambda t: any(set(t.split()) < set(x.split()) for _, x in extra)  # "breasts" next to "large breasts"
    return missing, [(g, t) for g, t in extra if not plain(t)]


def edits(d: Design, img: DesignImage) -> list[str]:
    """What was changed on the way from a render to this image, the first edit first; "..." for one that is deleted."""
    steps, seen = [], set()
    while img.parent and img.id not in seen:
        seen.add(img.id)
        steps.insert(0, img.instruction)
        if (before := d.image(img.parent)) is None:
            return ["...", *steps]
        img = before
    return steps


def highest(*ratings: str) -> str:
    return max(ratings, key=RATINGS.index)


# ---------- a project made from it ----------
_CATEGORY = {"body": TagCategory.IDENTITY, "face": TagCategory.IDENTITY, "hair": TagCategory.IDENTITY,
             "outfit": TagCategory.OUTFIT, "accessories": TagCategory.OUTFIT, "style": TagCategory.STYLE}


def design_bible(d: Design, trigger: str) -> CharacterBible:
    """The character of the design, as an analysis would describe it. The LoRAs and their triggers are no part of it: the
    new LoRA learns the look from the images. Expressions are listed as "other", which nothing uses."""
    of = lambda *groups: [t.tag for g in groups for t in d.traits if t.group == g and not _is_expression(t.tag)]
    return CharacterBible(trigger=trigger, subject=d.subject, description=d.description or ", ".join(of("body", "face", "hair")),
                          outfit=", ".join(of("outfit", "accessories")), style=", ".join(of("style")),
                          tags=[Tag(name=t.tag, category=TagCategory.OTHER if _is_expression(t.tag) else _CATEGORY[g]) for g in GROUPS for t in d.traits if t.group == g])
