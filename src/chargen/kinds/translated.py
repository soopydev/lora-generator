"""Projects drawn by an old LoRA on its own checkpoint (design 2026-12-13): no sheet and no references. The prompts are
booru tags for an Illustrious / SDXL model; captions, export, training and the Test grid are the usual ones."""
from __future__ import annotations

import random
import re
from collections import Counter

from ..captions import normalize_trigger
from ..concept_captions import VIEWER_HANDS, count_tags, nl_instruction as concept_nl, tag_caption as concept_caption
from ..concept_prompts import is_pov, viewer_shows
from ..concept_vocab import GENDERS
from ..coverage import plan_mismatches
from ..models import Person, Project, Shot, TagCategory
from ..plan_fit import plan_outfits
from ..rating import ADULT_ONLY, RATINGS, quality
from ..source_lora import core_tags, trigger_tags
from ..tags import GENDER_WORD, add_count, classify, gender_counts, normalize, split_tags
from ..vocab import AXES, AXIS_ORDER, FACE_FRAMINGS
from .character import CharacterKind
from .concept import ConceptKind

QUALITY = "masterpiece, best quality, amazing quality, very aesthetic"
RATING_TAG = {"safe": "general", "sensitive": "sensitive", "nsfw": "nsfw", "explicit": "explicit"}
NEGATIVE = ("worst quality, low quality, lowres, bad anatomy, bad hands, extra digits, jpeg artifacts, signature, "
            "watermark, text")
SIZE = {"full_body": (832, 1216), "cowboy_shot": (832, 1216), "upper_body": (896, 1152), "portrait": (896, 1152),
        "close_up": (1024, 1024)}
KNOWN_SHARE = 0.02  # of the most frequent tag: an angle or framing the LoRA has seen
# What a face close-up shows: hair, face and what is worn on the head, ears or neck; never what is below it.
AT_HEAD = re.compile(r"\b(hair\w*|bangs|twin ?tails?|ponytail|braids?|ahoge|head\w*|face|facial|eyes?|ears?|earrings?"
                      r"|eyepatch|eyewear|glasses|sunglasses|goggles|monocle|mask|blindfold|hat|cap|beret|beanie|hood"
                      r"|helmet|crown|tiara|veil|halo|horns?|choker|necklace|scarf|(?<!sailor )collar)\b")
_BODY = re.compile(r"\b(breasts?|pectorals|chest|cleavage|shoulders?|arms?|hands?|wrists?|fingers?|nails|claws|waist|hips?"
                   r"|belly|midriff|stomach|navel|abs|back|ass|legs?|thighs?|knees?|feet|foot|toes|hooves|paws|tails?"
                   r"|wings?)\b")
_AGE_TAGS = {"mature female", "mature male", "old woman", "old man"}  # the pool's other ages are no booru tags


def source_quality(rating: str) -> str:
    return f"{QUALITY}, {RATING_TAG[rating]}"


def source_negative(rating: str) -> str:
    return f"{NEGATIVE}, child, aged down" if rating in ADULT_ONLY else f"{NEGATIVE}, nsfw"


def join_tags(*groups: list[str]) -> str:
    """One prompt, each tag once (however it is spelled), with the parentheses ComfyUI would read as a weight
    escaped."""
    out: dict[str, str] = {}
    for t in (x.strip() for g in groups for x in g):
        if t:
            out.setdefault(normalize(t), re.sub(r"(?<!\\)([()])", r"\\\1", t))
    return ", ".join(out.values())


def _lead(p: Project) -> list[str]:
    """What makes the old LoRA draw its subject: its trigger, the extra tags, the core tags."""
    return [*trigger_tags(p.source_lora.trigger), *p.source_lora.extra, *core_tags(p)]


def _planned(p: Project, shot: Shot, axes: dict, skip: set[str] = frozenset()) -> list[str]:
    out = []
    for axis in AXIS_ORDER:
        if axis in skip or (axis == "pose" and shot.framing in FACE_FRAMINGS):
            continue
        value = axes[axis].get(getattr(shot, axis))
        if value is None and not (axis == "background" and p.kind == "concept" and p.bible.setting):
            value = AXES[axis].get(getattr(shot, axis))  # planned before the axes changed; a setting replaces it
        out += split_tags(value.tag) if value else []
    return out


def _least_used(values: list[str], used: list[str], rng: random.Random, share=lambda v: 1) -> str:
    """share: how often a value is wanted, compared with the others."""
    return min(values, key=lambda v: ((used.count(v) + 1) / share(v), rng.random()))


def next_checkpoint(p: Project, shot: Shot, rng: random.Random) -> str:
    """The chosen checkpoint the fewest other shots are planned for: no single look dominates the dataset."""
    names = p.source_lora.checkpoints
    return _least_used(names, [s.checkpoint for s in p.shots if s is not shot and not s.rejected], rng) if names else ""


def _vary(p: Project, shot: Shot, axis: str, values: list[str], share: float, rng: random.Random) -> None:
    """Give a top-up shot an alternate outfit / style while fewer than `share` of the shots have one."""
    used = [v for s in p.shots if (v := getattr(s, axis))]
    if values and len(used) + 1 <= share * len(p.shots):
        setattr(shot, axis, _least_used(values, used, rng, lambda v: p.plan_fit.factor(axis, v)))


class _Translated:
    """What both kinds share: nothing is drawn from images."""

    def panel_keys(self, p):
        return []

    def sheet_shots(self, p):
        return []

    def shot_refs(self, p, shot):
        return []

    def reframe(self, p, shot):
        return None

    def background_fix(self, p, shot, tags):
        return None

    def after_analyze(self, p):
        pass

    def fill_shot(self, p, axis, value, rng):
        rng = rng or random.Random()
        shot = super().fill_shot(p, axis, value, rng)
        shot.checkpoint = next_checkpoint(p, shot, rng)
        o = p.options
        if p.kind == "character" and o.outfit_mode == "varied" and shot.framing != "close_up":  # clothes not visible
            _vary(p, shot, "outfit", list(dict.fromkeys(plan_outfits(p))), o.alt_outfit_share, rng)
        if o.style_mode == "varied":
            _vary(p, shot, "style", o.alt_styles, o.alt_style_share, rng)
        return shot

    def mismatches(self, p, item, cand):
        return self.verdict(p, item, cand) + self._plan_notes(p, item, cand)

    def _plan_notes(self, p, shot, cand):
        """Where the image leaves its plan: the caption says what it shows, so this only costs coverage."""
        plan = {a: getattr(shot, a) for a in ("framing", "angle", "background")}
        notes = plan_mismatches(plan, cand.tags, people=2)  # the people are the verdict's
        return [x for x in notes if x.startswith("plain")] if is_pov(p) else notes

    def _without_old_trigger(self, p, shot):
        """The old trigger may be a tag the tagger knows ("female pov"): the new trigger stands for it."""
        old = {normalize(t) for t in trigger_tags(p.source_lora.trigger)} - {normalize_trigger(p.bible.trigger)}
        return shot.model_copy(update={"tagger_tags": [t for t in shot.tagger_tags if t not in old]})


class TranslatedCharacterKind(_Translated, CharacterKind):
    def shot_size(self, p, shot):
        return SIZE[shot.framing]

    def shot_prompt(self, p, shot, refs):
        if shot.prompt_override:
            return shot.prompt_override
        b = p.bible
        outfit, look = b.tags_in(TagCategory.OUTFIT), b.tags_in(TagCategory.IDENTITY)
        if shot.framing == "close_up":  # naming what is out of sight moves the camera back (a real translated run)
            outfit, look = [t for t in outfit if AT_HEAD.search(t)], [t for t in look if in_close_up(t)]
        outfit = split_tags(shot.outfit or "") or outfit
        style = split_tags(shot.style or "") or b.tags_in(TagCategory.STYLE)
        return join_tags(split_tags(source_quality(p.rating)), [b.subject, "solo"], trigger_tags(p.source_lora.trigger),
                     p.source_lora.extra, look, outfit, style, _planned(p, shot, AXES))

    def verdict(self, p, shot, cand):
        if not cand.tags:
            return []
        t = set(cand.tags)
        out = []
        look = [x for x in p.source_lora.readable if not (shot.outfit and x in p.bible.tags_in(TagCategory.OUTFIT))]
        if shot.framing == "close_up":
            worn = p.bible.tags_in(TagCategory.OUTFIT)
            look = [x for x in look if (AT_HEAD.search(x) if x in worn else in_close_up(x))]
        if shot.angle == "back" or shot.framing in FACE_FRAMINGS:  # eyes or a tail may be out of sight
            look = [x for x in look if x in t] or look
        gone = [x for x in look if x not in t]
        if len(gone) * 2 > len(look):  # the tagger misses single tags; most missing is a miss
            out.append("off-model: missing " + ", ".join(gone[:4]))
        if "no humans" in t:
            out.append("nobody in the image")
        elif (counts := gender_counts(cand.tags)) and sum(counts.values()) > 1:
            out.append("more than one person")
        elif counts and (want := GENDER_WORD.get(p.bible.subject)) in _PEOPLE and want not in counts:
            seen = next(iter(counts))
            if seen in _PEOPLE:
                out.append(f"a {_PEOPLE[seen][0]} instead of a {_PEOPLE[want][0]}")
        return out

    def tag_caption(self, p, shot):
        return super().tag_caption(*self._as_worn(p, self._without_old_trigger(p, shot)))

    def nl_instruction(self, p, shot):
        # asked for before the caption pass: the picked image's own reading, not that of one captioned earlier
        c = shot.candidate(shot.approved) if shot.approved else None
        return super().nl_instruction(*self._as_worn(p, shot.model_copy(update={"tagger_tags": c.tags}) if c and c.tags
                                                     else shot))

    def _as_worn(self, p, shot):
        """A close-up's prompt does not ask for the outfit: with varied outfits its caption names the clothes the
        tagger read, as for an alternate outfit, instead of calling them "<trigger> outfit"."""
        if shot.framing != "close_up" or shot.outfit or p.options.outfit_mode != "varied":
            return p, shot
        own = set(p.bible.tags_in(TagCategory.OUTFIT))
        worn = [t for t in shot.tagger_tags if t in own or classify(t) == TagCategory.OUTFIT]
        options = p.options.model_copy(update={"outfit_mode": "fixed"})
        return p.model_copy(update={"options": options}), shot.model_copy(update={"outfit": ", ".join(worn) or None})


class TranslatedConceptKind(_Translated, ConceptKind):
    def axes(self, p):
        """An action keeps to the angles and framings its LoRA has seen (its stored tags); untagged angles (front,
        three-quarter) always stay. A POV is framed by the LoRA."""
        axes = super().axes(p)
        if p.bible.concept_type != "action":
            return axes
        stored = p.source_lora.tags
        least = max(stored.values(), default=0) * KNOWN_SHARE
        knows = lambda v: not v.tag or (stored and all(stored.get(t, 0) >= least for t in split_tags(v.tag)))
        for axis in ("angle", "framing"):
            axes = {**axes, axis: {k: v for k, v in axes[axis].items() if knows(v)} or axes[axis]}
        if is_pov(p):  # not "full_body": no POV image would ever fill that coverage rule
            axes = {**axes, "framing": {"upper_body": AXES["framing"]["upper_body"]}}
        return axes

    def shot_size(self, p, shot):
        w, h = SIZE[shot.framing] if not is_pov(p) else SIZE["full_body"]
        return (h, w) if len(shot.cast) > 1 else (w, h)

    def shot_prompt(self, p, shot, refs):
        if shot.prompt_override:
            return shot.prompt_override
        b = p.bible
        cast = shot.cast or [Person()]
        counts = count_tags([], cast)
        shows = shot.viewer is not None and viewer_shows(p, shot)
        if shows:  # booru counts the viewer's hands as a person
            counts = add_count(counts, shot.viewer.gender)
        alone = ["solo"] if len(cast) == 1 and not shows else []
        if len(cast) == 1 and cast[0].gender == "1boy":  # old LoRAs lean to women (real Money run: half the men)
            alone.append("male focus")
        planned = _planned(p, shot, self.axes(p), {"framing"} if is_pov(p) else set())
        return join_tags(split_tags(source_quality(p.rating)), counts, alone, _lead(p), split_tags(shot.style or ""),
                     planned, [t for c in cast for t in _traits(c, len(cast))], [b.setting])

    def verdict(self, p, shot, cand):
        if not cand.tags:
            return []
        t = set(cand.tags)
        out = []
        readable = p.source_lora.readable
        if readable and not t & set(readable):
            out.append("concept missing: no " + ", ".join(readable[:4]))
        n = max(1, len(shot.cast))
        pov = is_pov(p)
        counts = gender_counts(_counted_once(cand.tags, shot.cast) if pov else cand.tags)
        if "no humans" in t:
            out.append("nobody in the image")
        elif n > 1 and "solo" in t:
            out.append("only one person")
        elif counts and not n <= (seen := sum(counts.values())) <= n + pov:
            out.append(f"{seen} {'person' if seen == 1 else 'people'} instead of {n}" + (" and the viewer" if pov else ""))
        elif pov and n == 1 and (note := _subject_note(t, shot, self._viewer_body(p, t))):
            out.append(note)
        elif counts and "other" not in counts:
            viewer = {"boy", GENDER_WORD.get(shot.viewer.gender) if shot.viewer else None} if pov else set()
            if pov and n == 1 and "male focus" in t:  # the man on screen is certain: a "1girl" is not another person
                viewer.add("girl")
            out += _gender_notes(counts, Counter(GENDER_WORD.get(c.gender) for c in shot.cast or [Person()]), viewer)
        return out

    def tag_caption(self, p, shot):
        shot = self._without_old_trigger(p, shot)
        if is_pov(p):
            shot = shot.model_copy(update={"tagger_tags": _counted_once(shot.tagger_tags, shot.cast)})
        return concept_caption(shot, p.bible, p.options)

    def _viewer_body(self, p, tags: set[str]) -> bool:
        """The woman the tagger counted may be the viewer, whose body shows (a female POV), not the person on screen."""
        words = " ".join([*tags, *map(normalize, _lead(p))])
        return "hetero" in tags or "female pov" in words

    def nl_instruction(self, p, shot):
        # no example: the model copies it (real Money run: "black sleeves" on bare hands in 33 of 60 captions)
        return concept_nl(shot, p.bible, p.options).replace(
            VIEWER_HANDS, "If the viewer's hands show, say what they do. Mention sleeves, gloves or jewelry on them "
                          "only if you see them.")


_COUNT = re.compile(r"(\d+)(girl|boy|other)s?")
_PEOPLE = {"girl": ("woman", "women"), "boy": ("man", "men")}


def in_close_up(look: str) -> bool:
    """Whether a face close-up shows this trait of a person ("hair slicked back", but no "chest tattoo")."""
    return bool(AT_HEAD.search(look)) or not _BODY.search(look)


def _counted_once(tags: list[str], cast: list[Person]) -> list[str]:
    """A POV's tags with each person counted once. The viewer's hand has no clear gender, so the tagger gives every
    reading of it (real Money run: one man and a hand were "1boy, multiple boys, 2boys, 1other")."""
    most = {}
    for t in tags:
        if m := _COUNT.fullmatch(t):
            most[m.group(2)] = max(most.get(m.group(2), 0), int(m.group(1)))
    if len(most) > 1 and not any(c.gender == "1other" for c in cast):
        most.pop("other", None)
    return [t for t in tags if not (m := _COUNT.fullmatch(t)) or most.get(m.group(2)) == int(m.group(1))]


def _subject_note(t: set[str], shot: Shot, viewer_body: bool) -> str | None:
    """A POV's one person on screen has the other gender. "1boy" may be the viewer's hand only, "male focus" is the
    person (real Money run); with a woman's body as the viewer "1girl" may be hers."""
    planned = shot.cast[0].gender if shot.cast else ""
    if planned == "1boy" and "1girl" in t and "male focus" not in t:
        if viewer_body and "1boy" in t and shot.viewer and shot.viewer.gender == "1girl":
            return None
        return "a woman, though a man was planned"
    if planned == "1girl" and "male focus" in t:
        return "a man, though a woman was planned"
    return None


def _gender_notes(seen: dict[str, int], planned: Counter, viewer: set[str | None]) -> list[str]:
    """What is wrong when the number of people is right: too few of a planned gender, else too many of one. viewer:
    what a POV's viewer may be counted as (a hand often as a boy, whoever it belongs to), or not at all."""
    for g, (one, _) in _PEOPLE.items():
        if (got := seen.get(g, 0)) < planned[g]:
            if not got:
                return [f"no {one}, though {planned[g] if planned[g] > 1 else 'one'} "
                        f"{'were' if planned[g] > 1 else 'was'} planned"]
            return [f"{got} {_PEOPLE[g][got != 1]} instead of {planned[g]}"]
    for g, names in _PEOPLE.items():
        if (got := seen.get(g, 0)) > planned[g] + (g in viewer):
            return [f"{got} {names[got != 1]} instead of {planned[g]}"]
    return []


def _traits(c: Person, people: int) -> list[str]:
    """One person's look as tags. In a group only hair colour and clothes: SDXL mixes the traits of people described
    in one prompt, and the caption is taken from the image anyway."""
    if people > 1:
        return split_tags(", ".join([c.hair_color, c.outfit]))
    return ([c.age] if c.age in _AGE_TAGS else []) + c.traits()


def probe_prompt(p: Project) -> str:
    """The probe's default prompt: a plain standing shot, so only the LoRA changes the picture."""
    shot = Shot(id="probe", framing="cowboy_shot", angle="front", pose="standing", expression="neutral",
                background="white")
    if p.kind == "concept":
        genders = GENDERS[p.bible.genders]
        slots = p.bible.cast_slots()
        shot.cast = [Person(gender=s.gender or genders[i % len(genders)]) for i, s in enumerate(slots)]
        if is_pov(p):
            shot.viewer = Person(gender=p.bible.viewer.gender or genders[-1])
        if p.bible.concept_type == "action":
            shot.pose = "action"
    from . import kind_of
    return kind_of(p).shot_prompt(p, shot, [])


_PREFIX = {normalize(t) for r in RATINGS for t in quality(r).split(",")}


def original_prompt(p: Project, text: str) -> str:
    """A Test-grid prompt in the old LoRA's words: its quality tags, and its trigger and core tags where the new
    trigger stands. A prompt without the trigger stays without."""
    trigger = normalize_trigger(p.bible.trigger)
    old = join_tags(trigger_tags(p.source_lora.trigger))
    out: dict[str, str] = {}
    for t in (x.strip() for x in text.split(",")):
        if not t or (normalize(t) in _PREFIX and not out):  # only the leading quality tags
            continue
        if trigger and t.lower() == trigger:
            new = join_tags(_lead(p)).split(", ")
        else:  # the trigger inside a longer phrase
            new = [re.sub(rf"(?<!\w){re.escape(trigger)}(?!\w)", lambda _: old, t, flags=re.I) if trigger else t]
        for x in new:
            out.setdefault(normalize(x), x)
    return ", ".join([source_quality(p.rating), *out.values()])


TRANSLATED_CHARACTER = TranslatedCharacterKind()
TRANSLATED_CONCEPT = TranslatedConceptKind()
