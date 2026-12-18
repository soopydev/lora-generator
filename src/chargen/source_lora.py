"""An old LoRA as a project's source (design 2026-12-13): what its file says about itself.

Kohya stores how often each training tag occurred (ss_tag_frequency), not which tags occurred together. It suggests a
trigger and core tags; the user confirms them, and the probe finds what the file does not say."""
from __future__ import annotations

import re
import json
from collections import Counter
from dataclasses import dataclass, field

from . import backends
from .concept_bible import _NOT_CONCEPT, _candidate
from .concept_vocab import MAX_PEOPLE, MAX_POV_PEOPLE, POV_TAGS
from .models import ProbeCell, Project, TagCategory
from .tags import classify, is_count_tag, normalize
from .workflow import patched, set_input

WEIGHT = re.compile(r"^[(\[]+(.*?)(?::[\d.]+)?[)\]]+$")  # ComfyUI's "(tag:1.2)"
# read on most pictures of anyone: no hint at what the concept is
_GENERIC = {"solo focus", "blurry", "blurry background", "depth of field", "holding", "sweat", "cleavage", "parted lips"}
CORE_SHARE = 0.5    # of the most frequent tag: a suggested core tag
POV_SHARE = 0.2     # "pov" on a fifth of the images (both trial POV LoRAs: 0.22) is a POV LoRA
COUNT_SHARE = 0.2   # count tags on fewer images say nothing: the Money LoRA has one "1boy" on 79 images
SEARCH_SHARE = 0.02
SEEN_LIMIT = 40     # "also in the training tags" chips on the bible page
_SDXL = ("stable-diffusion-xl", "sdxl")
_SDXL_NAMES = ("illustrious", "noob", "sdxl", "pony", "xl_", "xlv")


def architecture(name: str, meta: dict) -> str:
    """ "sdxl", "other" (not offered) or "" when neither the name nor the file says (offered with a warning).
    The folder and file name come first: real Anima LoRAs carry stable-diffusion-v1 / -xl in their metadata."""
    path = name.replace("\\", "/").lower()
    if path.startswith("chargen/") or backends.for_model(name) is not None:
        return "other"
    says = str(meta.get("modelspec.architecture") or meta.get("ss_base_model_version") or "").lower()
    if says:
        return "sdxl" if says.startswith(_SDXL) else "other"
    return "sdxl" if "illustrious" in path else ""


def default_checkpoints(names: list[str]) -> list[str]:
    """The checkpoints that look like SDXL anime models, for the probe's preselection."""
    return [n for n in names if any(w in n.lower() for w in _SDXL_NAMES)]


def _raw_counts(meta: dict) -> dict[str, int]:
    """The tags as the file spells them, summed over its datasets; {} for missing or odd metadata."""
    data = meta.get("ss_tag_frequency")
    if isinstance(data, str):
        try:
            data = json.loads(data)
        except ValueError:
            return {}
    out: dict[str, int] = {}
    for tags in data.values() if isinstance(data, dict) else []:
        for tag, n in tags.items() if isinstance(tags, dict) else []:
            if isinstance(n, int) and n > 0 and (t := str(tag).strip()):
                out[t] = out.get(t, 0) + n
    return out


def tag_counts(meta: dict) -> dict[str, int]:
    """How often each training tag occurred, most frequent first, spelled as the tagger does. Compare counts with
    each other only: ss_num_train_images includes repeats, and a tag may count twice per image."""
    out: dict[str, int] = {}
    for tag, n in _raw_counts(meta).items():
        if t := normalize(tag):
            out[t] = out.get(t, 0) + n
    return dict(sorted(out.items(), key=lambda x: -x[1]))


def trigger_tags(trigger: str) -> list[str]:
    """The old trigger's tags as they are spelled: it may name several. Count tags are left out: the shot's people
    decide those."""
    parts = (" ".join(t.split()) for t in trigger.split(","))
    return [t for t in parts if t and not is_count_tag(normalize(t))]


def names_something(tag: str) -> bool:
    t = normalize(tag)
    return not is_count_tag(t) and t not in _NOT_CONCEPT and classify(t) == TagCategory.OTHER


def raw_trigger(meta: dict) -> str:
    """The likely trigger, spelled as in the training captions (SDXL's tokenizer keeps underscores apart): the
    file's own trigger phrase, else its most frequent tag that is no ordinary one. Some files have a whole sample
    caption as the phrase: then its tags that most images have, or its first one that names something."""
    counts = _raw_counts(meta)
    top = max(counts.values(), default=0)
    if parts := trigger_tags(str(meta.get("modelspec.trigger_phrase") or "")):
        if len(parts) == 1:
            return parts[0]
        named = [t for t in parts if names_something(t)]
        by = {normalize(t): n for t, n in counts.items()}
        if found := [t for t in named if top and by.get(normalize(t), 0) >= top * CORE_SHARE] or named[:1]:
            return ", ".join(found)
    for tag, n in sorted(counts.items(), key=lambda x: -x[1]):
        if n < top * CORE_SHARE:
            break
        if names_something(tag):
            return tag
    return ""


def snapshot(counts: dict[str, int], limit: int = 300) -> dict[str, int]:
    """The counts a project keeps: the most frequent tags, and every one the adults-only guard looks for."""
    from .rating import BORDERLINE_TAGS, minor_tags, minor_words
    top = set(list(counts)[:limit])
    return {t: n for t, n in counts.items() if t in top or t in BORDERLINE_TAGS or minor_tags([t]) or minor_words(t)}


@dataclass(frozen=True)
class LoraInfo:
    """A LoRA on the translate page."""
    file: str
    arch: str  # "sdxl" | "" (unknown)
    trigger: str
    counts: dict[str, int] = field(repr=False, hash=False)

    @property
    def top(self) -> list[str]:
        return list(self.counts)[:8]

    @property
    def searchable(self) -> list[str]:
        """The tags the translate page's search finds it by: all but the very rare ones (they would be megabytes)."""
        least = max(self.counts.values(), default=0) * SEARCH_SHARE
        return [t for t, n in self.counts.items() if n >= least]


def read_lora(file: str, meta: dict) -> LoraInfo:
    return LoraInfo(file, architecture(file, meta), raw_trigger(meta), tag_counts(meta))


def source_workflow(template: dict, lora: str, checkpoint: str, strength: float, prompt: str, negative: str,
                    size: tuple[int, int], seed: int) -> dict:
    """sdxl_lora.json filled in. Strength 0: ComfyUI's loader passes model and text encoder on unchanged."""
    wf = patched(template)
    set_input(wf, "IN_CHECKPOINT", "ckpt_name", checkpoint)
    set_input(wf, "IN_LORA", "lora_name", lora)
    set_input(wf, "IN_LORA", "strength_model", strength)
    set_input(wf, "IN_LORA", "strength_clip", strength)
    set_input(wf, "IN_PROMPT", "text", prompt)
    set_input(wf, "IN_NEGATIVE", "text", negative)
    set_input(wf, "IN_LATENT", "width", size[0])
    set_input(wf, "IN_LATENT", "height", size[1])
    set_input(wf, "IN_SEED", "seed", seed)
    return wf


@dataclass
class Suggestion:
    core: list[str] = field(default_factory=list)   # absorbed by the new trigger
    seen: list[str] = field(default_factory=list)   # other training tags, to pick from
    extra: list[str] = field(default_factory=list)  # in every prompt, but kept in the captions (pov)
    people: int = 1
    genders: str = "both"
    pov: bool = False
    viewer: str = ""  # the viewer's gender, when a tag says it


def _people(counts: dict[str, int], top: int) -> int:
    share = lambda t: counts.get(t, 0) / top
    by = {1: share("solo"), 2: max(share("2girls"), share("2boys")), 3: max(share("3girls"), share("3boys"))}
    if share("1girl") >= CORE_SHARE and share("1boy") >= CORE_SHARE:
        by[2] = max(by[2], min(share("1girl"), share("1boy")))
    n = max(by, key=lambda k: (by[k], -k))
    return min(n, MAX_PEOPLE) if by[n] >= COUNT_SHARE else 1


def _genders(counts: dict[str, int], top: int) -> str:
    n = {w: sum(c for t, c in counts.items() if is_count_tag(t) and w in t) for w in ("girl", "boy")}
    if sum(n.values()) < top * COUNT_SHARE:  # also when there are none
        return "both"
    women = n["girl"] / sum(n.values())
    return "women" if women > 0.75 else "men" if women < 0.25 else "both"


def suggest(kind: str, counts: dict[str, int], trigger: str) -> Suggestion:
    """kind: "character", "outfit" or "action"; counts: tag_counts. A tag on at least half as many images as the
    most frequent one is suggested, unless it only describes who was in the old dataset."""
    top = max(counts.values(), default=0)
    if not top:
        return Suggestion()
    own = {normalize(t) for t in trigger_tags(trigger)}
    frequent = [t for t, n in counts.items() if n >= top * CORE_SHARE]
    if kind == "character":
        wanted = lambda t: t not in _NOT_CONCEPT and classify(t) in (TagCategory.IDENTITY, TagCategory.OUTFIT,
                                                                    TagCategory.STYLE)
    else:
        wanted = lambda t: _candidate(kind, t)
    usable = lambda t: t not in own and not is_count_tag(t)
    out = Suggestion(core=[t for t in frequent if usable(t) and wanted(t)])
    if kind == "action":
        out.pov = counts.get("pov", 0) >= top * POV_SHARE or any("pov" in t.split() for t in frequent)
    if out.pov:
        out.extra = ["pov", *(["pov hands"] if counts.get("pov hands", 0) >= top * POV_SHARE else [])]
        out.viewer = next((g for w, g in (("female pov", "1girl"), ("male pov", "1boy"))
                           if any(t == w or t.startswith(w + " ") for t in frequent)), "")
        out.core = [t for t in out.core if t not in POV_TAGS]
    if kind == "action":
        out.people = min(1 if out.pov else _people(counts, top), MAX_POV_PEOPLE if out.pov else MAX_PEOPLE)
    out.genders = _genders(counts, top)
    if out.pov and out.people == 1:
        # the second gender on a POV's images is the viewer's hands and body, not another person to plan
        n = {"1girl": counts.get("1girl", 0), "1boy": counts.get("1boy", 0)}
        if min(n.values()) >= top * COUNT_SHARE:
            subject = next((g for g in n if out.viewer and g != out.viewer), max(n, key=n.get))
            out.genders = "women" if subject == "1girl" else "men"
            out.viewer = out.viewer or ("1boy" if subject == "1girl" else "1girl")
    out.seen = [t for t in counts if usable(t) and t not in out.core and t not in out.extra][:SEEN_LIMIT]
    return out


# ---------- the probe ----------
def core_tags(p: Project) -> list[str]:
    """The tags the new trigger absorbs: what the old LoRA has to draw."""
    b = p.bible
    if b.kind == "concept":
        return list(b.tags)
    cats = [TagCategory.IDENTITY] + ([TagCategory.OUTFIT] if p.options.outfit_mode == "fixed" else [])
    return [t for c in cats for t in b.tags_in(c)]


def _half(cells: list[ProbeCell], tag: str) -> bool:
    return sum(tag in c.tags for c in cells) * 2 >= len(cells)


def _probe_tags(p: Project, shared: bool) -> list[str]:
    """Tags read on at least half of the probe's images with the LoRA, that this kind of project absorbs and does not
    have yet. shared: those also read without it (same checkpoint, prompt and seed), else those only read with it."""
    lora = p.source_lora
    cells = [c for c in lora.probe if c.status == "done" and c.tags]
    without = {c.checkpoint: set(c.tags) for c in cells if c.strength == 0}
    with_lora = [c for c in cells if c.strength > 0 and c.checkpoint in without]
    if p.kind == "concept":
        wanted = lambda t: _candidate(p.bible.concept_type, t)
        known = set(p.bible.tags)
    else:
        wanted = lambda t: t not in _NOT_CONCEPT and classify(t) in (TagCategory.IDENTITY, TagCategory.OUTFIT)
        known = {t.name for t in p.bible.tags}
    known |= {*(normalize(t) for t in trigger_tags(lora.trigger)), *lora.extra}
    least = len(with_lora) / 2
    new = Counter(t for c in with_lora for t in dict.fromkeys(c.tags) if t not in without[c.checkpoint])
    hits = new
    if shared:
        hits = Counter(t for c in with_lora for t in dict.fromkeys(c.tags) if new[t] < least)
        known |= _GENERIC | {normalize(WEIGHT.sub(r"\1", t.strip())) for c in with_lora for t in c.text.split(",")}
    return [t for t, n in hits.most_common() if n >= least and t not in known and not is_count_tag(t) and wanted(t)]


def added_tags(p: Project) -> list[str]:
    """What the LoRA draws and the checkpoint alone does not, also when its file does not say."""
    return _probe_tags(p, shared=False)


def shared_tags(p: Project) -> list[str]:
    """What both draw although the prompt has no such tag. A trigger in plain words makes the checkpoint draw the
    concept by itself ("holding_money_pov": money without the LoRA), so the concept's own tags can be here."""
    return _probe_tags(p, shared=True)


def draws_nothing_new(p: Project) -> bool:
    """The probe is read and the tagger finds nothing with the LoRA that is not there without it: a wrong trigger or
    a LoRA for another model look like this. A hint only: a change the tagger has no tag for looks the same."""
    lora = p.source_lora
    cells = [c for c in lora.probe if c.status == "done" and c.tags]
    without = {c.checkpoint: set(c.tags) for c in cells if c.strength == 0}
    with_lora = [c for c in cells if c.strength > 0 and c.checkpoint in without]
    core = set(core_tags(p))
    return bool(with_lora) and not added_tags(p) and not any((core & set(c.tags)) - without[c.checkpoint]
                                                             for c in with_lora)


def readable_tags(p: Project, strength: float, checkpoints: list[str]) -> list[str]:
    """The core tags the tagger read on at least half of the probe images with the chosen settings: the only ones a
    verdict can go by. Empty when it knows none of them."""
    cells = [c for c in p.source_lora.probe if c.status == "done" and c.tags and c.strength == strength
             and c.checkpoint in checkpoints]
    return [t for t in core_tags(p) if _half(cells, t)] if cells else []


def refresh_readable(p: Project) -> None:
    """Read again what verdicts check, after the core tags or the probe's readings changed. A probe rendered since with
    other settings does not show the chosen ones: then what was readable stays, as far as it is a core tag."""
    if (lora := p.source_lora) is not None and lora.checkpoints:
        core = core_tags(p)
        lora.readable = (readable_tags(p, lora.strength, lora.checkpoints) or [t for t in lora.readable if t in core])
