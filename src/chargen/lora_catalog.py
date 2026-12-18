"""The character designer's LoRA catalog (design 2026-12-17): one entry per Illustrious or Anima LoRA, from LoRA
Manager, the tags in the file, what the AI says it is, and the user's corrections, which always win. The LoRAs trained
in chargen are part of it."""
from __future__ import annotations

import hashlib
from functools import lru_cache
import json
import logging
import math
import os
import re
import threading
import time
from collections import Counter
from pathlib import Path
from dataclasses import dataclass, field, replace
from typing import Iterable, Literal

from pydantic import Field, field_validator

from . import backends, lora_manager
from .basalt import BasaltError, BasaltStopped
from .bible import parse_json_block
from .comfy import ComfyError, ComfyOffline, JobFailed
from .llm_prompts import SORT_LORA, sort_schema
from .lora_manager import LmLora
from .lora_tests import LoraTest, LoraTests
from .models import TagCategory, _Model
from .rating import ADULT_ONLY, minor_tags, minor_words
from .source_lora import WEIGHT, LoraInfo, names_something
from .store import _retry
from .tags import is_count_tag, normalize, split_tags

log = logging.getLogger("chargen.catalog")

CATALOG_DIR = "_loras"
FAMILIES = {"illustrious": "Illustrious", "anima": "Anima"}
# type -> role: "design" shapes the character, "image" only what a picture of them shows
TYPES = {"character": "design", "outfit": "design", "style": "design", "body": "design",
         "pose": "image", "action": "image", "background": "image"}
_BASES = {"Illustrious": "illustrious", "NoobAI": "illustrious", "SDXL 1.0": "illustrious", "Anima": "anima"}
_UNSAID = ("", "Unknown", "Other")  # LoRA Manager's words for a base model it does not know
DEFAULT_STRENGTH = 0.8
MIN_STRENGTH, MAX_STRENGTH = -10.0, 10.0  # sliders go far above 1 and below 0: "usable weight from -3 to 3+", "0-6"
MAX_MORE = 15
MAX_SUMMARY = 120
SORT_KEY = "designer:loras"  # the queue page groups the catalog's jobs by it; no project can have this name
ASK_AGAIN = 15.0  # seconds: while ComfyUI is down every look costs seconds, and pages ask all the time
STOP_AFTER = 2  # failed questions in a row: the AI is missing, not the LoRA odd
_EXPLICIT = {"sex", "nude", "completely nude", "nipples", "pussy", "penis", "anus", "cum", "vaginal", "fellatio", "nsfw",
             "explicit", "uncensored", "censored", "mosaic censoring", "bar censor", "handjob", "paizuri", "footjob", "oral",
             "irrumatio", "cunnilingus", "anilingus", "anal", "sex from behind", "testicles", "erection", "futanari",
             "masturbation", "bottomless", "topless", "cum in pussy", "cum in mouth", "cum on body", "ejaculation", "areolae",
             "spread pussy", "group sex", "sex toy", "dildo", "vibrator", "bdsm", "hentai"}
EXPLICIT_SHARE = 0.1  # of the most frequent training tag
_NETWORK = re.compile(r"<(?:lora|lyco)[^>]*>", re.IGNORECASE)


class CatalogError(RuntimeError):
    pass


# ---------- what is stored ----------
class Sorted(_Model):
    """What the AI says the LoRA is."""
    type: Literal[tuple(TYPES)]
    summary: str = ""


class Correction(_Model):
    """What the user changed; None: as derived."""
    type: Literal[tuple(TYPES)] | None = None
    family: Literal[tuple(FAMILIES)] | None = None
    summary: str | None = None
    trigger: str | None = None
    strength: float | None = Field(None, ge=MIN_STRENGTH, le=MAX_STRENGTH)
    hidden: bool = False

    @field_validator("summary", "trigger")
    @classmethod
    def _one_line(cls, text: str | None) -> str | None:
        return " ".join((text or "").split()) or None


class Saved(_Model):
    ai: Sorted | None = None
    sort_error: str | None = None
    user: Correction = Field(default_factory=Correction)


# ---------- entries ----------
@dataclass(frozen=True)
class Own:
    """A LoRA trained in chargen: the project's chosen epoch."""
    project: str
    type: str
    trigger: str
    strength: float
    adult: bool
    tags: tuple[str, ...]
    image: str = ""
    version: str = ""  # the training run and epoch
    people: tuple[str, ...] = ()  # count tags: who it shows


@dataclass(frozen=True)
class Entry:
    id: str
    file: str            # ComfyUI's name; "project:<name>" for an own LoRA (its file is linked when it renders)
    family: str          # "" when unknown: never offered, until the user sets it
    title: str
    type: str            # "" until sorted
    summary: str
    trigger: str
    more_tags: tuple[str, ...]  # what else the trained words name: often the character's looks
    strength: float
    adult: bool
    counts: dict[str, int] = field(repr=False, hash=False)  # training tags
    manager: LmLora | None = field(default=None, repr=False)
    project: str | None = None
    image: str = ""      # an own LoRA's picture (URL)
    hidden: bool = False
    sorted_by: str = ""  # who said the type: "user", "ai", "own", or ""
    has_ai: bool = False
    coded: tuple[str, ...] = ()   # minor-coded words in its tags and texts
    grown: bool = False  # adult, or nobody knows: LoRA Manager has no data of it
    sort_error: str | None = None
    correction: Correction = field(default_factory=Correction, repr=False, hash=False)
    test: LoraTest | None = field(default=None, repr=False, hash=False)
    shows: tuple[str, ...] = field(default=(), repr=False, hash=False)  # see _shown
    version: str = ""  # an own LoRA's training run and epoch
    people: tuple[str, ...] = ()  # an own LoRA's count tags

    @property
    def tested(self) -> bool:
        return self.test is not None and self.test.image is not None

    @property
    def test_kind(self) -> str:
        return "background" if self.type == "background" else self.role or "design"

    @property
    def test_strength(self) -> float:
        """A slider's test is at the top of the strengths its description names, unless the user said one."""
        said = self.correction.strength is not None or (self.manager is not None and self.manager.strength)
        if not said and (r := self.strengths) and (r[0] < 0 or r[1] > 1.5):
            return round(r[1], 2)
        return round(self.strength, 2) or DEFAULT_STRENGTH

    @property
    def setup(self) -> tuple:
        return self.trigger, self.test_strength, self.version, self.test_kind, self.grown

    @property
    def outdated(self) -> bool:
        """Its test was made with other settings, another training, another type, or before it was known as adult."""
        t = self.test
        return self.tested and (t.trigger, t.strength, t.version, t.kind, t.adult) != self.setup

    @property
    def minors(self) -> tuple[str, ...]:
        """Why a LoRA that is or may be adult is never offered."""
        return self.coded if self.grown else ()

    @property
    def role(self) -> str:
        return TYPES.get(self.type, "")

    @property
    def strengths(self) -> tuple[float, float] | None:
        """The strengths its description names."""
        return strength_range(self.manager.description) if self.manager else None

    @property
    def favorite(self) -> bool:
        return self.manager is not None and self.manager.favorite


_NUM = r"[+-]?\d+(?:\.\d+)?"
_RANGE = re.compile(rf"(?:weights?|strengths?|loras? (?:at|from))\b[^.\d+-]{{0,30}}({_NUM})\s*(?:to|and|until|~|–|—|-|/)\s*({_NUM})", re.IGNORECASE)


def strength_range(text: str) -> tuple[float, float] | None:
    """The strengths a description names: "usable weight: from -3 to 3+", "strength 0.6-0.8"."""
    for m in _RANGE.finditer(text):
        low, high = float(m[1]), float(m[2])
        if re.search(r"\band\b", m[0], re.IGNORECASE) and "between" not in m[0].lower():
            continue  # "weight 0.8 and 2 steps"
        if MIN_STRENGTH <= low < high <= MAX_STRENGTH:
            return low, high
    return None


def entry_id(file: str) -> str:
    return hashlib.blake2b(file.replace("\\", "/").encode(), digest_size=6).hexdigest()


def _stem(file: str) -> str:
    return file.replace("\\", "/").rsplit("/", 1)[-1].removesuffix(".safetensors")


def _family(info: LoraInfo, lm: LmLora | None) -> str | None:
    """None: made for another model."""
    if info.file.replace("\\", "/").startswith("chargen/"):  # the epochs of the projects: see Own
        return None
    if lm is not None and lm.base_model not in _UNSAID:
        return _BASES.get(lm.base_model)
    if (b := backends.for_model(info.file)) is not None:
        return "anima" if b is backends.ANIMA else None
    return {"sdxl": "illustrious", "": ""}.get(info.arch)


def _triggers(words: Iterable[str], fallback: str) -> tuple[str, tuple[str, ...]]:
    """(trigger, the other tags) from Civitai's trained words. An entry is often a whole caption: its first tag that names
    something is the trigger. The rest describes the pictures ("sitting") and must not get into every prompt."""
    first = None
    for line in words:
        tags = [" ".join(WEIGHT.sub(r"\1", t.strip()).split()) for t in _NETWORK.sub("", line).split(",")]
        tags = list(dict.fromkeys(t for t in tags if t and not is_count_tag(normalize(t))))
        if named := next((t for t in tags if names_something(t)), None):
            return named, tuple(normalize(t) for t in tags if t != named)[:MAX_MORE]
        first = first or tags
    if first:
        return first[0], tuple(normalize(t) for t in first[1:])[:MAX_MORE]
    return fallback, ()


def _explicit(counts: dict[str, int]) -> bool:
    top = max(counts.values(), default=0)
    return any(counts.get(t, 0) >= top * EXPLICIT_SHARE for t in _EXPLICIT & counts.keys())


def _minors(tags: Iterable[str], *texts: str) -> tuple[str, ...]:
    """Minor-coded words in what a LoRA was trained on or is described with."""
    return tuple(dict.fromkeys([*minor_tags(tags), *minor_words(", ".join(texts))]))


def _entry(info: LoraInfo, family: str, lm: LmLora | None, saved: Saved) -> Entry:
    user, ai = saved.user, saved.ai
    adult = (lm is not None and lm.adult) or _explicit(info.counts)
    trigger, more = _triggers(lm.words if lm else (), info.trigger)
    trigger, summary = user.trigger or trigger, user.summary or (ai.summary if ai else "")
    strength = user.strength if user.strength is not None else (lm.strength if lm and lm.strength else DEFAULT_STRENGTH)
    coded = _minors(info.counts, info.file, info.trigger, trigger, summary, *(lm.minors if lm else ()))
    return Entry(
        id=entry_id(info.file), file=info.file, family=user.family or family, title=(lm.title if lm else "") or _stem(info.file),
        type=user.type or (ai.type if ai else ""), summary=summary, trigger=trigger, more_tags=more, strength=min(max(strength, MIN_STRENGTH), MAX_STRENGTH),
        adult=adult, grown=adult or lm is None, coded=coded, counts=info.counts, manager=lm, hidden=user.hidden,
        sorted_by="user" if user.type else "ai" if ai else "", has_ai=ai is not None, sort_error=saved.sort_error,
        correction=user)


def often(counts: dict[str, int], share: float = 0.3) -> dict[str, float]:
    """The training tags that many of its images have, with their share of the most frequent one."""
    top = max(counts.values(), default=0)
    return {t: n / top for t, n in counts.items() if n >= share * top} if top else {}


def common_tags(infos: dict[str, LoraInfo]) -> Counter:
    """In how many LoRAs each tag is frequent: such a tag says little about one of them."""
    return Counter(t for info in infos.values() for t in often(info.counts))


def _shown(e: Entry, common: Counter, n: int) -> tuple[str, ...]:
    """What a test image shows besides that the LoRA was trained on, best first: of the tagger's differences those many of
    its training images have, or its trained words name. Others can be chance, and so can what most LoRAs have."""
    if not e.tested or e.outdated:
        return ()
    learned = often(e.counts) | {t: 1.0 for t in e.more_tags}
    found = [t for t in e.test.added if t in learned and not minor_tags([t]) and common[t] <= max(3, 0.2 * n)]
    return tuple(sorted(found, key=lambda t: -learned[t] / (1 + common[t])))


def build(infos: dict[str, LoraInfo], known: dict[str, LmLora], saved: dict[str, Saved], own: list[Own],
          tests: dict[str, LoraTest] | None = None, common: Counter | None = None) -> list[Entry]:
    """Every LoRA of the two families, the hidden ones too; own ones first. known: LoRA Manager's data by file."""
    out = [Entry(id=entry_id(file := f"project:{o.project}"), file=file, family="anima", title=o.project, type=o.type,
                 summary=f"Trained in chargen ({o.type}).", trigger=o.trigger, more_tags=o.tags, strength=o.strength,
                 adult=o.adult, grown=o.adult, coded=_minors(o.tags, o.project, o.trigger), counts={}, project=o.project,
                 image=o.image, sorted_by="own", version=o.version, people=o.people) for o in own]
    for file, info in infos.items():
        lm = known.get(file)
        family = _family(info, lm)
        if family is not None and not (lm and lm.excluded):
            out.append(_entry(info, family, lm, saved.get(file) or Saved()))
    if not tests:
        return out
    out = [replace(e, test=tests[e.file]) if e.file in tests else e for e in out]
    common = common_tags(infos) if common is None else common
    n = sum(bool(info.counts) for info in infos.values())
    return [replace(e, shows=_shown(e, common, n)) if e.tested else e for e in out]


def offered(e: Entry) -> bool:
    """The chat may use it."""
    return bool(e.family) and not e.hidden and not e.minors


def sort_question(e: Entry) -> str:
    lm = e.manager
    top = sorted(e.counts, key=lambda t: -e.counts[t])[:20]
    facts = [("Title", e.title), ("File", _stem(e.file)), ("Trigger words", "; ".join(lm.words)[:400] if lm else e.trigger),
             ("Labels", ", ".join(lm.tags) if lm else ""), ("Most frequent training tags", ", ".join(top)),
             ("Description", lm.description[:300] if lm else "")]
    return "\n".join(f"{k}: {v}" for k, v in facts if v) + "\n\nSort this LoRA. Answer with JSON."


# ---------- search ----------
_WORD = re.compile(r"\w+")


@lru_cache(maxsize=100_000)  # the same tags come up in every search and in many LoRAs
def _words(text: str) -> tuple[str, ...]:
    """Lower-case words without a plural ending, so that "dresses" finds "dress"."""
    out = []
    for w in _WORD.findall(normalize(text)):
        if len(w) > 4 and w.endswith(("sses", "shes", "ches", "xes")):
            w = w[:-2]
        elif len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
        out.append(w)
    return tuple(out)


def _fields(e: Entry, share: float = 0.02) -> list[tuple[float, list[str]]]:
    """(weight, words) of everything an entry can be found by. share: how frequent a training tag has to be, of the most
    frequent one."""
    least = max(e.counts.values(), default=0) * share
    lm = e.manager
    return [(4, _words(e.title)), (4, _words(e.trigger)), (3, _words(e.summary)), (3, _words(_stem(e.file))),
            (2, _words(", ".join((*e.more_tags, *(lm.tags if lm else ()), e.type)))),
            (3, _words(", ".join(e.shows))), (1, [w for t, n in e.counts.items() if n >= least for w in _words(t)])]


def matches(e: Entry, text: str) -> bool:
    """The catalog page's search: every word is somewhere in the entry, or in many of its training images."""
    if not (wanted := _words(text)):
        return True
    have = {w for _, words in _fields(e, 0.3) for w in words}
    return all(any(h.startswith(w) for h in have) for w in wanted)


def _has(phrase: tuple[str, ...], words: tuple[str, ...]) -> bool:
    n = len(phrase)
    return any(words[i:i + n] == phrase for i in range(len(words) - n + 1))


def search(entries: list[Entry], terms: Iterable[str], types: Iterable[str] = (), family: str = "",
           limit: int = 15) -> list[Entry]:
    """The entries that fit the terms, best first. A word counts by where it stands and by how few entries have it: a
    training tag that all have says nothing. Entries of the wanted types count three times: they come first among similar
    ones, but a weak one does not hide an entry with that very name."""
    shelf = [(e, _fields(e)) for e in entries if offered(e)]
    have = Counter(w for _, fields in shelf for w in {w for _, words in fields for w in words})
    wanted, types = [p for t in terms if (p := _words(t))], set(types)
    found = []
    for e, fields in shelf:
        if family and e.family != family:
            continue
        score = 0.0
        for phrase in wanted:
            parts = {}
            for w in phrase:
                if weight := max((weight for weight, words in fields if w in words), default=0):
                    parts[w] = max(weight * math.log(len(shelf) / have[w]), 0.1 if weight >= 3 else 0)  # its name always counts
            whole = len(phrase) > 1 and any(_has(phrase, words) for _, words in fields)
            score += sum(parts.values()) * (2 if whole else 1)
        if score > 0:
            found.append((score * (3 if e.type in types else 1), e.favorite, e))
    found.sort(key=lambda x: (-x[0], not x[1]))
    return [e for _, _, e in found[:limit]]


def own_people(b) -> tuple[str, ...]:
    """Who a project's LoRA shows, as count tags: the character, or a concept's people."""
    if b.kind != "concept":
        return (b.subject,)
    n = b.people
    if b.genders == "women":
        return ("1girl",) if n == 1 else (f"{n}girls",)
    if b.genders == "men":
        return ("1boy",) if n == 1 else (f"{n}boys",)
    return ("1girl",) if n == 1 else ("1girl", "1boy") if n == 2 else ("2girls", "1boy")


# ---------- the catalog of a running chargen ----------
class Catalog:
    def __init__(self, pipeline):
        self.pipeline = pipeline
        self.root = pipeline.store.root / CATALOG_DIR
        self.tests = LoraTests(self.root)
        self._lock = threading.RLock()  # the file; held for moments only
        self._reading = threading.Lock()  # the sources: one thread reads them, the others use the last result
        self._read: tuple[dict[str, LoraInfo], dict[str, LmLora]] | None = None
        self.folders: list[str] = []  # ComfyUI's LoRA folders, for the previews
        self.problem: str | None = None  # why ComfyUI's LoRAs are missing or may be outdated
        self._down = -ASK_AGAIN  # when ComfyUI last did not answer
        self._common: tuple | None = None  # (the infos it was counted from, common_tags)

    @property
    def manager(self) -> bool:
        """LoRA Manager's data is part of the entries."""
        return self._read is not None and bool(self._read[1])

    @property
    def down(self) -> bool:
        """ComfyUI did not answer a moment ago."""
        return time.monotonic() - self._down < ASK_AGAIN

    @property
    def unknown(self) -> str | None:
        """Why nothing is known about ComfyUI's LoRAs: they are not gone."""
        return self.problem if self._read is None else None

    def why_missing(self, file: str) -> str:
        """Why a LoRA is no entry (any more)."""
        lm = self._read and self._read[1].get(file)
        if lm and lm.excluded:
            return "it is excluded in LoRA Manager"
        return "its project has no LoRA to use" if file.startswith("project:") else "it is not in ComfyUI any more"

    @property
    def _file(self):
        return self.root / "catalog.json"

    def _saved(self) -> dict[str, Saved]:
        with self._lock:
            if not self._file.exists():
                return {}
            text = _retry(lambda: self._file.read_text(encoding="utf-8"))
        try:
            return {file: Saved.model_validate(s) for file, s in json.loads(text)["loras"].items()}
        except (ValueError, KeyError, TypeError, AttributeError) as e:
            raise CatalogError(f"the catalog file {self._file} is damaged: repair it, or delete it to start again (your "
                               "corrections are in it)") from e

    def _change(self, file: str, **fields) -> None:
        with self._lock:
            saved = self._saved()
            entry = saved.setdefault(file, Saved())
            for k, v in fields.items():
                setattr(entry, k, v)
            self.root.mkdir(parents=True, exist_ok=True)
            tmp = self._file.with_suffix(".json.tmp")
            data = {f: s.model_dump(exclude_defaults=True) for f, s in saved.items()}
            tmp.write_text(json.dumps({"loras": data}, indent=1, ensure_ascii=False), encoding="utf-8")
            _retry(lambda: os.replace(tmp, self._file))

    def _files(self, fresh: bool, wait: bool = False) -> tuple[dict[str, LoraInfo], dict[str, LmLora]]:
        """ComfyUI's LoRA files and what LoRA Manager says, as last read: reading them takes a moment."""
        before = self._read
        if before is not None and not fresh:
            return before
        if not self._reading.acquire(blocking=before is None or wait):
            return before  # another thread is at it
        try:
            if not fresh and (self._read is not None or self.down):
                return self._read or ({}, {})  # read, or found to be down, while this thread waited
            before = self._read
            self._look(before)
        finally:
            self._reading.release()
        return self._read or ({}, {})

    def _look(self, before) -> None:
        try:
            infos = self.pipeline.lora_infos()
            self.folders = list(self.pipeline.comfy.folder_paths().get("loras", []))
            self._read = infos, lora_manager.read(self.folders, list(infos), before and before[1])
            self.problem, self._down = None, -ASK_AGAIN
        except (ComfyError, ValueError) as e:
            if isinstance(e, JobFailed) and str(e) == "cancelled":  # a job was stopped: says nothing about the library
                return
            self.problem = str(e)
            if isinstance(e, ComfyOffline):
                self._down = time.monotonic()

    def _own(self) -> list[Own]:
        store, out = self.pipeline.store, []
        for name in store.names():
            try:
                p = store.load(name)
                if p.lora is None or p.lora.backend != "anima" or self.pipeline.chosen_lora(name, p)[1] is not None:
                    continue
            except (OSError, ValueError):  # an unreadable project must not take the catalog down
                continue
            concept = p.kind == "concept"
            tags = p.bible.tags if concept else [t for c in (TagCategory.IDENTITY, TagCategory.OUTFIT) for t in p.bible.tags_in(c)]
            image = next((rel for rel in (*p.inputs(), *(s.approved_path() for s in p.shots if not s.rejected)) if rel), "")
            b = p.bible
            out.append(Own(project=p.name, type=b.concept_type if concept else "character", trigger=p.lora.trigger,
                           strength=p.lora.strength, adult=bool({p.rating, p.lora.rating} & ADULT_ONLY), tags=tuple(tags),
                           image=f"/files/{p.name}/{image}" if image else "", version=f"{p.lora.run_id}/{p.lora.epoch}",
                           people=own_people(b)))
        return out

    def entries(self, fresh: bool = False, wait: bool = False) -> list[Entry]:
        """fresh: look again for new files and changes in LoRA Manager; wait: even if another thread is looking, whose
        answer may be older than the question."""
        infos, known = self._files(fresh, wait)
        if (kept := self._common) is None or kept[0] is not infos:
            kept = self._common = infos, common_tags(infos)
        out = build(infos, known, self._saved(), self._own(), self.tests.saved().tests, kept[1])
        if spoilt := [e.file for e in out if e.tested and e.adult and e.test.minor]:  # known as adult only since
            self.tests.forget(spoilt, "it is or may be adult, and its test image read as a minor: it was deleted. Test it again")
            out = build(infos, known, self._saved(), self._own(), self.tests.saved().tests, kept[1])
        return out

    def get(self, eid: str) -> Entry | None:
        return next((e for e in self.entries() if e.id == eid), None)

    def preview(self, eid: str) -> str | None:
        """The path of an entry's preview, from the last read: a page asks for dozens at once."""
        return next((x.preview for f, x in self._files(False)[1].items() if x.preview and entry_id(f) == eid), None)

    def search(self, terms: Iterable[str], types: Iterable[str] = (), family: str = "", limit: int = 15) -> list[Entry]:
        return search(self.entries(), terms, types, family, limit)

    def correct(self, eid: str, correction: Correction) -> None:
        """Replace the user's corrections of an entry; KeyError when it is gone or the project's own."""
        e = self.get(eid)
        if e is None or e.project:
            raise KeyError(eid)
        self._change(e.file, user=correction)

    # ---------- test images ----------
    @staticmethod
    def to_test(e: Entry) -> bool:
        return offered(e) and (not e.tested or e.outdated)

    def prune_tests(self) -> None:
        """Forget the tests of LoRAs that are gone: files ComfyUI does not list any more, deleted projects. Only after
        ComfyUI's list was read."""
        if self.problem or not (self._read and self._read[0]) or not all(Path(f).is_dir() for f in self.folders):
            return  # a folder that is away for a moment (a drive) takes its LoRAs with it
        projects = {n.casefold() for n in self.pipeline.store.names()}
        gone = [f for f in self.tests.saved().tests
                if (f.removeprefix("project:").casefold() not in projects if f.startswith("project:") else f not in self._read[0])]
        if gone:
            self.tests.forget(gone)

    # ---------- sorting by the AI ----------
    def unsorted(self) -> list[Entry]:
        """Those that failed before come last, so that they never keep others waiting."""
        return sorted((e for e in self.entries() if self.to_sort(e)), key=lambda e: e.sort_error is not None)

    @staticmethod
    def to_sort(e: Entry) -> bool:
        done = e.has_ai or (e.correction.type and e.correction.summary)
        return offered(e) and e.project is None and not done

    def sort(self, key: str, ids: list[str]) -> None:
        """Worker job for a few entries (key: SORT_KEY). Each answer is saved at once, so a stop loses nothing; an
        unusable one is noted and asked for again the next time."""
        failed = 0
        for eid in ids:
            e = self.get(eid)  # it may have been sorted, hidden or removed since
            if e is None or not self.to_sort(e):
                continue
            self.pipeline._llm_turn()
            try:
                text = self.pipeline.llm.ask(sort_question(e), max_tokens=150, system=SORT_LORA, schema=sort_schema(list(TYPES)))
                failed = 0
            except BasaltStopped:
                raise
            except BasaltError as err:
                self._change(e.file, sort_error=f"the AI did not answer: {err}"[:300])
                if (failed := failed + 1) >= STOP_AFTER:
                    raise
                continue
            said = parse_json_block(text)
            try:
                summary = " ".join(str(said.get("summary") or "").split())
                if len(summary) > MAX_SUMMARY:
                    summary = summary[:MAX_SUMMARY].rsplit(" ", 1)[0]
                self._change(e.file, ai=Sorted(type=said.get("type"), summary=summary), sort_error=None)
            except ValueError:
                self._change(e.file, sort_error="the AI gave no usable answer")
