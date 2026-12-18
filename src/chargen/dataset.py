"""Dataset management (design 2026-12-09): what approved images show, the threshold meter, top-up gaps."""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Callable

from PIL import Image, ImageOps

from .concept_vocab import MAX_REFERENCES
from .export import dataset_items
from .models import Project, Shot
from .plan_fit import plan_axes
from .shotlist import choose
from .tags import split_tags
from .vocab import AXES, AXIS_ORDER, UNKNOWN

PLAIN = {"simple background", "white background", "grey background"}
SCENE = {"indoors", "outdoors", "scenery"}
# What the WD tagger reads reliably off an image (coverage.plan_mismatches checks the same tags).
FEATURES = {
    "back view": lambda t: "from behind" in t,
    "side view": lambda t: bool(t & {"from side", "profile"}),
    "full body": lambda t: "full body" in t,
    "face close-up": lambda t: bool(t & {"close-up", "portrait"}),
    "scene background": lambda t: bool(t & SCENE) and not t & PLAIN,
}


def item_tags(s: Shot) -> set[str]:
    """What an approved item shows: the tagger's reading of its image, else (a sheet panel, a hand upload) the
    tags of its plan."""
    c = s.candidate(s.approved) if s.approved else None
    if c is not None and c.tags:
        return set(c.tags)
    if s.tagger_tags:
        return set(s.tagger_tags)
    return {t for a in ("framing", "angle", "background") if (v := AXES[a].get(getattr(s, a)))
            for t in split_tags(v.tag)}


def read_axes(tags: list[str]) -> dict[str, str]:
    """An imported image's shot axes, read back from its tags: per axis the value whose tags all appear, the one
    with the most tags winning (white background beats plain colour), a real expression beating "neutral" (the
    tagger adds "closed mouth" to smiles and frowns too); UNKNOWN where none fits."""
    t = set(tags)
    out = {}
    for axis in AXIS_ORDER:
        hits = [k for k, v in AXES[axis].items() if v.tag and set(split_tags(v.tag)) <= t]
        out[axis] = max(hits, key=lambda k: (len(split_tags(AXES[axis][k].tag)), k != "neutral"), default=UNKNOWN)
    return out


def shared_tags(lists: list[list[str]]) -> list[str]:
    """Tags found in most images (a strict majority), in first-seen order: the imported set's common look."""
    if not lists:
        return []
    need = len(lists) // 2 + 1
    counts: dict[str, int] = {}
    for tags in lists:
        for t in dict.fromkeys(tags):
            counts[t] = counts.get(t, 0) + 1
    return [t for t, n in counts.items() if n >= need]


DEFAULT_MIN = {"character": 30, "concept": 40, "style": 50}
DEFAULT_RULES = {
    "character": {"back view": 3, "side view": 3, "full body": 5, "face close-up": 3, "scene background": 5},
    "concept": {"back view": 3, "full body": 5, "scene background": 5},
    "style": {},
}


@dataclass(frozen=True)
class Rule:
    name: str  # a FEATURES key
    have: int
    need: int
    plannable: bool = True  # False: the kind has no shot that shows it (an action's face close-up, a POV's back
    # view): shown, but it never blocks the meter and a top-up plans nothing for it


@dataclass(frozen=True)
class Meter:
    count: int  # approved, not rejected dataset items
    need: int
    rules: list[Rule]

    @property
    def full(self) -> bool:
        return self.count >= self.need and all(r.have >= r.need or not r.plannable for r in self.rules)


def target_of(p: Project) -> tuple[int, dict[str, int]]:
    """(minimum images, coverage rules): the project's own, else its kind's defaults."""
    t = p.options.target
    return (t.min_images if t.min_images is not None else DEFAULT_MIN[p.kind],
            dict(t.rules if t.rules is not None else DEFAULT_RULES[p.kind]))  # a copy: callers may change it


def meter(p: Project, kind=None) -> Meter:
    """kind: the project's (kinds.kind_of) unless given; it decides which rules a top-up can plan."""
    if kind is None:
        from .kinds import kind_of  # local: the kinds import modules that import this one
        kind = kind_of(p)
    axes = plan_axes(p, kind.axes(p))
    need, rules = target_of(p)
    seen = [item_tags(s) for s in dataset_items(p)]
    return Meter(len(seen), need, [Rule(n, sum(1 for t in seen if FEATURES[n](t)), k,
                                        bool(_values(axes, *FEATURE_PLAN[n]))) for n, k in rules.items()])


MAX_ROUNDS = 3   # top-ups in a row that did not fill the dataset before the page asks the user to look first
OVERPLAN = 1.5   # review rejects some generated shots
# The plan values that ask for a feature (those the kind's axes have); None: every value of the axis that shows it
# (every scene background).
FEATURE_PLAN = {"back view": ("angle", ("back",)), "side view": ("angle", ("side",)),
                "full body": ("framing", ("full_body",)), "face close-up": ("framing", ("close_up", "portrait")),
                "scene background": ("background", None)}

Entry = tuple[str | None, list[str]]  # (axis, values to choose from) or (None, []) for a free shot


def pending(p: Project) -> list[Shot]:
    """Generated shots still waiting for review: planned, not rejected, nothing approved, not failed through (a
    shot whose every candidate failed will not be reviewed)."""
    return [s for s in p.shots if not s.imported and s.panel is None and not s.rejected and not s.approved_path()
            and not (s.candidates and all(c.status == "failed" for c in s.candidates))]


def _values(axes: dict, axis: str, values: tuple[str, ...] | None) -> list[str]:
    """The kind's values of `axis` that show a feature; [] when the kind cannot plan it."""
    if axis not in axes:
        return []
    if values is not None:
        return [v for v in values if v in axes[axis]]
    return [k for k, v in axes[axis].items() if not set(split_tags(v.tag)) & PLAIN]


def gap(p: Project, kind) -> list[Entry]:
    """What a top-up plans, one entry per shot: coverage misses first, then free shots up to the missing count;
    shots still pending review are subtracted (a matching miss first, else a free shot); then each kind of entry
    x OVERPLAN (a rejected back view is replaced by a back view). Rules the kind cannot plan add nothing."""
    m = meter(p, kind)
    axes = plan_axes(p, kind.axes(p))
    entries: list[Entry] = []
    for r in m.rules:
        if r.plannable:
            axis, values = FEATURE_PLAN[r.name]
            entries += [(axis, _values(axes, axis, values))] * max(0, r.need - r.have)
    entries += [(None, [])] * max(0, m.need - m.count - len(entries))
    for s in pending(p):
        i = next((i for i, (a, vs) in enumerate(entries) if a and getattr(s, a) in vs), None)
        if i is None:
            i = next((i for i, (a, _) in enumerate(entries) if a is None), None)
        if i is not None:
            entries.pop(i)
    groups: dict[tuple, int] = {}  # per kind of entry, in first-seen order: coverage misses before free shots
    for a, vs in entries:
        groups[(a, tuple(vs))] = groups.get((a, tuple(vs)), 0) + 1
    return [(a, list(vs)) for (a, vs), n in groups.items() for _ in range(math.ceil(n * OVERPLAN))]


def plan_topup(p: Project, kind, rng: random.Random) -> list[Shot]:
    """Append the gap's shots to p (the kind's fill-in shots, as the review page's "fill" adds them)."""
    return [kind.fill_shot(p, axis, choose(p, axis, values, rng), rng) if axis else kind.fill_shot(p, None, None, rng)
            for axis, values in gap(p, kind)]


def reference_limit(p: Project) -> int:
    """References a top-up passes along: a character's edits take a pose guide + 3 (the shot graph has 4 slots)."""
    return 3 if p.kind == "character" else MAX_REFERENCES


def pick_references(p: Project) -> list[str]:
    """Pre-selected references: a full-body front view first (full body, neither back nor side: a front view has no
    tag of its own), then a full-body back view, the other full-body images, then anything."""
    items = [s for s in p.shots if s.imported and not s.rejected]
    tags = {s.id: item_tags(s) for s in items}
    full = [s.id for s in items if "full body" in tags[s.id]]
    front = [i for i in full if not tags[i] & {"from behind", "from side", "profile"}]
    back = [i for i in full if "from behind" in tags[i]]
    order = dict.fromkeys([*front[:1], *back[:1], *front[1:], *full, *(s.id for s in items)])
    return list(order)[: reference_limit(p)]


def set_references(p: Project, ids: list[str]) -> None:
    """The imported images (item ids) a top-up's edits copy from, in order. They become the project's inputs, so
    Ref(source=i), the bible analysis and a concept's panels use them unchanged."""
    items = {s.id: s for s in p.shots if s.imported}
    if not ids:
        raise ValueError("choose at least one reference image")
    if len(ids) > (limit := reference_limit(p)):
        raise ValueError(f"choose at most {limit} reference images")
    if len(set(ids)) != len(ids):
        raise ValueError("choose each reference image once")
    if bad := [i for i in ids if i not in items]:
        raise ValueError(f"{bad[0]} is not an imported image")
    p.input_images = [items[i].approved_path() for i in ids]
    p.input_sizes = []  # concept code treats a missing size as unknown


def reference_views(p: Project) -> list[str]:
    """Per reference: "back", "side" or "" (front-ish, or unread), from its imported item's tags."""
    by_path = {s.approved_path(): s for s in p.shots if s.imported}
    out = []
    for rel in p.input_images:
        t = item_tags(by_path[rel]) if rel in by_path else set()
        out.append("back" if "from behind" in t else "side" if t & {"from side", "profile"} else "")
    return out


COPY_BITS = 4  # differing bits (of 64) up to which two images count as copies: a re-encoded copy is
# 0-2 bits off, different pictures on the same background came down to 7 (GPU check, Task 17). A crop is not caught.


def dhash(path: Path) -> int:
    """64-bit difference hash: each bit says whether a pixel is brighter than its right neighbour (9x8 grey)."""
    p = Path(path)
    return _dhash(str(p), p.stat().st_mtime_ns)


@lru_cache(maxsize=4096)
def _dhash(path: str, mtime: int) -> int:
    with Image.open(path) as im:
        # reducing_gap: a cheap box reduction before the filter; decoding the PNG is most of the cost (cached)
        g = ImageOps.exif_transpose(im).convert("L").resize((9, 8), Image.LANCZOS, reducing_gap=2.0)
    px = g.tobytes()
    return sum(1 << i for i in range(64) if px[(i // 8) * 9 + i % 8] > px[(i // 8) * 9 + i % 8 + 1])


@lru_cache(maxsize=64)
def _import_hashes(items: tuple[tuple[str, str], ...], stamp: tuple) -> tuple[tuple[str, int], ...]:
    """(item id, dhash) of the imported images (id, absolute path); stamp: their folders' mtimes, which change when
    a file is added or removed there (a recreated project too), so one stat per call instead of one per image."""
    out = []
    for sid, path in items:
        try:
            out.append((sid, dhash(Path(path))))
        except (OSError, ValueError):  # gone or unreadable: compared with nothing
            pass
    return tuple(out)


def trust(p: Project) -> dict[str, int] | None:
    """How the tagger's verdicts agree with the user's picks on a translated LoRA's decided shots (design 2026-12-13):
    whether auto-approve could be trusted here. None before anything was decided, and for other projects."""
    from .kinds import kind_of  # late: the kinds import this module's neighbours
    if p.source != "lora":
        return None
    k = kind_of(p)
    out = dict.fromkeys(("passed", "passed_rejected", "flagged", "flagged_approved"), 0)
    for s in p.shots:
        if s.imported or not (s.rejected or s.approved):
            continue
        # a rejected shot is judged by its newest image: the one the user saw last
        c = next((c for c in reversed(s.candidates) if c.status == "done" and (s.rejected or c.id == s.approved)), None)
        if c is None or not c.tags:
            continue
        if k.verdict(p, s, c):
            out["flagged"] += 1
            out["flagged_approved"] += not s.rejected
        else:
            out["passed"] += 1
            out["passed_rejected"] += s.rejected
    return out if out["passed"] or out["flagged"] else None


def copy_flags(p: Project, item, cand, path: Callable[[str], Path]) -> list[str]:
    """Review flag for a generated candidate that is a near-copy of an imported image (an imported dataset) or of
    another approved image (a translated LoRA): a copy teaches nothing new and gives that image twice the weight.
    Path maps a project-relative path to the file."""
    if (p.source == "illustration" or not isinstance(item, Shot) or item.imported or item.panel is not None
            or cand.status != "done" or not cand.path):
        return []
    items = tuple((s.id, str(path(rel))) for s in p.shots
                  if (s.imported or (p.source == "lora" and s is not item and s.id != item.id and not s.rejected))
                  and (rel := s.approved_path()))
    try:
        stamp = tuple((d, Path(d).stat().st_mtime_ns) for d in sorted({str(Path(x).parent) for _, x in items}))
        h = dhash(path(cand.path))
    except (OSError, ValueError):  # a file gone or unreadable: no flag rather than a broken page
        return []
    for sid, other in _import_hashes(items, stamp):
        if (h ^ other).bit_count() <= COPY_BITS:
            return [f"near-copy of {'imported image ' if p.source == 'import' else ''}{sid}"]
    return []
