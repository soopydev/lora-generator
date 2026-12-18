"""Corrected tagger readings (design 2026-12-13): project rules and per-image fixes.

Candidate.tags and Shot.tagger_tags hold the corrected reading, which the whole app uses. The tagger's own one is kept
in Candidate.read / Shot.tagger_read where they differ, so deleting a rule restores it, and the adults-only guard
(rating.py) checks both: no correction can hide a minor."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, TypeVar

from .models import Candidate, Project, Shot, Tag, TagCategory, TagChange
from .tags import classify, split_tags

T = TypeVar("T")


def apply_changes(tags: list[str], changes: Iterable[TagChange]) -> list[str]:
    out = list(tags)
    for c in changes:
        if c.op == "add":
            out.append(c.tag)
        elif c.op == "remove":
            out = [t for t in out if t != c.tag]
        else:
            out = [c.to if t == c.tag else t for t in out]
    return list(dict.fromkeys(out))


@dataclass
class _Read:
    raw: str | None  # what the tagger wrote; None: added by a fix
    tag: str | None  # what it is now; None: gone
    fixed: bool = False


def _correct(p: Project, raw: list[str], fixes: list[TagChange]) -> list[_Read]:
    """The rules, then the image's own fixes. A fix also finds a tag by the tagger's name for it: whatever a rule made
    of the tag since, what the user said about this one image wins."""
    reads = [_Read(t, t) for t in raw]
    for r in reads:
        for rule in p.rules:
            if r.tag == rule.tag:
                r.tag = rule.to or None
    for f in fixes:
        if f.op == "add":
            if not any(r.tag == f.tag for r in reads):
                reads.append(_Read(None, f.tag, True))
            continue
        for r in reads:
            if r.tag == f.tag or (r.raw == f.tag and not r.fixed):
                r.tag, r.fixed = f.to or None, True
    return reads


def _fixes(item: Candidate | Shot) -> list[TagChange]:
    c = item if isinstance(item, Candidate) else item.candidate(item.approved) if item.approved else None
    return c.fixes if c else []


def _derive(p: Project, raw: list[str], fixes: list[TagChange]) -> tuple[list[str], list[str]]:
    """(corrected reading, the tagger's own where it differs)."""
    if not raw:  # not read (the tagger failed): a rule or a fix does not make it a reading
        return [], []
    tags = list(dict.fromkeys(r.tag for r in _correct(p, raw, fixes) if r.tag))
    return tags, (raw if tags != raw else [])


def _names(p: Project, s: Shot) -> dict[str, str]:
    """The tagger's name of each tag of the caption reading -> its name now."""
    return {r.raw: r.tag for r in _correct(p, s.tagger_read or s.tagger_tags, _fixes(s)) if r.raw and r.tag}


def set_reading(p: Project, item: Candidate | Shot, raw: list[str]) -> None:
    """Store what the tagger read on a candidate, or in the caption pass of a shot's approved one."""
    tags, read = _derive(p, raw, _fixes(item))
    if isinstance(item, Shot):
        item.tagger_tags, item.tagger_read = tags, read
    else:
        item.tags, item.read = tags, read


def _rederive(p: Project) -> None:
    from .dataset import read_axes  # local: dataset imports modules that import this one
    from .source_lora import refresh_readable
    cells = p.source_lora.probe if p.source_lora else []
    for c in [*(c for x in [*p.panels, *p.shots] for c in x.candidates), *cells]:
        set_reading(p, c, c.read or c.tags)
    for s in p.shots:
        set_reading(p, s, s.tagger_read or s.tagger_tags)
        c = s.candidate(s.approved) if s.imported and s.approved else None
        if c is not None and c.tags:  # an import's axes are read back from its tags (Pipeline.tag_imports)
            for axis, value in read_axes(c.tags).items():
                setattr(s, axis, value)
    refresh_readable(p)


def change(p: Project, edit: Callable[[], T]) -> T:
    """Run edit (it changes p's rules, an image's fixes or the core tags), derive every reading again and carry the
    difference into the tag captions. A caption the user edited keeps their edits."""
    from .kinds import kind_of
    k = kind_of(p)
    captioned = [(s, split_tags(k.tag_caption(p, s)), _names(p, s)) for s in p.shots if s.tags_caption and s.tagger_tags]
    result = edit()
    _rederive(p)
    for s, before, old in captioned:
        after = split_tags(k.tag_caption(p, s))
        if after == before:
            continue
        now = split_tags(s.tags_caption)
        if now == before:
            s.tags_caption = ", ".join(after)
        else:
            names = _names(p, s)
            renamed = {t: names[raw] for raw, t in old.items() if raw in names and names[raw] != t}
            # a renamed tag keeps its place; one the user deleted does not come back under its new name
            new = [t for t in after if t not in before]
            here = [renamed[t] if t in before and t not in after and renamed.get(t) in new else t for t in now]
            here = [t for t in here if t in after or t not in before]
            deleted = {renamed[t] for t in renamed if t in before and t not in now}
            s.tags_caption = ", ".join(dict.fromkeys([*here, *(t for t in new if t not in deleted)]))
    return result


def core_names(p: Project) -> list[str]:
    """The bible's own tags: what the trigger stands for, and what verdicts look for."""
    return list(p.bible.tags) if p.bible.kind == "concept" else [t.name for t in p.bible.tags]


def change_core(p: Project, c: TagChange) -> None:
    """The same change to the bible's core tags (what the trigger stands for). Call it inside change()."""
    b = p.bible
    if p.source_lora is not None and c.op != "add":  # kept where the probe no longer shows the chosen settings
        p.source_lora.readable = apply_changes(p.source_lora.readable, [c])
    if b.kind == "concept":
        b.tags = apply_changes(b.tags, [c])
        return
    had = {t.name: t.category for t in b.tags}
    names = apply_changes(list(had), [c])
    if c.op == "rename" and c.tag in had:
        had.setdefault(c.to, had[c.tag])
    # "other" tags of a character are not used anywhere: one the user calls a core tag is part of the look
    category = lambda n: x if (x := classify(n)) != TagCategory.OTHER else TagCategory.IDENTITY
    b.tags = [Tag(name=n, category=had[n] if n in had else category(n)) for n in names]
