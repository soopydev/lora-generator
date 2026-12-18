"""What chargen asks the AI about one image (plan 2026-12-14): whether something is clearly visible, yes or no. In
the trial free answers changed tags nobody had mentioned; the yes/no question was right 60 times out of 60."""
from __future__ import annotations

import re

from .knowledge import Entry
from .models import Candidate, Project, Shot
from .tags import split_tags

MAX_DOUBTS = 4  # questions per image, about 1-2 s each
# The review page's flags that name missing tags (kinds' verdicts, concept_captions), and those about the view. Counts,
# genders and the viewer's hands are not asked: a yes/no question does not settle them.
_MISSING = re.compile(r"(?:off-model|concept not rendered): missing (.+)|concept missing: no (.+)"
                      r"|hair color not as planned: (.+)")
_VIEW = {"not seen from behind": "from behind", "not a side view": "from side", "cropped instead of full body": "full body"}
_LOOK = {"from behind": "the person seen from behind, with the back to the camera",
         "from side": "the person seen from the side, in profile",
         "full body": "the whole person, from head to feet"}
_ANSWER = re.compile(r"\W*(yes|no)\b", re.IGNORECASE)


def question(look: str, entries: list[Entry] = ()) -> str:
    look = " ".join(look.split()).rstrip(".?")
    return " ".join([
        "Look at the image.",
        *(["What the words mean: " + " ".join(e.text() for e in entries)] if entries else []),
        f"Is this clearly visible: {look}? Answer with one word, yes or no."])


def parse_answer(text: str) -> bool | None:
    m = _ANSWER.match(text)
    return m.group(1).lower() == "yes" if m else None


def doubts(p: Project, shot: Shot, cand: Candidate, again: bool = False) -> list[tuple[str, str]]:
    """What the AI should look at on this image, as (tag, what to look for): the tags behind a flag, and a translated
    concept's core tags the tagger cannot read (no flag can ever name those). Each is asked once; again: also those that got no
    usable answer."""
    from .kinds import kind_of
    from .source_lora import core_tags
    if not cand.tags or shot.imported or shot.panel is not None:
        return []
    tags: list[str] = []
    for flag in kind_of(p).mismatches(p, shot, cand):
        if m := _MISSING.search(flag):
            tags += split_tags(next(g for g in m.groups() if g))
        elif flag in _VIEW:
            tags.append(_VIEW[flag])
    if p.kind == "concept" and p.source_lora is not None and p.source_lora.checkpoints:
        tags += [t for t in core_tags(p) if t not in p.source_lora.readable]
    asked = [t for t, seen in cand.opinions.items() if seen is not None or not again]
    new = [t for t in dict.fromkeys(tags) if t not in cand.tags and t not in asked]
    return [(t, _LOOK.get(t, t)) for t in new[:max(0, MAX_DOUBTS - len(asked))]]


def opinion_notes(cand: Candidate) -> list[dict]:
    """The AI's answers for the review page, next to the tagger's flags; none once the tag was added."""
    return [{"tag": t, "seen": seen, "text": f"the AI {'sees' if seen else 'does not see'} “{t}”"}
            for t, seen in cand.opinions.items() if seen is not None and t not in cand.tags]
