"""The character designer's chat (design 2026-12-17): what the AI is asked, and what its answer may change. Nothing here
talks to the AI or stores anything (designer.py does)."""
from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass, field

from pydantic import ValidationError

from .basalt import MAX_CONTEXT, THINKING_ROOM
from .bible import parse_json_block
from .designs import (GROUPS, MANY_LORAS, SUBJECTS, Change, ChangeError, Design, DesignLora, Message, lora_change, make_change,
                      remove_lora, remove_trait, text_change, trait_change)
from .llm_prompts import CHAT_SEARCH, EDIT_REMINDER, chat_system
from .lora_catalog import FAMILIES, MAX_STRENGTH, MIN_STRENGTH, TYPES, Entry
from .rating import ADULT_ONLY, minor_words
from .tags import is_count_tag, normalize, split_tags

ANSWER_TOKENS, SEARCH_TOKENS, IMAGE_TOKENS = 1200, 200, 1000  # an 832x1216 image
CHARS_PER_TOKEN = 3  # careful: English has about four
MAX_LINE = 200
MAX_MESSAGE = 2000
MAX_CHANGES = 12
MAX_INSTRUCTION = 500  # of an edit
SAID = 400  # characters of an older message that are sent again
FAINT = 0.1  # a strength below this is close to taking the LoRA out
ONLY_SUGGEST = ("This is a question, and the changes of this answer are only suggestions: list what you would change, and say in "
                "the reply that the user can apply it.")


class TooLarge(ValueError):
    pass


def _cost(text: str) -> int:
    """Its length, where a Japanese or Chinese character counts as the token it is."""
    return len(text) + (CHARS_PER_TOKEN - 1) * sum(ord(c) > 0x2e7f for c in text)


def _cut(text: str, n: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[:n - 1].rstrip() + "…"


# ---------- what the AI reads ----------
def lora_of(e: Entry, by: str = "chat") -> DesignLora:
    """A LoRA of the catalog as a design uses it."""
    return DesignLora(file=e.file, title=e.title, family=e.family, role=e.role, trigger=e.trigger, by=by,
                      strength=round(min(max(e.strength, MIN_STRENGTH), MAX_STRENGTH), 2))


def _line(n: int, x: DesignLora | None, e: Entry | None) -> str:
    """One LoRA: x as the design uses it (None: it does not), e what the catalog knows."""
    facts = [FAMILIES[x.family if x else e.family], (e.type if e else "") or "unsorted"]
    if x:
        facts += [f"strength {x.strength:g}", "switched off" if not x.on else "", "added by the user" if x.by == "user" else ""]
    if e and e.grown:
        facts.append("adult" if e.adult else "counts as adult")
    if e and e.strengths:
        facts.append("takes strengths from {:g} to {:g}".format(*e.strengths))
    about = (e.summary or ", ".join(e.more_tags[:6])) if e else "its file is gone"
    head = f"L{n} [{', '.join(f for f in facts if f)}] {_cut(x.title or x.file if x else e.title, 60)}: "
    said = lambda tags: f" In a test image it added: {', '.join(tags)}"
    picked = []
    for t in e.shows[:5] if e else ():  # what a test showed, as far as it fits beside the description
        if MAX_LINE - len(head) - len(said([*picked, t])) >= min(len(about), 90):
            picked.append(t)
    if picked:
        return head + _cut(about, MAX_LINE - len(head) - len(said(picked))) + said(picked)
    return _cut(head + about, MAX_LINE)


def clashes(d: Design, known: dict[str, Entry]) -> list[str]:
    """What speaks against the LoRAs of one family by their types alone."""
    out = []
    for family, label in FAMILIES.items():
        for kind, why in (("character", "their looks mix"), ("outfit", "fine only when they dress different parts of the body"),
                          ("style", "they blur into each other")):
            titles = [x.title or x.file for x in d.enabled(family) if x.file in known and known[x.file].type == kind]
            if len(titles) > 1:
                out.append(f"{label}: {len(titles)} {kind} LoRAs at once ({', '.join(_cut(t, 60) for t in titles)}): {why}")
    return out


def _design_text(d: Design, known: dict[str, Entry]) -> str:
    lines = [f"THE DESIGN {d.name}", f"Subject: {d.subject}. Rating: {d.rating}" + (" (adults only)." if d.rating in ADULT_ONLY else ".")]
    if d.description:
        lines.append(f"Description: {d.description}")
    lines.append("Traits (* set by the user, who has to agree to a change):")
    for g in GROUPS:
        if tags := [t.tag + ("*" if t.by == "user" else "") for t in d.traits if t.group == g]:
            lines.append(f"- {g}: {', '.join(tags)}")
    if not d.traits:
        lines.append("- none yet")
    lines.append(f"Scene: {d.scene or 'empty'}")
    if d.look:
        lines.append("An image of the design is pinned.")
    lines.append("LoRAs in the design:" + ("" if d.loras else " none"))
    lines += [_line(i, x, known.get(x.file)) for i, x in enumerate(d.loras, 1)]
    if seen := clashes(d, known):
        lines += ["The program noticed:", *(f"- {c}" for c in seen)]
    for family, label in FAMILIES.items():
        if (n := len(d.enabled(family))) >= MANY_LORAS:
            lines.append(f"{label} has {n} LoRAs: {MANY_LORAS} or more are too many for most designs.")
    return "\n".join(lines)


def _said(m: Message) -> str:
    """An earlier message with its answer."""
    text = f"User: {_cut(m.text, SAID)}"
    if m.status != "done":
        return text
    text += f"\nYou: {_cut(m.reply, SAID)}"
    made = [c.text() + (" (the user undid this)" if c.undone else "") for c in m.changes]
    open_ = [c.text() for c in m.suggestions]
    if m.edit:
        text += f"\n(suggested edit of the pinned image: {_cut(m.edit, SAID)})"
    return (text + (f"\n(changed: {_cut('; '.join(made), SAID)})" if made else "")
            + (f"\n(suggested, not agreed to: {_cut('; '.join(open_), SAID)})" if open_ else "")
            + (f"\n(not possible, so not done: {_cut('; '.join(m.rejected), SAID)})" if m.rejected else ""))


def _fit(d: Design, known: dict[str, Entry], m: Message, hits: list[str], answer: int, system: str,
         adult: bool) -> tuple[str, int]:
    """The question: the design and the message in full, then as many hits and as much of the chat as there is room for; and
    how many hits that were. adult: what was said about a minor, when that was allowed, is left out."""
    room = (MAX_CONTEXT - answer) * CHARS_PER_TOKEN - _cost(system)
    design, now = _design_text(d, known), f"THE USER NOW SAYS\n{m.text}"
    room -= _cost(design) + _cost(now) + 200  # the headings
    if room < 0:
        raise TooLarge("the design is too large for the AI: shorten its description or take out some traits or LoRAs")
    shown = []
    for line in hits:
        if (room := room - _cost(line) - 1) < 0:
            break
        shown.append(line)
    before = []
    for old in reversed(d.messages[:next((i for i, x in enumerate(d.messages) if x.id == m.id), len(d.messages))]):
        text = _said(old)
        if adult and minor_words(" ".join((old.text, old.reply, text))):
            continue
        if (room := room - _cost(text) - 1) < 0:
            break
        before.insert(0, text)
    return "\n\n".join(part for part in (
        design, "LORAS OF THE LIBRARY THAT MAY HELP (not in the design)\n" + "\n".join(shown) if shown else "",
        "THE CHAT SO FAR\n" + "\n".join(before) if before else "", now) if part), len(shown)


def search_question(d: Design, known: dict[str, Entry], m: Message, adult: bool = False) -> str:
    return _fit(d, known, m, [], SEARCH_TOKENS, CHAT_SEARCH, adult)[0] + "\n\nWhat should the library be searched for? Answer with JSON."


def _users(d: Design) -> str:
    """Said again right before the answer: otherwise the reply claims that such a change is made."""
    own = [t.tag for t in d.traits if t.by == "user"] + [f"the LoRA {_cut(x.title or x.file, 60)}" for x in d.loras if x.by == "user"]
    return _cut(f"Set by the user: {', '.join(own)}. ", 600) + (
        " When you replace or remove one of these, nothing has changed yet: the reply says 'I suggest ...' and that the user has "
        "to apply it.") if own else ""


def chat_question(d: Design, known: dict[str, Entry], m: Message, hits: list[Entry],
                  note: str = "", adult: bool = False) -> tuple[str, list[Entry]]:
    """The question and the hits it has room for, numbered after the LoRAs of the design. note: what the AI should know
    about the search."""
    answer = ANSWER_TOKENS + THINKING_ROOM + (IMAGE_TOKENS if m.image else 0)
    lines = [_line(len(d.loras) + i, None, e) for i, e in enumerate(hits, 1)]
    picture = "\n(The picture is a render of this design.)" if m.image else ""
    if m.only_suggest:
        note = f"{note}\n\n{ONLY_SUGGEST}".strip()
    note = "\n\n".join(x for x in (note, EDIT_REMINDER if d.look and not m.only_suggest else "", _users(d)) if x)
    text, n = _fit(d, known, m, lines, answer, chat_system(bool(d.look)) + note + picture, adult)
    return text + picture + (f"\n\n{note}" if note else "") + "\n\nAnswer with JSON.", hits[:n]


def read_search(text: str, message: str) -> tuple[list[str], list[str]]:
    """(terms, types); an unreadable answer searches for the message's own words."""
    said = parse_json_block(text)
    if not isinstance(terms := said.get("search"), list):
        return [message], []
    types = said.get("types") if isinstance(said.get("types"), list) else []
    return ([t for t in (_cut(x, 60) for x in terms if isinstance(x, str)) if t][:6],
            [t for t in types if isinstance(t, str) and t in TYPES])


# ---------- what its answer may change ----------
@dataclass
class Answer:
    reply: str
    changes: list[Change] = field(default_factory=list)
    suggestions: list[Change] = field(default_factory=list)
    rejected: list[str] = field(default_factory=list)
    render: bool = False
    edit: str = ""


def once_more(question: str, rejected: list[str]) -> str:
    """The question again after an answer with impossible changes: its reply claims what did not happen."""
    return (question.removesuffix("Answer with JSON.") + "Your last answer had changes that are not possible: "
            + _cut("; ".join(rejected), SAID) + ". Answer again with every change that is possible, with all its fields, and a "
            "reply that claims no other. Answer with JSON.")


def _keys(c: Change) -> set[tuple[str, str]]:
    return {(c.kind, x.get("tag") or x.get("file") or "") for x in (c.before, c.after) if x}


def read_answer(text: str, d: Design, hits: list[Entry], adult: bool = False, only_suggest: bool = False) -> Answer | None:
    """None: unreadable. d: the design as the question showed it; adult: whether it is adults only. Changes that need the
    user's click are suggestions: to a trait the user set, taking out a LoRA the user added (or making it as good as
    ineffective), an adult LoRA for a design that is not adult yet; with only_suggest all of them."""
    said = parse_json_block(text)
    reply = said.get("reply")
    if not isinstance(reply, str) or not reply.strip() or not isinstance(said.get("changes"), list):
        return None
    titles = [_cut(x.title or x.file, 60) for x in (*d.loras, *hits)]  # the page shows no numbers
    named = lambda s: re.sub(r"\bL(\d{1,3})\b", lambda m: titles[int(m[1]) - 1] if 0 < int(m[1]) <= len(titles) else m[0], s)
    out, work, waiting = Answer(reply=named(reply.strip())), d.model_copy(deep=True), set()
    for raw in said["changes"][:MAX_CHANGES]:
        if not isinstance(raw, dict):
            continue
        get = lambda key: " ".join(v.split()) if isinstance(v := raw.get(key), str) else ""
        if get("op") == "suggest_render":
            out.render = True
            continue
        if get("op") == "suggest_edit":
            if not d.look:
                out.rejected.append("an edit: no image is pinned")
            elif not (text := _cut(get("text"), MAX_INSTRUCTION)):
                out.rejected.append("an edit: it does not say what to change")
            elif out.edit:
                out.rejected.append(f"a second edit ({_cut(text, 60)}): one at a time")
            else:
                out.edit = text
            continue
        try:
            for c, ask in _changes(get("op"), get, raw.get("strength"), work, d, hits, adult):
                if _keys(c) & waiting:
                    raise ChangeError(f"{c.text()}: there is a suggestion about it already")
                c.why = _cut(". ".join(x.rstrip(".") for x in (named(get("why")), ask if isinstance(ask, str) else "") if x), 300)
                if ask or only_suggest:
                    waiting |= _keys(c)
                    out.suggestions.append(c)
                else:
                    make_change(work, c)
                    out.changes.append(c)
        except ValidationError as e:
            out.rejected.append(f"{get('tag') or get('lora') or get('op')}: {e.errors()[0]['msg']}")
        except ChangeError as e:
            out.rejected.append(str(e))
    return out


def _changes(op: str, get, strength, d: Design, shown: Design, hits: list[Entry],
             adult: bool) -> Iterator[tuple[Change, bool | str]]:
    """The changes of one entry of the answer, each with whether the user has to agree (a text: and why). d: the design
    with the changes so far; shown: as the question numbered its LoRAs."""
    if op in ("add_trait", "replace_trait"):
        group, tags, old = get("group"), [normalize(t) for t in split_tags(get("tag"))], normalize(get("old_tag"))
        if not tags:
            raise ChangeError("a trait without a tag")
        if bad := [t for t in tags if is_count_tag(t) or t == "solo"]:
            raise ChangeError(f"{bad[0]} is no trait")
        before = d.trait(old) if op == "replace_trait" else None
        if op == "replace_trait" and before is None:
            raise ChangeError(f"{old or 'an unnamed trait'} is not in the design")
        group = group or (before.group if before else "")
        if group not in GROUPS:
            raise ChangeError(f"{tags[0]}: no group {group or 'given'}")
        ask = before is not None and before.by == "user"
        yield trait_change(d, group, tags[0], "user" if ask else "chat", old=before.tag if before else ""), ask
        # several tags in one entry: the others are new ones. One that is there already is nothing to report
        for t in tags[1:]:
            if d.trait(t) is None:
                yield trait_change(d, group, t, "chat"), ask
    elif op == "remove_trait":
        gone = []
        for t in split_tags(get("tag") or get("old_tag")) or ["an unnamed trait"]:
            if d.trait(t) is None:
                gone.append(t)
                continue
            c = remove_trait(d, t)
            yield c, c.before["by"] == "user"
        if gone:
            raise ChangeError(f"{', '.join(gone)} is not in the design")
    elif op in ("add_lora", "remove_lora", "set_strength"):
        yield _lora(op, get("lora"), strength, d, shown, hits, adult)
    elif op in ("set_scene", "set_subject"):
        kind, text = op.removeprefix("set_"), get("text") or get("tag")
        if kind == "subject" and text not in SUBJECTS:
            raise ChangeError(f"no subject {text or 'given'}")
        if not text:
            raise ChangeError("a scene without a text")
        if getattr(d, kind) != text:
            yield text_change(d, kind, text), False
    else:
        raise ChangeError(f"unknown change {op or 'without a name'}")


def _lora(op: str, named: str, strength, d: Design, shown: Design, hits: list[Entry],
          adult: bool) -> tuple[Change, bool | str]:
    number = named.strip().upper().removeprefix("L")
    n = int(number) if number.isascii() and number.isdigit() else 0
    if not 1 <= n <= len(shown.loras) + len(hits):
        raise ChangeError(f"there is no LoRA {named or 'without a number'}")
    try:
        strength = round(float(strength), 2) if isinstance(strength, (int, float)) and not isinstance(strength, bool) else 0
    except OverflowError:
        strength = float("inf")
    if not MIN_STRENGTH <= strength <= MAX_STRENGTH:  # also nan
        raise ChangeError(f"strength {strength:g} of {named} is out of range")
    own = shown.loras[n - 1] if n <= len(shown.loras) else None
    x = own or lora_of(hits[n - 1 - len(shown.loras)])
    if op == "add_lora":
        if own is not None or d.lora(x.file):
            raise ChangeError(f"LoRA {x.title or x.file} is already in the design")
        e = hits[n - 1 - len(shown.loras)]
        turns = e.grown and not adult
        return (Change(kind="lora", after=x.model_dump() | ({"strength": strength} if strength else {})),
                f"{'It is an adult LoRA' if e.adult else 'Nothing says whether this LoRA is adult'}: with it the design is adults only."
                if turns else False)
    if op == "remove_lora":
        return remove_lora(d, x.file), x.by == "user"
    if not strength:
        raise ChangeError(f"no strength given for LoRA {x.title or x.file}")
    return lora_change(d, x.file, strength=strength), x.by == "user" and abs(strength) < FAINT
