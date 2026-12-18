"""The AI's check whether the shot plan suits the LoRA (design 2026-12-14-plan-check): one short question per plan value,
text only. The trial (2026-12-17-basalt-design) decided the form: one question about a drawing that will be made. How sure
the AI is of "yes" decides whether a change is proposed or the value is shown as unsure (FitAnswer.verdict).
The AI changes nothing: the user sets the values on the card (plan_fit.py)."""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass, field

from .concept_vocab import NUMBER
from .corrections import core_names
from .models import FitAnswer, Project, TagCategory
from .plan_fit import offered

# The trial's words, and the same form for the values it did not ask about.
SHOWS = {"full_body": "the whole person from head to feet", "cowboy_shot": "the person from mid-thigh up",
         "upper_body": "the person from the waist up", "portrait": "the person from the chest up",
         "close_up": "only the face", "front": "the person from the front", "back": "the person from directly behind"}
DOES = {
    "standing": "standing", "sitting": "sitting", "walking": "walking", "running": "running",
    "arms_crossed": "crossing the arms", "hand_on_hip": "resting one hand on the hip", "waving": "waving a hand",
    "looking_back": "looking back over the shoulder", "leaning_forward": "leaning forward",
    "holding_cup": "holding a cup", "jumping": "jumping in the air", "arms_up": "raising both arms above the head",
    "hands_on_hips": "resting both hands on the hips", "arms_behind_back": "holding both arms behind the back",
    "contrapposto": "standing with the weight on one leg", "crossed_legs": "standing with crossed legs",
    "kneeling": "kneeling", "squatting": "squatting low", "hugging_knees": "sitting on the ground and hugging the knees",
    "leaning_back": "sitting on the ground and leaning back on both hands", "reaching": "reaching out with one arm",
    "bent_over": "bending forward at the hips", "side_lean": "leaning to one side", "v_sign": "making a peace sign",
    "selfie": "taking a selfie with a phone", "hand_on_cheek": "resting one hand on the cheek",
    "neutral": "keeping a calm face with a closed mouth", "smile": "smiling gently",
    "laughing": "laughing with a wide open mouth", "angry": "glaring angrily", "sad": "looking sad with teary eyes",
    "surprised": "looking surprised with wide open eyes", "blush": "blushing shyly",
    "eyes_closed": "keeping the eyes closed",
}
PLACES = {"room": "a cozy room", "cafe": "a cafe", "street": "a city street", "park": "a park",
          "night": "a city street at night"}  # a plain background suits everything

_WEARS = re.compile(r"^(?:the |this )?\w+ (?:wears|is wearing|is dressed in)\s+", re.IGNORECASE)
_WHO = re.compile(r"^(?:an?|the|one|two|three)?\s*(?:young |adult )?(?:person|people|woman|women|man|men|girl|boy|figure"
                  r"|character|subject)s?\s+(?:is|are)\s+", re.IGNORECASE)


def _first_sentence(text: str) -> str:
    text = re.split(r"(?<=[.!?])\s", " ".join(text.split()))[0].rstrip(".!?")
    return text if text[1:2].isupper() else text[:1].lower() + text[1:]


def teaches(p: Project) -> str:
    """What the questions are about, as the bible has it; the user edits it on the card. An outfit's or a character's
    clothes ("a black suit"), or what an action's people do ("sleeping on their side")."""
    b = p.bible
    if b.kind == "character":
        return _first_sentence(_WEARS.sub("", b.outfit.strip())) or ", ".join(b.tags_in(TagCategory.OUTFIT)[:6])
    text = b.description.strip()
    text = _first_sentence(_WHO.sub("", text) if b.concept_type == "action" else text) or ", ".join(b.tags[:6])
    return f"{text} {b.setting}".strip() if b.concept_type == "action" else text


def people(p: Project) -> str:
    """The words before `teaches` in a question."""
    n = p.bible.people if p.kind == "concept" else 1
    who = "a person who is" if n == 1 else f"{NUMBER[n]} people who are"
    return who if p.kind == "concept" and p.bible.concept_type == "action" else f"{who} wearing"


def fingerprint(p: Project) -> str:
    """The parts of the bible the answers depend on."""
    b = p.bible
    about = [b.kind, teaches(p), core_names(p)]
    if b.kind == "concept":
        about += [b.concept_type, b.people, b.camera]
    return hashlib.sha256(json.dumps(about).encode()).hexdigest()[:16]


def questions(p: Project) -> list[tuple[str, str]]:
    """The (axis, value) pairs the AI is asked about. Framings and angles only for concepts: a character is in every
    one. Of the angles only front and back (the others were not in the trial), and none of a POV's, whose angle is the
    viewer's."""
    concept = p.kind == "concept"
    asks = {"framing": SHOWS if concept else {}, "pose": DOES, "expression": DOES, "background": PLACES,
            "angle": SHOWS if concept and p.bible.camera != "pov" else {}}
    return [(a, v) for a, values in offered(p).items() for v in values if v in asks.get(a, {})]


def drawing(p: Project, axis: str, value: str, what: str) -> str:
    """The question whether a value suits, in the form that won Qwen4's trial."""
    action = p.kind == "concept" and p.bible.concept_type == "action"
    group = p.kind == "concept" and p.bible.people > 1
    who = f"{people(p)} {what}"
    tail = " Answer with one word, yes or no."
    if axis in ("framing", "angle"):
        cut = " Everything else is cut off by the edge of the picture." if axis == "framing" and value != "full_body" else ""
        shown = re.sub(r"the (?:whole )?person", "the people", SHOWS[value]) if group else SHOWS[value]
        asked = f"that the {'people are' if group else 'person is'} {what}" if action else what
        return f"Someone draws {who}. The drawing shows {shown}.{cut} Does the drawing show {asked}?{tail}"
    if axis == "background":
        return f"Would a drawing of {who} look natural with {PLACES[value]} as the setting?{tail}"
    return f"Can one drawing show {who} and, at the same time, {DOES[value]}?{tail}"


# ---------- the card ----------
_HIDES, _CLASHES = ("the AI: would not be visible", "the AI is not sure it would be visible"), (
    "the AI: contradicts it", "the AI is not sure it goes together")
_REASON = {"framing": _HIDES, "angle": _HIDES, "pose": _CLASHES, "expression": _CLASHES,  # axis -> (no, unsure)
           "background": ("the AI: an unusual place for it", "the AI is not sure it is a usual place")}


@dataclass
class Finding:
    """One plan value on the card."""
    axis: str
    value: str
    shots: int         # planned with it
    choice: str        # how the switch stands: normal, rarely or never
    level: str = ""    # no (a change is proposed), unsure, none (no usable answer), or nothing to say
    reason: str = ""


@dataclass
class Card:
    teaches: str
    people: str
    listed: list[Finding] = field(default_factory=list)  # what the AI said something about, and what is set
    rest: dict[str, list[Finding]] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)  # balance
    asked: int = 0     # questions of the last check
    answered: int = 0
    unusable: int = 0  # can be asked again
    outdated: bool = False
    fresh: bool = False  # something is proposed that the user has not decided on


def _planned(p: Project):
    return [s for s in p.shots if s.panel is None and not s.imported and not s.rejected]


def _proposal(a: FitAnswer | None) -> str:
    if a is None or a.decided or a.verdict() != "no":
        return "normal"
    return "rarely" if a.axis == "background" else "never"  # an unusual place is not wrong


def card(p: Project, chosen: dict[str, dict[str, str]] | None = None) -> Card:
    """chosen: the switches as the user had set them when the settings were refused."""
    fit, chosen = p.plan_fit, chosen or {}
    answers = {(a.axis, a.value): a for a in fit.answers}
    out = Card(fit.teaches or teaches(p), people(p), notes=balance(p), asked=len(fit.answers),
               answered=sum(a.done for a in fit.answers), unusable=sum(a.verdict() in ("open", "none") for a in fit.answers),
               outdated=bool(fit.answers) and fit.about != fingerprint(p),
               fresh=any(_proposal(a) != "normal" for a in fit.answers))
    for axis, values in offered(p).items():
        used = Counter(getattr(s, axis) for s in _planned(p))
        for v in values:
            a = answers.get((axis, v))
            level = {"ok": "", "open": ""}.get(verdict := a.verdict(), verdict) if a else ""
            now = fit.values.get(axis, {}).get(v) or _proposal(a)
            reason = ("no usable answer" if level == "none" else _REASON[axis][level == "unsure"] if level else "")
            f = Finding(axis, v, used[v], chosen.get(axis, {}).get(v, now), level, reason)
            if level or f.choice != "normal":
                out.listed.append(f)
            else:
                out.rest.setdefault(axis, []).append(f)
    order = {"no": 0, "": 1, "unsure": 2, "none": 3}
    out.listed.sort(key=lambda f: order[f.level])
    return out


# ---------- the balance: rules, the AI is not asked ----------
_WHOLE = ("full_body", "cowboy_shot")
_MIN_SHARE = {  # framings and the share of the shots they need at least; below the default plans' own (40-67 %)
    "character": [("the face up close", ("close_up", "portrait"), 0.25), ("the whole body", _WHOLE, 0.25)],
    "outfit": [("the whole outfit", _WHOLE, 0.4)],
    "action": [("the whole action", ("full_body",), 0.4)],
}
_MIN_SHOTS = 10  # fewer say nothing about the mix


def balance(p: Project) -> list[str]:
    """What the planned shots show too rarely for this kind of LoRA, and which framing to make rarer for it."""
    shots = _planned(p)
    framings = offered(p).get("framing")
    if not framings or len(shots) < _MIN_SHOTS:
        return []
    used = Counter(s.framing for s in shots)
    out = []
    for what, group, share in _MIN_SHARE[p.bible.concept_type if p.kind == "concept" else "character"]:
        have = sum(used[f] for f in group)
        if have >= share * len(shots) or all(p.plan_fit.factor("framing", f) == 0 or f not in framings for f in group):
            continue
        crowd = [f for f, _ in used.most_common() if f in framings and f not in group
                 and p.plan_fit.factor("framing", f) == 1]
        out.append(f"Only {have} of {len(shots)} shots show {what}; about {share:.0%} is a good minimum."
                   + (f" Setting {crowd[0].replace('_', ' ')} to rarely makes room." if crowd else ""))
    return out
