"""Fixed vocabularies for concept projects: subject pool, mannequin panels, shot axes."""
from __future__ import annotations

import math

from .vocab import ANGLE, BACK_VIEW, BACKGROUND, EXPRESSION, FRAMING, FRAMING_SIZE, POSE, AxisValue

MAX_REFERENCES = 5  # uploads per concept project (the sheet workflow has 10 IN_REF slots)
MAX_PEOPLE = 3  # the GPU spike (plan Task 17) decides whether 2-3 people ship in v1
MAX_POV_PEOPLE = 2  # POV: people on screen, besides the viewer (design 2026-12-06)
# What the tagger writes for first-person images; the body ones mean the viewer's own body shows.
POV_TAGS = {"pov", "pov hands", "pov crotch", "pov doorway", "pov across table"}
# the viewer's body as shots draw it: hands and forearms only ("pov crotch", the lap or legs, stays a plain POV tag:
# drawing the viewer's legs put knees into most shots of the real run)
POV_BODY_TAGS = {"pov hands"}

SUBJECT_DIMENSIONS = ["gender", "age", "body", "skin", "hair_color", "hair_style", "outfit"]
# A value listed twice is drawn twice as often. "outfit" dresses the people of action concepts.
# "<dim>:<gender>" lists add to the shared list for people of that gender only (design 2026-12-04): men drawn with
# twintails, braids or a curvy build often came out as women. Hair styles and outfits pass tools/tag_check.py;
# the spike (tools/vocab_experiment.py hair) dropped afro, hime cut, half updo, double bun and side ponytail: they
# rendered as other styles.
DEFAULT_SUBJECT_POOL = {
    "gender": ["1girl", "1boy"],
    "age": ["young adult", "adult", "middle-aged"],
    "body": ["slim", "average build", "athletic", "tall", "plump"],
    "body:1girl": ["petite", "curvy"],
    "body:1boy": ["muscular"],
    "skin": ["pale skin", "light skin", "tan skin", "brown skin", "dark skin"],
    "hair_color": ["black hair", "brown hair", "blonde hair", "red hair", "white hair", "grey hair", "blue hair",
                   "pink hair"],
    "hair_style": ["short hair", "medium hair", "long hair", "ponytail", "high ponytail", "messy hair", "wavy hair",
                   "curly hair", "swept bangs", "dreadlocks"],
    "hair_style:1girl": ["bob cut", "twintails", "twin braids", "single braid", "blunt bangs"],
    "hair_style:1boy": ["very short hair", "buzz cut", "undercut", "spiked hair", "mohawk"],
    "outfit": ["t-shirt, jeans", "hoodie, shorts", "suit", "tank top, cargo pants", "jacket, pants",
               "leather jacket, jeans", "denim jacket", "turtleneck, pants", "overalls", "kimono"],
    "outfit:1girl": ["sweater, skirt", "sundress", "cardigan, long skirt", "blouse, pleated skirt"],
}
GENDERED_DIMS = ("body", "hair_style", "outfit")


def gendered_key(dim: str, gender: str) -> str:
    return f"{dim}:{gender}"


def dealt_genders(pool: dict[str, list[str]]) -> list[str]:
    """The genders the pool deals; none listed deals the Person default, as cast.sample_casts does."""
    return list(dict.fromkeys(pool.get("gender") or ["1girl"]))


def pool_values(pool: dict[str, list[str]], dim: str) -> list[str]:
    """Every value the pool can draw for dim: the shared list, then the lists of the genders it deals."""
    out = list(pool.get(dim, []))
    for g in dealt_genders(pool):
        out += pool.get(gendered_key(dim, g), [])
    return list(dict.fromkeys(out))


def value_genders(pool: dict[str, list[str]], dim: str, value: str) -> list[str]:
    """The dealt genders that can be drawn with value: every one for a shared value, those whose own list has it,
    and for the gender trait itself just that gender; empty when the pool cannot draw it."""
    if dim == "gender":
        return [value] if value in dealt_genders(pool) else []
    if value in pool.get(dim, []):
        return dealt_genders(pool)
    return [g for g in dealt_genders(pool) if value in pool.get(gendered_key(dim, g), [])]
GENDER_NOUN = {"1girl": "woman", "1boy": "man", "1other": "person"}


# ---------- mannequin concept sheet ----------
OUTFIT_PANELS = ["front", "side", "back"]  # spike 2026-12-04: a detail panel invented emblems
ACTION_PANELS = ["front", "three_quarter", "side"]
CONCEPT_PANEL_LABEL = {
    "front": "a full-body front view", "three_quarter": "a full-body three-quarter view",
    "side": "a full-body side view", "back": "a full-body back view",
}
# Real run 2026-12-04: a skin-tight outfit takes the mannequin's shape, and half the men got its chest. An outfit
# for both genders therefore has a male panel per view, edited from the approved female one; men's shots copy those.
MALE = "_m"
CONCEPT_PANEL_LABEL |= {k + MALE: v + ", male mannequin" for k, v in CONCEPT_PANEL_LABEL.items() if k != "three_quarter"}
GENDERS = {"women": ["1girl"], "men": ["1boy"], "both": ["1girl", "1boy"]}  # the option -> the gender pool
GENDER_LABEL = {"1girl": "women", "1boy": "men"}  # per-gender pool lists on the bible page


def concept_panel_keys(concept_type: str, genders: str, people: int = 1, refs: int = 1,
                       camera: str = "scene", mannequins: bool = True) -> list[str]:
    if not mannequins or (concept_type == "action" and (people >= 2 or camera == "pov")):
        # no mannequins: each reference is its own view panel; groups and POV do not rotate either
        return [f"view{i}" for i in range(1, refs + 1)]
    if concept_type == "action":  # an action's body shape is not a garment's: one neutral set
        return list(ACTION_PANELS)
    return OUTFIT_PANELS + ([k + MALE for k in OUTFIT_PANELS] if genders == "both" else [])


# Interactions (actions with 2+ people) get one panel per reference, labelled with the view it shows: groups do not
# rotate (concept spike 2026-12-04). The labels are the ANGLE axis keys.
VIEWS = ["front", "three_quarter", "side", "back", "above", "below"]
VIEW_LABEL = {"front": "front view", "three_quarter": "three-quarter view", "side": "side view",
              "back": "back view", "above": "view from above", "below": "view from below"}
VIEW_PANEL_LABEL = {v: f"a full-body {VIEW_LABEL[v]}" for v in VIEWS}
# POV: a panel's view is where the viewer looks (the same keys, so shots plan and copy them the same way).
POV_VIEW_LABEL = {"front": "eye level", "three_quarter": "eye level, turned", "side": "from the side",
                  "back": "they face away", "above": "looking down at them", "below": "looking up at them"}
POV_VIEW = {"front": "at eye level", "three_quarter": "at eye level, the people turned slightly",
            "side": "the people seen from the side", "back": "the people facing away from the viewer",
            "above": "looking down at the people from above", "below": "looking up at the people from below"}
# A POV shot's sentence on which way the people face, from its panel's view: (one person, two people). Without it
# (and with portraits) the back and looking-back views came out facing the camera (A/B 2026-12-06: 0/2 -> 2/2).
POV_FACING = {
    "front": ("the person faces the viewer", "the people face the viewer"),
    "three_quarter": ("the person is turned slightly away from the viewer",
                      "the people are turned slightly away from the viewer"),
    "side": ("the person is seen from the side, turned away from the viewer", "the people are seen from the side"),
    "back": ("the person faces away from the viewer, their back to the camera",
             "the people face away from the viewer, their backs to the camera"),
    "above": ("the viewer looks down at the person from above", "the viewer looks down at the people from above"),
    "below": ("the viewer looks up at the person from below", "the viewer looks up at the people from below"),
}
_VIEW_TAGS = [("from above", "above"), ("from below", "below"), ("from behind", "back"), ("from side", "side")]


def view_from_tags(tags: list[str], default: str = "three_quarter") -> str:
    """A reference's view from its tagger tags. The tagger reads above / below / behind / side; front and
    three-quarter it cannot tell apart, so those start as the default: three-quarter, or for POV front, i.e. eye
    level (the user relabels on the sheet page)."""
    return next((view for tag, view in _VIEW_TAGS if tag in tags), default)


def view_index(key: str) -> int | None:
    """A view panel's reference index (view3 -> 2), None for any other panel."""
    return int(key[4:]) - 1 if key.startswith("view") and key[4:].isdigit() else None


def mannequin_sex(concept_type: str, genders: str) -> str | None:
    """The sex of the (first) mannequin set: None is neutral."""
    if genders == "men":
        return "male"
    if genders == "women" or concept_type == "outfit":
        return "female"
    return None
NUMBER = {1: "one", 2: "two", 3: "three"}
# The spike (plan Task 17) compares mannequins with "a plain generic person": the wording lives here so it can swap it.
# Neutral on purpose: the spike's curvy mannequin gave every man its chest, and its earrings reached every shot.
MANNEQUIN = ("plain featureless grey mannequin", "smooth grey skin, no face, no hair, an average, neutral build, no jewelry")
MANNEQUINS = ("plain featureless grey mannequins",
              "smooth grey skin, no faces, no hair, average, neutral builds, no jewelry")
_BUILD = {"female": ("an average female build", "average female builds"),
          "male": ("a flat male chest, broad shoulders, an average male build",
                   "flat male chests, broad shoulders, average male builds")}


def mannequins(n: int, sex: str | None = None) -> str:
    noun, traits = MANNEQUIN if n == 1 else MANNEQUINS
    if sex:
        noun = noun.replace("grey mannequin", f"grey {sex} mannequin")
        traits = traits.replace("an average, neutral build" if n == 1 else "average, neutral builds",
                                _BUILD[sex][0 if n == 1 else 1])
    return f"{'a' if n == 1 else NUMBER[n]} {noun} ({traits})"


_OUTFIT_BODY = ("a full-body outfit reference: {m} wearing the outfit, standing upright with the arms slightly away "
                "from the body, the whole figure visible from head to toe")
OUTFIT_PANEL_SPEC = {
    "front": _OUTFIT_BODY + ", facing the viewer directly",
    "side": _OUTFIT_BODY + ", in an exact side profile view",
    "back": _OUTFIT_BODY + f", {BACK_VIEW}, showing the back of the outfit",
}
ACTION_PANEL_ANGLE = {
    "front": "seen from the front",
    "three_quarter": "seen from a three-quarter angle (camera turned 45 degrees)",
    "side": "seen exactly from the side",
}

# ---------- shot axes ----------


def _only(axis: dict[str, AxisValue], keys: list[str]) -> dict[str, AxisValue]:
    return {k: axis[k] for k in keys}


# A fixed setting (ConceptBible.setting) replaces the background axis: the place stays, its light varies.
SETTING_LIGHT = {v.key: v for v in (
    AxisValue("set_day", "", "during the day, in bright daylight", 0.25),
    AxisValue("set_evening", "", "in the evening, in warm golden light", 0.20),
    AxisValue("set_night", "night", "at night, lit by lamps and neon signs", 0.25),
    AxisValue("set_warm", "", "in warm, soft lighting", 0.15),
    AxisValue("set_dim", "", "in dim, moody lighting", 0.15),
)}
ACTION_VALUE = AxisValue("action", "", "")  # the action replaces the pose axis; prompts and captions use the trigger
# Outfits have no close-ups: there the gestures' extra weight only crowds the body framings (5 shots: 3 gestures for
# 2 face slots), so they weigh like any other pose.
_GESTURES = ("v_sign", "selfie", "hand_on_cheek")
OUTFIT_POSE = {k: AxisValue(v.key, v.tag, v.phrase, 1.0) if k in _GESTURES else v for k, v in POSE.items()}
OUTFIT_AXES = {"framing": _only(FRAMING, ["full_body", "cowboy_shot", "upper_body", "portrait"]),
               "angle": ANGLE, "pose": OUTFIT_POSE, "expression": EXPRESSION, "background": BACKGROUND}
# Actions: full body and upper body only. Spike 2026-12-04: a cowboy shot of a seated action is the full figure
# anyway, and zooming a finished full-body render to it changed nothing (upper body zooms worked).
ACTION_AXES = {"framing": _only(FRAMING, ["full_body", "upper_body"]),
               "angle": ANGLE, "pose": {"action": ACTION_VALUE}, "expression": EXPRESSION, "background": BACKGROUND}

_GROUP_SIZE = {"full_body": (1536, 1024), "cowboy_shot": (1536, 1024), "upper_body": (1344, 1152),
               "portrait": (1344, 1152)}


def shot_size(framing: str, people: int) -> tuple[int, int]:
    """Portrait canvases for one person (as character shots), landscape ones for groups."""
    return FRAMING_SIZE[framing] if people <= 1 else _GROUP_SIZE[framing]


def panel_size(key: str, people: int) -> tuple[int, int]:
    return (1024, 1536) if people <= 1 else (1536, 1024)


POV_SIZES = [(1152, 1536), (928, 1664), (1024, 1536), (1328, 1328), (1536, 1024), (1536, 1152), (1664, 928)]


def pov_size(size: tuple[int, int] | None, people: int) -> tuple[int, int]:
    """A POV keeps its reference's camera and crop: the canvas nearest the reference's shape (spike 2026-12-06: 3:4
    references at 1152x1536). Without a recorded size, as other concepts: portrait for one person, landscape for two."""
    if not size:
        return (1152, 1536) if people <= 1 else (1536, 1152)
    ratio = size[0] / size[1]
    return min(POV_SIZES, key=lambda s: abs(math.log(s[0] / s[1] / ratio)))
