"""Fixed vocabularies: variation axes for dataset shots and sheet panels."""
from dataclasses import dataclass


@dataclass(frozen=True)
class AxisValue:
    key: str
    tag: str     # booru tag(s), comma-separated, may be empty
    phrase: str  # natural-language phrase for the generation prompt
    weight: float = 1.0


def _axis(*values: AxisValue) -> dict[str, AxisValue]:
    return {v.key: v for v in values}


FRAMING = _axis(
    AxisValue("full_body", "full body", "full body shot, the whole figure from head to feet is visible", 0.30),
    AxisValue("cowboy_shot", "cowboy shot", "cowboy shot, framed from mid-thigh up", 0.15),
    AxisValue("upper_body", "upper body", "upper body shot, framed from the waist up", 0.15),
    AxisValue("portrait", "portrait", "portrait, framed from the chest up", 0.25),
    AxisValue("close_up", "close-up", "extreme close-up of the face: only the head and the top of the shoulders are in frame, the face fills most of the image", 0.15),
)
ANGLE = _axis(
    AxisValue("front", "", "facing the viewer", 0.30),
    AxisValue("three_quarter", "", "body and head turned 45 degrees (three-quarter view), one side of the face clearly more visible", 0.25),
    AxisValue("side", "from side", "exact side profile: body and face turned 90 degrees, we see the character from the side", 0.15),
    AxisValue("back", "from behind", "seen from directly behind: the character's back and the back of the head face the viewer, the face is not visible", 0.10),
    AxisValue("above", "from above", "camera high above looking down at the character", 0.10),
    AxisValue("below", "from below", "camera low looking up at the character", 0.10),
)
POSE = _axis(
    # standing and looking back weigh more: with the gestures they are the poses portraits and close-ups can show.
    # Pose counts are apportioned before the framings are dealt; a sweep over 1-100 shots (3 seeds) found these the
    # lightest weights that always leave the face framings enough poses (3 / 2 failed at 27 shots).
    AxisValue("standing", "standing", "standing naturally", 3.5),
    AxisValue("sitting", "sitting", "sitting down"),
    AxisValue("walking", "walking", "walking"),
    AxisValue("running", "running", "running"),
    AxisValue("arms_crossed", "crossed arms", "with arms crossed"),
    AxisValue("hand_on_hip", "hand on own hip", "with one hand on the hip"),  # the tagger's tag (tools/tag_check.py)
    AxisValue("waving", "waving", "waving a hand"),
    AxisValue("looking_back", "looking back", "looking back over the shoulder", 2.5),
    AxisValue("leaning_forward", "leaning forward", "leaning forward"),
    AxisValue("holding_cup", "holding cup", "holding a cup"),
    AxisValue("jumping", "jumping", "jumping in the air"),
    # art-guide poses (design 2026-12-04); where each may be planned: POSE_LIMITS
    AxisValue("arms_up", "arms up", "with both arms raised straight up above the head, stretching"),
    AxisValue("hands_on_hips", "hands on own hips", "with both hands on the hips"),
    AxisValue("arms_behind_back", "arms behind back", "with both arms behind the back, the hands clasped behind"),
    AxisValue("contrapposto", "contrapposto", "standing in contrapposto: the weight on one leg, the hip shifted to "
                                              "that side, the other knee relaxed"),
    AxisValue("crossed_legs", "standing, crossed legs", "standing with one leg crossed in front of the other"),
    AxisValue("kneeling", "kneeling", "kneeling on the ground, both knees on the floor"),
    AxisValue("squatting", "squatting", "squatting low with the knees deeply bent"),
    AxisValue("hugging_knees", "hugging own legs, knees up", "sitting on the ground hugging the knees to the chest"),
    AxisValue("leaning_back", "arm support, leaning back", "sitting on the ground leaning back on both hands, the arms "
                                                           "straight behind the body"),
    AxisValue("reaching", "outstretched arm, reaching", "reaching out with one arm stretched out to the side"),
    AxisValue("bent_over", "bent over", "bending forward at the hips, the upper body leaning down"),
    AxisValue("side_lean", "leaning to the side", "leaning the upper body to one side"),
    AxisValue("v_sign", "v", "making a peace sign (V sign) with one hand near the face", 1.5),
    AxisValue("selfie", "selfie, holding phone", "taking a selfie, holding a phone up in one hand", 1.5),
    AxisValue("hand_on_cheek", "hand on own cheek", "resting one hand on the cheek", 1.5),
)
EXPRESSION = _axis(
    AxisValue("neutral", "closed mouth", "calm neutral expression with a closed mouth", 2),
    AxisValue("smile", "smile", "gentle smile", 3),
    AxisValue("laughing", "laughing, open mouth", "laughing with a wide open mouth"),
    AxisValue("angry", "angry", "clearly angry expression: furrowed brows, frowning mouth, glaring"),
    AxisValue("sad", "sad", "clearly sad expression: downturned mouth, teary eyes"),
    AxisValue("surprised", "surprised, open mouth", "clearly surprised expression: wide eyes, open mouth"),
    AxisValue("blush", "blush", "blushing shyly with red cheeks"),
    AxisValue("eyes_closed", "closed eyes, smile", "eyes closed with a gentle smile"),
)
BACKGROUND = _axis(
    AxisValue("white", "simple background, white background", "on a plain white background", 0.20),
    AxisValue("color", "simple background", "on a plain pastel-colored background", 0.15),
    AxisValue("room", "indoors, room", "inside a cozy room", 0.15),
    AxisValue("cafe", "indoors, cafe", "inside a cafe", 0.10),
    AxisValue("street", "outdoors, city, street", "on a city street during the day", 0.15),
    AxisValue("park", "outdoors, park, tree, day", "in a park with trees on a sunny day", 0.15),
    AxisValue("night", "outdoors, night, city lights", "outdoors at night with city lights", 0.10),
)

AXES: dict[str, dict[str, AxisValue]] = {
    "framing": FRAMING,
    "angle": ANGLE,
    "pose": POSE,
    "expression": EXPRESSION,
    "background": BACKGROUND,
}
AXIS_ORDER = list(AXES)

# Framings where the pose is not visible, so it is not tagged.
FACE_FRAMINGS = {"portrait", "close_up"}
# Poses a close-up still shows, so its prompt names them: a look back over the shoulder, and the hand gestures.
CLOSE_UP_POSES = {"looking_back", "v_sign", "selfie", "hand_on_cheek"}

# A row is invalid if it matches every item of any rule.
INCOMPATIBLE: list[dict[str, str]] = [
    {"framing": "close_up", "angle": "back"},
    {"framing": "portrait", "angle": "back"},
    {"pose": "waving", "angle": "back"},  # waving is aimed at the viewer; from behind it twists the body
    # validation spike 3: a flat stick figure cannot show depth poses head-on (they read as standing), and some
    # poses are invisible from behind; the planner puts these poses on side / three-quarter shots instead
    {"pose": "leaning_forward", "angle": "front"},
    {"pose": "leaning_forward", "angle": "back"},
    {"pose": "walking", "angle": "front"},
    {"pose": "walking", "angle": "back"},
    {"pose": "sitting", "angle": "back"},
    {"pose": "arms_crossed", "angle": "back"},
    {"pose": "holding_cup", "angle": "back"},
    # validation spike 4: leg poses cannot be seen in an upper-body crop (they come out standing)
    {"pose": "walking", "framing": "upper_body"},
    {"pose": "running", "framing": "upper_body"},
    {"pose": "jumping", "framing": "upper_body"},
    # user feedback: plans must only ask for what the framing can show. Portraits (chest up) cannot show leg or
    # hip poses; close-ups show only the head, so only a standing pose or a look over the shoulder.
    *({"framing": "portrait", "pose": p} for p in ("walking", "running", "jumping", "sitting", "hand_on_hip")),
    *({"framing": "close_up", "pose": p} for p in ("walking", "running", "jumping", "sitting", "hand_on_hip",
                                                   "arms_crossed", "leaning_forward", "waving", "holding_cup")),
]

# Where each art-guide pose may be planned: (allowed angles, allowed framings). Starting guesses from the design,
# confirmed or tightened by the GPU spike (spike notes, "Art-guide vocabulary"). Expanded into INCOMPATIBLE below.
# Tuples, so tightening one pose never changes another. Full body only where a crop breaks the stick figure (batch A
# review): a cowboy crop of leaning back cuts away the hips and supporting hands, a bent-over torso becomes a thin
# bar, and a reaching arm makes every crop width-bound, leaving the top of the frame empty.
_ALL_ANGLES = tuple(ANGLE)
_BODY = ("full_body", "cowboy_shot", "upper_body")
_FULL = ("full_body",)
_LOW = ("three_quarter", "side", "above", "below")  # floor poses: from the front or back they read as standing
_FACE = ("upper_body", "portrait", "close_up")
POSE_LIMITS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "arms_up": (_ALL_ANGLES, _BODY),
    "hands_on_hips": (tuple(a for a in ANGLE if a != "back"), _BODY),
    "arms_behind_back": (("three_quarter", "side", "back"), _BODY),
    "contrapposto": (("front", "three_quarter"), ("full_body", "cowboy_shot")),  # spike: from behind it read as standing
    "crossed_legs": (("front", "three_quarter"), _FULL),
    "kneeling": (_LOW, _FULL),
    "squatting": (_LOW, _FULL),
    "hugging_knees": (_LOW, _FULL),
    "leaning_back": (_LOW, _FULL),
    "reaching": (("front", "three_quarter", "back"), _FULL),
    "bent_over": (("three_quarter", "side"), _FULL),
    "side_lean": (("front", "three_quarter", "back"), ("full_body", "cowboy_shot")),
    "v_sign": (tuple(a for a in ANGLE if a != "back"), _FACE),
    "selfie": (tuple(a for a in ANGLE if a not in ("back", "side")), _FACE),
    "hand_on_cheek": (tuple(a for a in ANGLE if a != "back"), _FACE),
}
INCOMPATIBLE += [
    *({"pose": p, "angle": a} for p, (angles, _) in POSE_LIMITS.items() for a in ANGLE if a not in angles),
    *({"pose": p, "framing": f} for p, (_, framings) in POSE_LIMITS.items() for f in FRAMING if f not in framings),
]

# Rules that need a condition the plain dicts above cannot express.
INCOMPATIBLE_IF = [
    # user feedback ("a smiling shot from behind"): from behind the face is hidden, so no expression is planned -
    # except when she looks back over her shoulder at the viewer
    lambda r: r.get("angle") == "back" and r.get("pose") != "looking_back" and r.get("expression") not in (None, "neutral"),
]

FRAMING_SIZE = {
    "full_body": (1024, 1536),
    "cowboy_shot": (1024, 1536),
    "upper_body": (1152, 1344),
    "portrait": (1152, 1344),
    "close_up": (1280, 1280),
}

PANEL_KEYS = ["front", "three_quarter", "side", "back", "face_front", "face_three_quarter"]
PANEL_LABEL = {
    "front": "a full-body front view",
    "three_quarter": "a full-body three-quarter view",
    "side": "a full-body side view",
    "back": "a full-body back view",
    "face_front": "a front close-up of the face",
    "face_three_quarter": "a three-quarter close-up of the face",
}
# Art guides (design 2026-12-04): a turned view must agree with the front in every length and seam height.
# Batch C review: says the view changes, so it does not pull a back view round to the front it names; and it only
# continues straps the front shows (naming straps, ties or closures outright invents them).
MATCH_VIEW = ("only the view changes: the garment lengths, hem, waist and seam heights stay the same, and any straps, "
              "ties or belts shown there continue around the body to where they fasten.")
MATCH_FRONT = "Compared with {front}, " + MATCH_VIEW
# Untested new wording, after the male back panels' "its back to the viewer" (real run 2026-12-04); the spike
# (plan Task 11) scores it.
BACK_VIEW = "seen directly from behind, with the back turned to the viewer, the face and front not visible"
_TURNAROUND = "a full-body character turnaround reference, standing upright in a neutral pose, arms relaxed at the sides, the entire body visible from head to toe"
PANEL_SPEC = {
    "front": f"{_TURNAROUND}, facing the viewer directly",
    "three_quarter": f"{_TURNAROUND}, body and head turned 45 degrees to the viewer's left (three-quarter view) so one side of the face and body is clearly more visible",
    "side": f"{_TURNAROUND}, in an exact side profile view",
    "back": f"{_TURNAROUND}, {BACK_VIEW}, showing the back of the hair and outfit",
    "face_front": "a head-and-shoulders close-up portrait: only the head, neck and top of the shoulders are in frame and the face fills most of the image, facing the viewer directly, neutral expression",
    "face_three_quarter": "a head-and-shoulders close-up portrait: only the head, neck and top of the shoulders are in frame and the face fills most of the image, head turned 45 degrees (three-quarter view), neutral expression",
}
PANEL_SIZE = {
    "front": (1024, 1536),
    "three_quarter": (1024, 1536),
    "side": (1024, 1536),
    "back": (1024, 1536),
    "face_front": (1280, 1280),
    "face_three_quarter": (1280, 1280),
}
_BASE = dict(pose="standing", expression="neutral", background="white")
PANEL_AS_SHOT = {
    "front": dict(framing="full_body", angle="front", **_BASE),
    "three_quarter": dict(framing="full_body", angle="three_quarter", **_BASE),
    "side": dict(framing="full_body", angle="side", **_BASE),
    "back": dict(framing="full_body", angle="back", **_BASE),
    "face_front": dict(framing="close_up", angle="front", **_BASE),
    "face_three_quarter": dict(framing="close_up", angle="three_quarter", **_BASE),
}
# Order in which approved panels are added to the dataset (capped by RunOptions.sheet_cap).
SHEET_DATASET_PRIORITY = ["front", "back", "three_quarter", "face_front", "side", "face_three_quarter"]

# New looks go at the end: the test grid picks the first one a project did not train on (lora_grid._untrained).
DEFAULT_ALT_OUTFITS = ["hoodie, jeans", "pajamas", "school uniform", "one-piece swimsuit", "black dress",
                       "winter coat, scarf", "leather jacket, jeans", "turtleneck, pants", "overalls"]  # kimono: 0/3 in the spike
DEFAULT_ALT_STYLES = ["watercolor (medium)", "sketch", "flat color", "oil painting (medium)"]

# An imported image's axis value when its tags name none (front and three-quarter views have no tag of their own).
UNKNOWN = "unknown"
