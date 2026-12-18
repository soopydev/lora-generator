"""OpenPose-style stick figures for the shot plan, rendered in code (no pose library, no detector model).

Each body pose is a small 3D skeleton (18 COCO/OpenPose keypoints, units of roughly one head height,
x = the character's left, y = up, z = the direction the character faces). It is turned to the shot's camera
angle, projected, fitted to the shot's framing and drawn the way OpenPose draws a body (coloured limbs on black).
Qwen-Image-2.1 can take such a skeleton as a reference image and follow its pose (see spike notes).
"""
from __future__ import annotations

import math

from PIL import Image, ImageDraw

from .vocab import FACE_FRAMINGS, FRAMING_SIZE

KEYPOINTS = [
    "nose", "neck", "r_shoulder", "r_elbow", "r_wrist", "l_shoulder", "l_elbow", "l_wrist",
    "r_hip", "r_knee", "r_ankle", "l_hip", "l_knee", "l_ankle", "r_eye", "l_eye", "r_ear", "l_ear",
]
_I = {name: i for i, name in enumerate(KEYPOINTS)}

# OpenPose body drawing: limb pairs and the 18 standard colours (as in controlnet_aux's draw_bodypose)
LIMBS = [(1, 2), (1, 5), (2, 3), (3, 4), (5, 6), (6, 7), (1, 8), (8, 9), (9, 10), (1, 11), (11, 12), (12, 13),
         (1, 0), (0, 14), (14, 16), (0, 15), (15, 17)]
COLORS = [(255, 0, 0), (255, 85, 0), (255, 170, 0), (255, 255, 0), (170, 255, 0), (85, 255, 0), (0, 255, 0),
          (0, 255, 85), (0, 255, 170), (0, 255, 255), (0, 170, 255), (0, 85, 255), (0, 0, 255), (85, 0, 255),
          (170, 0, 255), (255, 0, 255), (255, 0, 85), (255, 0, 170)]

Point = tuple[float, float, float]

_STANDING: dict[str, Point] = {
    "nose": (0, 6.9, 0.3), "neck": (0, 6.2, 0), "r_eye": (-0.2, 7.05, 0.25), "l_eye": (0.2, 7.05, 0.25),
    "r_ear": (-0.4, 6.95, -0.05), "l_ear": (0.4, 6.95, -0.05),
    "r_shoulder": (-0.9, 6.1, 0), "r_elbow": (-1.0, 4.8, 0), "r_wrist": (-1.05, 3.6, 0.1),
    "l_shoulder": (0.9, 6.1, 0), "l_elbow": (1.0, 4.8, 0), "l_wrist": (1.05, 3.6, 0.1),
    "r_hip": (-0.5, 3.6, 0), "r_knee": (-0.5, 1.9, 0.05), "r_ankle": (-0.5, 0.2, 0),
    "l_hip": (0.5, 3.6, 0), "l_knee": (0.5, 1.9, 0.05), "l_ankle": (0.5, 0.2, 0),
}
_HEAD = ("nose", "neck", "r_eye", "l_eye", "r_ear", "l_ear")


def _pose(base: dict[str, Point] | None = None, shift: Point = (0, 0, 0), **joints: Point) -> list[Point]:
    pts = dict(base or _STANDING) | joints
    return [(pts[k][0] + shift[0], pts[k][1] + shift[1], pts[k][2] + shift[2]) for k in KEYPOINTS]


def _moved(names: tuple[str, ...], d: Point) -> dict[str, Point]:
    return {n: (_STANDING[n][0] + d[0], _STANDING[n][1] + d[1], _STANDING[n][2] + d[2]) for n in names}


_UPPER = _HEAD + ("r_shoulder", "l_shoulder")
_SITTING = dict(_STANDING) | _moved(_UPPER, (0, -1.2, 0)) | {
    "r_elbow": (-1.0, 3.7, 0.4), "r_wrist": (-0.65, 2.65, 1.2), "l_elbow": (1.0, 3.7, 0.4), "l_wrist": (0.65, 2.65, 1.2),
    "r_hip": (-0.5, 2.4, 0), "r_knee": (-0.5, 2.4, 1.6), "r_ankle": (-0.5, 0.3, 1.6),
    "l_hip": (0.5, 2.4, 0), "l_knee": (0.5, 2.4, 1.6), "l_ankle": (0.5, 0.3, 1.6)}
_LEAN = dict(_STANDING) | _moved(_HEAD, (0, -0.35, 1.0)) | _moved(("r_shoulder", "l_shoulder"), (0, -0.3, 0.8)) | {
    "r_elbow": (-0.95, 4.8, 1.1), "r_wrist": (-0.8, 3.8, 1.4), "l_elbow": (0.95, 4.8, 1.1), "l_wrist": (0.8, 3.8, 1.4)}
_TORSO_UP = _HEAD + ("r_shoulder", "l_shoulder", "r_elbow", "l_elbow", "r_wrist", "l_wrist")


def _rotated(names: tuple[str, ...], pivot: Point, degrees: float, plane: str) -> dict[str, Point]:
    """Standing joints turned around pivot. plane "xy": positive tilts towards the character's left (+x);
    "yz": positive bends forward (+z)."""
    t = math.radians(degrees)
    c, s = math.cos(t), math.sin(t)
    out = {}
    for n in names:
        x, y, z = (_STANDING[n][i] - pivot[i] for i in range(3))
        if plane == "xy":
            x, y = x * c + y * s, -x * s + y * c
        else:
            z, y = z * c + y * s, -z * s + y * c
        out[n] = (x + pivot[0], y + pivot[1], z + pivot[2])
    return out


def _hanging_arms(pts: dict[str, Point]) -> dict[str, Point]:
    """Arms hanging straight down from wherever the shoulders are."""
    out = dict(pts)
    for side in ("r", "l"):
        x, y, z = pts[f"{side}_shoulder"]
        out[f"{side}_elbow"], out[f"{side}_wrist"] = (x, y - 1.2, z), (x, y - 2.4, z)
    return out


_HIP = (0, 3.6, 0)
_KNEEL = dict(_STANDING) | _moved(_TORSO_UP, (0, -1.75, 0)) | {
    "r_hip": (-0.5, 1.85, 0), "l_hip": (0.5, 1.85, 0), "r_knee": (-0.5, 0.15, 0.1), "l_knee": (0.5, 0.15, 0.1),
    "r_ankle": (-0.5, 0.1, -1.6), "l_ankle": (0.5, 0.1, -1.6)}
_SQUAT = dict(_STANDING) | _moved(_UPPER, (0, -2.7, 0.5)) | {
    "r_hip": (-0.5, 1.0, -0.5), "l_hip": (0.5, 1.0, -0.5), "r_knee": (-0.6, 1.8, 0.9), "l_knee": (0.6, 1.8, 0.9),
    "r_ankle": (-0.5, 0.2, 0.1), "l_ankle": (0.5, 0.2, 0.1), "r_elbow": (-0.8, 2.2, 1.0), "l_elbow": (0.8, 2.2, 1.0),
    "r_wrist": (-0.4, 1.2, 1.6), "l_wrist": (0.4, 1.2, 1.6)}
_HUG_KNEES = dict(_STANDING) | _moved(_UPPER, (0, -3.3, 0.1)) | {
    "r_hip": (-0.5, 0.3, 0), "l_hip": (0.5, 0.3, 0), "r_knee": (-0.4, 1.6, 1.0), "l_knee": (0.4, 1.6, 1.0),
    "r_ankle": (-0.35, 0.2, 1.5), "l_ankle": (0.35, 0.2, 1.5), "r_elbow": (-0.9, 1.9, 0.9), "l_elbow": (0.9, 1.9, 0.9),
    "r_wrist": (-0.15, 1.5, 1.6), "l_wrist": (0.15, 1.5, 1.6)}
_LEAN_BACK = dict(_STANDING) | _moved(_UPPER, (0, -3.7, -1.0)) | {
    "r_hip": (-0.5, 0.3, 0), "l_hip": (0.5, 0.3, 0), "r_knee": (-0.5, 0.45, 1.6), "l_knee": (0.5, 0.45, 1.6),
    "r_ankle": (-0.5, 0.2, 3.3), "l_ankle": (0.5, 0.2, 3.3), "r_elbow": (-1.0, 1.4, -1.4), "l_elbow": (1.0, 1.4, -1.4),
    "r_wrist": (-1.0, 0.3, -1.8), "l_wrist": (1.0, 0.3, -1.8)}
_BENT_OVER = _hanging_arms(dict(_STANDING) | _rotated(_TORSO_UP, _HIP, 75, "yz"))
_SIDE_LEAN = dict(_STANDING) | _rotated(_TORSO_UP, _HIP, -20, "xy")

POSES: dict[str, list[Point]] = {
    "standing": _pose(),
    "walking": _pose(r_knee=(-0.45, 1.95, 0.35), r_ankle=(-0.45, 0.25, 0.65), l_knee=(0.45, 1.9, -0.25),
                     l_ankle=(0.45, 0.35, -0.75), r_elbow=(-1.0, 4.85, -0.3), r_wrist=(-1.0, 3.7, -0.55),
                     l_elbow=(1.0, 4.85, 0.3), l_wrist=(1.0, 3.75, 0.6)),
    "running": _pose(_STANDING | _moved(_HEAD, (0, 0, 0.45)) | _moved(("r_shoulder", "l_shoulder"), (0, 0, 0.3)),
                     r_knee=(-0.45, 2.7, 1.1), r_ankle=(-0.45, 1.4, 0.75), l_knee=(0.45, 1.9, -0.6),
                     l_ankle=(0.45, 1.3, -1.6), r_elbow=(-0.95, 5.0, -0.6), r_wrist=(-0.9, 5.5, -0.15),
                     l_elbow=(0.95, 5.1, 0.6), l_wrist=(0.85, 5.8, 1.0)),
    "sitting": _pose(_SITTING),
    "arms_crossed": _pose(r_elbow=(-0.85, 4.9, 0.45), r_wrist=(0.45, 5.2, 0.55),
                          l_elbow=(0.85, 4.9, 0.45), l_wrist=(-0.45, 5.0, 0.55)),
    "hand_on_hip": _pose(r_elbow=(-1.55, 4.7, 0.05), r_wrist=(-0.65, 3.85, 0.15)),
    "waving": _pose(r_elbow=(-1.45, 6.4, 0.1), r_wrist=(-1.55, 7.7, 0.15)),
    "leaning_forward": _pose(_LEAN),
    "holding_cup": _pose(r_elbow=(-1.0, 4.9, 0.25), r_wrist=(-0.35, 5.45, 0.7)),
    "jumping": _pose(shift=(0, 1.0, 0), r_knee=(-0.55, 2.4, 0.7), r_ankle=(-0.55, 1.2, 0.1), l_knee=(0.55, 2.4, 0.7),
                     l_ankle=(0.55, 1.2, 0.1), r_elbow=(-1.35, 7.0, 0.05), r_wrist=(-1.5, 8.2, 0.1),
                     l_elbow=(1.35, 7.0, 0.05), l_wrist=(1.5, 8.2, 0.1)),
    # art-guide poses (design 2026-12-04); the planner only shows each from the angles in vocab.POSE_LIMITS
    "arms_up": _pose(r_elbow=(-1.0, 7.3, 0), r_wrist=(-0.5, 8.5, 0.05), l_elbow=(1.0, 7.3, 0), l_wrist=(0.5, 8.5, 0.05)),
    "hands_on_hips": _pose(r_elbow=(-1.55, 4.7, 0.05), r_wrist=(-0.65, 3.85, 0.15),
                           l_elbow=(1.55, 4.7, 0.05), l_wrist=(0.65, 3.85, 0.15)),
    "arms_behind_back": _pose(r_elbow=(-1.0, 4.9, -0.4), r_wrist=(-0.2, 3.9, -0.7),
                              l_elbow=(1.0, 4.9, -0.4), l_wrist=(0.2, 3.9, -0.7)),
    "contrapposto": _pose(r_hip=(-0.7, 3.75, 0), l_hip=(0.3, 3.45, 0), r_knee=(-0.6, 1.9, 0.05),
                          r_ankle=(-0.35, 0.2, 0), l_knee=(0.4, 1.85, 0.35), l_ankle=(0.6, 0.3, -0.1),
                          r_shoulder=(-0.9, 6.0, 0), l_shoulder=(0.9, 6.2, 0)),
    "crossed_legs": _pose(r_knee=(-0.05, 1.9, 0.15), r_ankle=(0.3, 0.2, 0.1),
                          l_knee=(0.05, 1.9, -0.05), l_ankle=(-0.2, 0.2, -0.05)),
    "kneeling": _pose(_KNEEL),
    "squatting": _pose(_SQUAT),
    "hugging_knees": _pose(_HUG_KNEES),
    "leaning_back": _pose(_LEAN_BACK),
    "reaching": _pose(r_elbow=(-2.2, 6.1, 0.1), r_wrist=(-3.4, 6.2, 0.2)),
    "bent_over": _pose(_BENT_OVER),
    "side_lean": _pose(_SIDE_LEAN),
}
# Prompt-only poses: "looking_back" is a head turn a stick figure cannot express, and a "lying" figure is a flat line
# on a portrait canvas that the model ignored in 6/6 renders (pose experiment, spike notes). The art-guide gestures
# (v_sign, selfie, hand_on_cheek) are hand poses in face framings, too small for a body skeleton.

# Poses the sheet panel already shows: the panel is the better reference for these.
_PANEL_POSES = {"standing"}

# camera yaw around the character, degrees (above/below: three-quarter, the wording sets the camera height)
_YAW = {"front": 0, "three_quarter": 40, "side": 90, "back": 180, "above": 30, "below": 30}


def project(points: list[Point], angle: str) -> list[tuple[float, float] | None]:
    """Screen (x right, y down) per keypoint; None where the camera cannot see it (e.g. the face from behind)."""
    t = math.radians(_YAW[angle])
    c, s = math.cos(t), math.sin(t)
    out: list[tuple[float, float] | None] = []
    for name, (x, y, z) in zip(KEYPOINTS, points):
        depth = -x * s + z * c  # towards the camera
        hidden = (name in ("nose", "r_eye", "l_eye") and c < -0.2) \
            or (name in ("r_eye", "l_eye") and depth < -0.15) \
            or (name in ("r_ear", "l_ear") and depth < -0.3)
        out.append(None if hidden else (x * c + z * s, -y))
    return out


def _bottom_cut(points: list[Point], framing: str) -> float | None:
    """Body height (y) where the framing ends; None = the whole figure."""
    y = {n: p[1] for n, p in zip(KEYPOINTS, points)}
    if framing == "cowboy_shot":
        return (y["r_hip"] + y["l_hip"] + y["r_knee"] + y["l_knee"]) / 4  # mid-thigh
    if framing == "upper_body":
        return (y["r_hip"] + y["l_hip"]) / 2 - 0.3
    return None


def render_pose(pose: str, angle: str, framing: str) -> Image.Image:
    w, h = FRAMING_SIZE[framing]
    points = POSES[pose]
    screen = project(points, angle)
    cut = _bottom_cut(points, framing)
    visible = [p for p in screen if p is not None and (cut is None or -p[1] >= cut)]
    xs, ys = [p[0] for p in visible], [p[1] for p in visible]
    top = min(ys) - 0.6
    bottom = (-cut) if cut is not None else max(ys) + 0.4
    span_x = max(max(xs) - min(xs), 0.5)
    scale = min(h * (0.92 if cut is None else 0.96) / (bottom - top), w * 0.85 / span_x)
    off_x = w / 2 - (min(xs) + max(xs)) / 2 * scale
    off_y = (h * 0.04) - top * scale if cut is None else h - bottom * scale  # crops: the cut is the bottom edge
    px = [None if p is None else (p[0] * scale + off_x, p[1] * scale + off_y) for p in screen]

    img = Image.new("RGB", (w, h), (0, 0, 0))
    draw = ImageDraw.Draw(img)
    stick = max(4, round(4 * h / 512))
    for i, (a, b) in enumerate(LIMBS):
        if px[a] is not None and px[b] is not None:
            draw.line([px[a], px[b]], fill=tuple(int(v * 0.6) for v in COLORS[i]), width=2 * stick)
    for i, p in enumerate(px):
        if p is not None:
            draw.ellipse([p[0] - stick, p[1] - stick, p[0] + stick, p[1] + stick], fill=COLORS[i])
    return img


def has_skeleton(pose: str, framing: str) -> bool:
    """Whether a shot gets a pose guide: not where the pose is hidden (face framings), already shown by the sheet
    panel (standing), or not expressible as a stick figure."""
    return framing not in FACE_FRAMINGS and pose in POSES and pose not in _PANEL_POSES


def skeleton_for(pose: str, angle: str, framing: str) -> Image.Image | None:
    """The pose guide for a shot, or None where it cannot help (see has_skeleton)."""
    return render_pose(pose, angle, framing) if has_skeleton(pose, framing) else None
