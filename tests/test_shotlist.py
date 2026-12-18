import random
from collections import Counter

import pytest

from chargen.models import Project, RunOptions
from chargen.shotlist import add_fill_shot, apportion, generate_shots, is_incompatible
from chargen.vocab import AXES, POSE_LIMITS


def test_apportion_matches_weights_exactly():
    keys = apportion(list(AXES["framing"].values()), 40)
    assert Counter(keys) == {"full_body": 12, "cowboy_shot": 6, "upper_body": 6, "portrait": 10, "close_up": 6}


def test_apportion_total_is_n_for_awkward_sizes():
    for n in (1, 7, 23, 100):
        assert len(apportion(list(AXES["pose"].values()), n)) == n


def test_generation_is_deterministic_per_seed():
    a = generate_shots(RunOptions(seed=3))
    b = generate_shots(RunOptions(seed=3))
    c = generate_shots(RunOptions(seed=4))
    assert a == b
    assert a != c
    assert [s.id for s in a][:2] == ["s001", "s002"]


def _min_repeat(shots) -> int:
    """Lowest possible max repeat of a pose+angle pair: each angle's shots spread over the poses allowed with it."""
    import math
    allowed = {a: sum(not is_incompatible({"pose": p, "angle": a}) for p in AXES["pose"]) for a in AXES["angle"]}
    return max(math.ceil(c / allowed[a]) for a, c in Counter(s.angle for s in shots).items())


@pytest.mark.parametrize("seed", range(5))
def test_rows_are_valid_and_unique(seed):
    shots = generate_shots(RunOptions(seed=seed, shot_count=40))
    rows = [s.model_dump() for s in shots]
    assert not any(is_incompatible(r) for r in rows)
    pairs = Counter((s.pose, s.angle) for s in shots)
    assert max(pairs.values()) == _min_repeat(shots)
    assert Counter(s.framing for s in shots)["portrait"] == 10  # repair keeps counts


def test_outfit_and_style_variation():
    fixed = generate_shots(RunOptions())
    assert all(s.outfit is None and s.style is None for s in fixed)
    varied = generate_shots(RunOptions(outfit_mode="varied", style_mode="varied"))
    assert sum(s.outfit is not None for s in varied) == 14  # round(40 * 0.35)
    assert sum(s.style is not None for s in varied) == 12   # round(40 * 0.30)


def test_add_fill_shot_uses_requested_value_and_next_id():
    p = Project(name="d", shots=generate_shots(RunOptions(shot_count=5)))
    s = add_fill_shot(p, "angle", "back", random.Random(0))
    assert s.id == "s006" and s.angle == "back"
    assert p.shots[-1] is s
    assert not is_incompatible(s.model_dump())


@pytest.mark.parametrize("n", [60, 100])
@pytest.mark.parametrize("seed", range(5))
def test_large_lists_are_valid_with_minimal_duplicates(n, seed):

    shots = generate_shots(RunOptions(seed=seed, shot_count=n))
    assert not any(is_incompatible(s.model_dump()) for s in shots)
    for axis in AXES:  # repair must keep every axis distribution exactly
        assert Counter(getattr(s, axis) for s in shots) == Counter(apportion(list(AXES[axis].values()), n))
    bound = _min_repeat(shots) + 1  # a lower bound; with every pose's share also fixed it is not always reachable
    assert max(Counter((s.pose, s.angle) for s in shots).values()) <= bound


def test_tiny_lists_and_extreme_shares():
    assert len(generate_shots(RunOptions(shot_count=1))) == 1
    assert all(s.outfit is None for s in generate_shots(RunOptions(outfit_mode="varied", alt_outfit_share=0)))
    assert all(s.outfit is None for s in generate_shots(RunOptions(outfit_mode="varied", alt_outfits=[])))
    full = generate_shots(RunOptions(outfit_mode="varied", alt_outfit_share=1))
    # clothing is not visible in face close-ups, so those never get an alternate outfit
    assert all((s.outfit is not None) == (s.framing != "close_up") for s in full)


def test_style_picks_do_not_depend_on_outfit_mode():
    a = generate_shots(RunOptions(seed=1, style_mode="varied"))
    b = generate_shots(RunOptions(seed=1, style_mode="varied", outfit_mode="varied"))
    assert [s.style for s in a] == [s.style for s in b]


def test_waving_from_behind_is_never_planned():
    assert is_incompatible({"angle": "back", "pose": "waving"})


@pytest.mark.parametrize("pose,angle", [("leaning_forward", "front"), ("leaning_forward", "back"), ("walking", "front"),
                                        ("walking", "back"), ("sitting", "back"), ("arms_crossed", "back"),
                                        ("holding_cup", "back")])
def test_poses_a_stick_figure_cannot_show_from_that_side_are_never_planned(pose, angle):
    # validation spike 3: depth poses seen head-on read as standing; some poses are invisible from behind
    assert is_incompatible({"pose": pose, "angle": angle})
    assert not is_incompatible({"pose": pose, "angle": "side"})


@pytest.mark.parametrize("pose", ["walking", "running", "jumping"])
def test_leg_poses_are_not_planned_where_the_legs_are_cropped(pose):
    # validation spike 4: an upper-body "jumping" shot is just a torso stick figure and came out standing
    assert is_incompatible({"framing": "upper_body", "pose": pose})
    assert not is_incompatible({"framing": "cowboy_shot", "pose": pose, "angle": "side"})


def test_plans_only_show_what_the_shot_can_show():
    # user feedback: "a smiling shot when it's a from behind view"; leg poses in portraits; lying never worked
    from chargen.vocab import AXES as _AXES
    assert "lying" not in _AXES["pose"]
    assert is_incompatible({"angle": "back", "expression": "smile", "pose": "standing"})
    assert not is_incompatible({"angle": "back", "expression": "smile", "pose": "looking_back"})  # face turned to us
    assert not is_incompatible({"angle": "back", "expression": "neutral", "pose": "standing"})
    for pose in ("walking", "running", "jumping", "sitting", "hand_on_hip"):
        assert is_incompatible({"framing": "portrait", "pose": pose})
        assert is_incompatible({"framing": "close_up", "pose": pose})
    for pose in ("arms_crossed", "leaning_forward"):
        assert not is_incompatible({"framing": "portrait", "pose": pose})
        assert is_incompatible({"framing": "close_up", "pose": pose})
    for seed in range(10):
        for n in (40, 100):
            assert not any(is_incompatible(s.model_dump()) for s in generate_shots(RunOptions(seed=seed, shot_count=n)))


def test_action_plans_pin_the_pose_and_spread_framing_angle_pairs():
    from collections import Counter
    from chargen.concept_vocab import ACTION_AXES
    from chargen.models import RunOptions
    from chargen.shotlist import generate_shots
    shots = generate_shots(RunOptions(shot_count=18, seed=3), axes=ACTION_AXES, pair=("framing", "angle"))
    assert len(shots) == 18 and {s.pose for s in shots} == {"action"}
    assert {s.framing for s in shots} <= set(ACTION_AXES["framing"])
    # framing weights 30/15 give full body 12 of 18 shots over 6 angles, the front angle the most: repeats are
    # unavoidable, but spread out
    assert max(Counter((s.framing, s.angle) for s in shots).values()) <= 3


def test_outfit_plans_never_use_close_ups():
    from chargen.concept_vocab import OUTFIT_AXES
    from chargen.models import RunOptions
    from chargen.shotlist import generate_shots
    shots = generate_shots(RunOptions(shot_count=40), axes=OUTFIT_AXES)
    assert len(shots) == 40 and all(s.framing != "close_up" for s in shots)


def test_fill_shot_draws_from_the_given_axes():
    import random
    from chargen.concept_vocab import ACTION_AXES
    from chargen.models import Project
    from chargen.shotlist import add_fill_shot
    p = Project(name="x")
    s = add_fill_shot(p, "background", "night", random.Random(2), axes=ACTION_AXES)
    assert s.pose == "action" and s.background == "night" and s.framing in ACTION_AXES["framing"]


@pytest.mark.parametrize("pose", list(POSE_LIMITS))
def test_new_poses_are_planned_only_where_they_read(pose):
    angles, framings = POSE_LIMITS[pose]
    for a in AXES["angle"]:
        assert is_incompatible({"pose": pose, "angle": a}) == (a not in angles), a
    for f in AXES["framing"]:
        assert is_incompatible({"pose": pose, "framing": f}) == (f not in framings), f


def test_pose_limits_follow_the_design_table():
    assert is_incompatible({"pose": "kneeling", "angle": "front"})
    assert not is_incompatible({"pose": "kneeling", "angle": "side"})
    assert is_incompatible({"pose": "bent_over", "angle": "back"})
    assert is_incompatible({"pose": "crossed_legs", "framing": "cowboy_shot"})
    assert is_incompatible({"pose": "selfie", "angle": "side"}) and is_incompatible({"pose": "v_sign", "angle": "back"})
    assert is_incompatible({"pose": "v_sign", "framing": "full_body"})
    assert not is_incompatible({"pose": "hand_on_cheek", "framing": "close_up"})


def test_pose_weights_keep_face_framings_fillable():
    # 16 of 40 shots are portraits or close-ups: the poses allowed there need the weight to fill them
    w = {k: v.weight for k, v in AXES["pose"].items()}
    assert w["standing"] == 3.5 and w["looking_back"] == 2.5 and w["v_sign"] == w["selfie"] == w["hand_on_cheek"] == 1.5
    for seed in range(10):
        for n in range(1, 16):
            assert not any(is_incompatible(s.model_dump()) for s in generate_shots(RunOptions(seed=seed, shot_count=n)))


@pytest.mark.parametrize("n", [5, 27, 57, 92])
def test_shot_counts_that_once_left_an_invalid_shot(n):
    # batch A review + a sweep over 1-100 shots (3 seeds): 5 and 27 had too few face-framing poses with lighter
    # weights, 57 and 92 needed more than 4 restarts. The full sweep is too slow for the suite (minutes).
    from chargen.concept_vocab import OUTFIT_AXES
    for seed in range(2):
        for axes in (AXES, OUTFIT_AXES):
            shots = generate_shots(RunOptions(seed=seed, shot_count=n), axes=axes)
            assert not any(is_incompatible(s.model_dump()) for s in shots), (n, seed)


def test_fill_shots_are_always_valid_even_for_tightly_limited_poses():
    # batch A review: 100 random rows sometimes all clash for crossed_legs (1 row in 15 fits)
    for i in range(2000):
        p = Project(name="d")
        assert not is_incompatible(add_fill_shot(p, "pose", "crossed_legs", random.Random(i)).model_dump())
