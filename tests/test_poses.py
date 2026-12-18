import pytest
from PIL import Image

from chargen.poses import KEYPOINTS, POSES, project, render_pose, skeleton_for
from chargen.vocab import AXES, FACE_FRAMINGS, FRAMING_SIZE


def test_every_body_pose_has_a_full_skeleton():
    for key in AXES["pose"]:
        if key in POSES:
            assert len(POSES[key]) == len(KEYPOINTS), key


def test_projection_follows_the_camera_angle():
    pts = POSES["standing"]
    front, back, side = project(pts, "front"), project(pts, "back"), project(pts, "side")
    r_sho, l_sho = KEYPOINTS.index("r_shoulder"), KEYPOINTS.index("l_shoulder")
    assert front[r_sho][0] < front[l_sho][0]   # facing us: the character's right is on our left
    assert back[r_sho][0] > back[l_sho][0]     # from behind it is mirrored
    assert abs(side[r_sho][0] - side[l_sho][0]) < 0.3  # in profile the shoulders overlap


def test_face_points_are_hidden_from_behind():
    back = project(POSES["standing"], "back")
    for name in ("nose", "r_eye", "l_eye"):
        assert back[KEYPOINTS.index(name)] is None
    assert back[KEYPOINTS.index("neck")] is not None


@pytest.mark.parametrize("framing", ["full_body", "cowboy_shot", "upper_body"])
@pytest.mark.parametrize("angle", ["front", "three_quarter", "side", "back", "above", "below"])
def test_render_pose_draws_on_the_shot_canvas(framing, angle):
    img = render_pose("walking", angle, framing)
    assert isinstance(img, Image.Image) and img.size == FRAMING_SIZE[framing] and img.mode == "RGB"
    colors = img.getcolors(maxcolors=1_000_000)
    assert len(colors) > 10  # something was drawn on the black canvas


def test_cowboy_shot_crops_the_legs():
    # a cowboy shot ends mid-thigh: the ankles must fall outside the canvas
    full, cowboy = render_pose("standing", "front", "full_body"), render_pose("standing", "front", "cowboy_shot")
    assert _lit_rows(cowboy)[1] == cowboy.height - 1 or _lit_rows(cowboy)[1] > 0.9 * cowboy.height
    assert _lit_rows(full)[1] < full.height - 1  # the whole figure fits, with a margin


def _lit_rows(img):
    """First and last row containing drawn pixels."""
    box = img.convert("L").point(lambda v: 255 if v > 30 else 0).getbbox()
    return box[1], box[3] - 1


def test_no_skeleton_where_the_pose_cannot_be_shown():
    for framing in FACE_FRAMINGS:
        assert skeleton_for("walking", "front", framing) is None
    assert skeleton_for("looking_back", "front", "full_body") is None  # head-turn poses are left to the prompt
    assert skeleton_for("lying", "front", "full_body") is None  # a flat line on a portrait canvas: ignored (pose exp.)
    assert skeleton_for("standing", "front", "full_body") is None  # the sheet panel already shows it
    assert skeleton_for("walking", "front", "full_body") is not None


NEW_SKELETONS = ["arms_up", "hands_on_hips", "arms_behind_back", "contrapposto", "crossed_legs", "kneeling",
                 "squatting", "hugging_knees", "leaning_back", "reaching", "bent_over", "side_lean"]


def _pt(pose, name):
    return POSES[pose][KEYPOINTS.index(name)]


def test_new_skeletons_exist_with_every_keypoint():
    for pose in NEW_SKELETONS:
        assert len(POSES[pose]) == len(KEYPOINTS), pose


def test_new_skeletons_have_the_shape_their_name_says():
    for side in ("r", "l"):
        assert _pt("arms_up", f"{side}_wrist")[1] > _pt("arms_up", "nose")[1]  # hands above the head
        assert abs(_pt("hands_on_hips", f"{side}_wrist")[1] - _pt("hands_on_hips", f"{side}_hip")[1]) < 0.5
        assert _pt("arms_behind_back", f"{side}_wrist")[2] < -0.3  # behind the body
        assert _pt("kneeling", f"{side}_knee")[1] < 0.4  # knees on the floor
        assert _pt("squatting", f"{side}_hip")[1] < _pt("squatting", f"{side}_knee")[1]
        assert _pt("hugging_knees", f"{side}_knee")[1] > _pt("hugging_knees", f"{side}_hip")[1]  # knees drawn up
        assert _pt("leaning_back", f"{side}_wrist")[2] < _pt("leaning_back", f"{side}_hip")[2]  # hands behind
    assert _pt("contrapposto", "r_hip")[1] != _pt("contrapposto", "l_hip")[1]  # a tilted pelvis
    assert _pt("crossed_legs", "r_ankle")[0] > _pt("crossed_legs", "l_ankle")[0]  # the legs cross over
    assert abs(_pt("reaching", "r_wrist")[0]) > 3  # the arm is stretched out to the side
    assert _pt("bent_over", "neck")[2] > 1.5 and _pt("bent_over", "neck")[1] < 5  # torso forward and down
    assert _pt("side_lean", "neck")[0] < -0.5  # torso tilted to one side


def test_gestures_are_prompt_only():
    from chargen.poses import has_skeleton
    for pose in ("v_sign", "selfie", "hand_on_cheek"):
        assert pose in AXES["pose"] and not has_skeleton(pose, "upper_body")
    for pose in NEW_SKELETONS:
        assert pose in AXES["pose"] and has_skeleton(pose, "full_body")


def test_new_skeletons_render_wherever_they_are_planned():
    from chargen.shotlist import is_incompatible
    for pose in NEW_SKELETONS:
        for angle in AXES["angle"]:
            for framing in ("full_body", "cowboy_shot", "upper_body"):
                if not is_incompatible({"pose": pose, "angle": angle, "framing": framing}):
                    assert len(render_pose(pose, angle, framing).getcolors(maxcolors=1_000_000)) > 10


def test_cropped_skeletons_fill_the_frame():
    # batch A review: width-bound crops (a reaching arm, a bent-over torso) left the top half of the frame empty
    from chargen.shotlist import is_incompatible
    for pose in AXES["pose"]:
        for framing in ("cowboy_shot", "upper_body"):
            for angle in AXES["angle"]:
                if pose in POSES and not is_incompatible({"pose": pose, "angle": angle, "framing": framing}):
                    img = render_pose(pose, angle, framing)
                    assert _lit_rows(img)[0] < 0.25 * img.height, (pose, angle, framing)
