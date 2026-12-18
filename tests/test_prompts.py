from chargen.models import CharacterBible, Shot
from chargen.prompts import ORIGINAL, panel_prompt, panel_refs, refs_for, shot_prompt, shot_refs, style_phrase


def _shot(**kw):
    base = dict(id="s001", framing="full_body", angle="front", pose="standing", expression="smile", background="white")
    return Shot(**(base | kw))


roles = lambda refs: [r.role for r in refs]

BIBLE = CharacterBible(trigger="atarichr", description="short silver hair, green eyes", outfit="red hoodie", style="soft cel shading")


def test_shot_refs_are_matching_panel_then_original():
    # Spike 1 experiment (variant V2): the front panel as an extra ref pulled every shot to a frontal pose.
    assert roles(shot_refs(_shot())) == ["front", ORIGINAL]
    assert roles(shot_refs(_shot(angle="back"))) == ["back", ORIGINAL]
    assert roles(shot_refs(_shot(angle="above"))) == ["three_quarter", ORIGINAL]
    assert roles(shot_refs(_shot(framing="portrait", angle="side"))) == ["face_three_quarter", ORIGINAL]
    assert roles(shot_refs(_shot(framing="close_up", angle="below"))) == ["face_front", ORIGINAL]


def test_shot_prompt_puts_the_composition_first_and_labels_refs():
    text = shot_prompt(_shot(angle="back", pose="walking"), BIBLE, refs_for("back", ORIGINAL))
    assert "A new single illustration showing exactly one person" in text
    assert "the back of the head face the viewer, the face is not visible" in text and "walking" in text
    assert "<image1> is a full-body back view" in text and "<image2> is the original illustration" in text
    assert "<image3>" not in text
    assert "complete outfit" in text and "red hoodie" in text
    assert "Match the art style" in text and "Only one person" in text


def test_strong_expression_wording():
    assert "furrowed brows" in shot_prompt(_shot(expression="angry"), BIBLE, refs_for("front", ORIGINAL))


def test_shot_prompt_alt_outfit_and_style():
    text = shot_prompt(_shot(outfit="pajamas", style="watercolor (medium)"), BIBLE, refs_for("front", ORIGINAL))
    assert "wears pajamas instead of the original outfit" in text
    assert "watercolor style" in text and "Match the art style" not in text


def test_prompt_override_wins():
    assert shot_prompt(_shot(prompt_override="custom"), BIBLE, refs_for("front")) == "custom"
    assert panel_prompt("back", "", BIBLE, refs_for(ORIGINAL, "front"), override="mine") == "mine"


def test_panel_prompt():
    front = panel_prompt("front", "", BIBLE, refs_for(ORIGINAL))
    assert front.startswith("Draw ") and "<image2>" not in front and "facing the viewer directly" in front
    back = panel_prompt("back", "long braid", BIBLE, refs_for(ORIGINAL, "front"))
    assert "<image1> is the original illustration" in back and "<image2> is a full-body front view" in back
    assert "Details: long braid" in back


def test_face_panels_ask_for_a_head_and_shoulders_crop():
    # Spike 1: the face_front panel came out as a small full-body figure with the old wording.
    for key in ("face_front", "face_three_quarter"):
        assert "face fills most of the image" in panel_prompt(key, "", BIBLE, refs_for(ORIGINAL, "front"))


def test_style_phrase():
    assert style_phrase("watercolor (medium)") == "watercolor"


def test_close_ups_omit_the_invisible_pose():
    assert "sitting down" not in shot_prompt(_shot(framing="close_up", pose="sitting"), BIBLE, refs_for("face_front", ORIGINAL))
    assert "sitting down" in shot_prompt(_shot(framing="full_body", pose="sitting"), BIBLE, refs_for("front", ORIGINAL))


def test_blank_alt_outfit_is_treated_as_default():
    text = shot_prompt(_shot(outfit=" , "), BIBLE, refs_for("front", ORIGINAL))
    assert "instead of the original outfit" not in text and "complete outfit" in text


def test_back_views_do_not_ask_for_an_expression():
    # Spike 2: "face not visible" + "gentle smile" produced a head twisted 180 degrees.
    text = shot_prompt(_shot(angle="back", expression="smile"), BIBLE, refs_for("back", ORIGINAL))
    assert "gentle smile" not in text and "the face is not visible" in text


def test_scene_backgrounds_come_first():
    # Background experiment (spike 2): with the scene at the end, full-body shots copied the white-background
    # <image1> panel wholesale; stating the scene first fixed 10/10.
    text = shot_prompt(_shot(background="cafe"), BIBLE, refs_for("front", ORIGINAL))
    assert text.startswith("Place the character in a new scene: inside a cafe, a fully rendered, detailed background")
    assert text.count("inside a cafe") == 1


def test_plain_backgrounds_are_not_called_a_scene():
    text = shot_prompt(_shot(background="white"), BIBLE, refs_for("front", ORIGINAL))
    assert text.startswith("Place the character on a plain white background.")
    assert "fully rendered" not in text


def test_guided_poses_use_skeleton_face_panel_and_original():
    # pose experiment round 2 (Y2): the full-body panel was copied (standing, white background), so shots with a
    # pose the panel does not show use: <image1> skeleton, <image2> face panel, <image3> original
    from chargen.prompts import POSE_GUIDE
    assert roles(shot_refs(_shot(pose="walking", angle="side"))) == [POSE_GUIDE, "face_three_quarter", ORIGINAL]
    assert roles(shot_refs(_shot(pose="jumping", framing="cowboy_shot"))) == [POSE_GUIDE, "face_front", ORIGINAL]
    # the panel already shows these, or a stick figure cannot express them / will not be visible
    assert roles(shot_refs(_shot(pose="standing"))) == ["front", ORIGINAL]
    assert roles(shot_refs(_shot(pose="looking_back"))) == ["front", ORIGINAL]
    assert roles(shot_refs(_shot(pose="walking", framing="portrait"))) == ["face_front", ORIGINAL]


def test_pose_guide_prompt():
    from chargen.prompts import POSE_GUIDE
    shot = _shot(pose="running")
    text = shot_prompt(shot, BIBLE, shot_refs(shot))
    assert "<image1> is a stick-figure pose guide" in text and "<image3> is the original illustration" in text
    assert "exactly the body pose of the stick-figure pose guide" in text and "Do not draw the stick figure" in text
    assert "stick-figure" not in shot_prompt(_shot(), BIBLE, shot_refs(_shot()))
    assert POSE_GUIDE not in text


def test_back_views_with_a_guided_pose_use_the_back_panel():
    # a face close-up contradicts "seen from behind" (validation spike 3: s007)
    from chargen.prompts import POSE_GUIDE
    assert roles(shot_refs(_shot(pose="jumping", angle="back"))) == [POSE_GUIDE, "back", ORIGINAL]


def test_portraits_name_their_visible_pose_and_looking_back_keeps_its_expression():
    assert "waving a hand" in shot_prompt(_shot(framing="portrait", pose="waving"), BIBLE, refs_for("face_front", ORIGINAL))
    assert "waving a hand" not in shot_prompt(_shot(framing="close_up", pose="waving"), BIBLE, refs_for("face_front", ORIGINAL))
    text = shot_prompt(_shot(angle="back", pose="looking_back", expression="smile"), BIBLE, refs_for("back", ORIGINAL))
    assert "gentle smile" in text  # she looks over her shoulder at the viewer: the face is visible


def test_close_ups_keep_hand_gestures_in_the_prompt():
    # batch A review: gestures are planned in close-ups, so their prompt must ask for them
    for pose, words in (("selfie", "taking a selfie"), ("v_sign", "peace sign"), ("hand_on_cheek", "on the cheek")):
        shot = _shot(framing="close_up", pose=pose)
        assert words in shot_prompt(shot, BIBLE, shot_refs(shot))
    shot = _shot(framing="close_up", pose="standing")
    assert "standing naturally" not in shot_prompt(shot, BIBLE, shot_refs(shot))  # body poses stay hidden


def test_turned_panels_match_the_front_and_the_back_turns_away():
    back = panel_prompt("back", "", BIBLE, panel_refs("back"))
    assert ("Compared with <image2>, only the view changes: the garment lengths, hem, waist and seam heights stay the "
            "same, and any straps, ties or belts shown there continue around the body") in back
    assert "the face and front not visible" in back
    assert "eye color" not in back and "Keep the hairstyle, hair color" in back  # batch C review: no face to keep
    for key in ("three_quarter", "side"):
        text = panel_prompt(key, "", BIBLE, panel_refs(key))
        assert "Compared with <image2>, only the view changes" in text and "eye color" in text
    for key in ("front", "face_front", "face_three_quarter"):
        assert "only the view changes" not in panel_prompt(key, "", BIBLE, panel_refs(key))
