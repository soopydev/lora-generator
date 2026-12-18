from chargen.concept_bible import analyze_prompt, build_concept_bible, preselect
from chargen.tags import is_count_tag


def test_count_tags():
    assert all(is_count_tag(t) for t in ("1girl", "2girls", "multiple boys", "1other", "6+girls", "solo"))
    assert not is_count_tag("girl on top") and not is_count_tag("boy")


def test_analyze_prompt_asks_only_about_the_concept():
    text = analyze_prompt("outfit")
    assert "only the outfit" in text and "JSON" in text and '"people"' in text
    assert "only the action" in analyze_prompt("action")
    assert "shared by every person" in text  # not one person's earrings (spike 2026-12-04)


def test_two_references_keep_what_both_share():
    a = ["1girl", "serafuku", "red neckerchief", "pleated skirt", "black hair", "smile", "white background", "bag"]
    b = ["1boy", "serafuku", "red neckerchief", "pleated skirt", "blonde hair", "outdoors"]
    concept, seen = preselect("outfit", [a, b])
    assert concept == ["serafuku", "red neckerchief", "pleated skirt"]  # "bag" is on one reference only
    assert "black hair" in seen and "bag" in seen and "1girl" not in seen


def test_three_references_need_a_majority():
    refs = [["serafuku", "hat"], ["serafuku", "hat"], ["serafuku", "scarf"]]
    assert preselect("outfit", refs)[0] == ["serafuku", "hat"]


def test_one_reference_preselects_by_category():
    tags = ["1girl", "serafuku", "red neckerchief", "black hair", "smile", "hug", "from side", "white background"]
    assert preselect("outfit", [tags])[0] == ["serafuku", "red neckerchief"]
    # one action reference: nothing preselected, the user picks from what the tagger saw (spike 2026-12-04: names,
    # body parts, props and explicit tags got picked)
    assert preselect("action", [tags]) == ([], [t for t in tags if t != "1girl"])


def test_build_concept_bible():
    vlm = '{"description": "Two people hugging from behind.", "people": 2, "style": "flat colors"}'
    two = [("2girls, hug, hug from behind, black hair", vlm), ("2boys, hug, hug from behind, blonde hair", vlm)]
    b = build_concept_bible("action", two)
    assert b.concept_type == "action" and b.people == 2 and b.tags == ["hug", "hug from behind"]
    assert b.description == "Two people hugging from behind." and b.style == "flat colors"
    assert build_concept_bible("outfit", [("1girl, serafuku", vlm)]).people == 1  # an outfit is worn by one person
    assert build_concept_bible("action", [("hug", '{"people": 9}')]).people == 3  # clamped to MAX_PEOPLE
    assert build_concept_bible("action", [("hug", "no json"), ("hug", '{"people": "2"}')]).people == 2


def test_shared_poses_and_props_are_not_outfit_tags():
    refs = [["serafuku", "sitting", "chair", ":d"], ["serafuku", "sitting", "chair", "smile"]]
    concept, seen = preselect("outfit", refs)
    assert concept == ["serafuku"] and "sitting" in seen and "chair" in seen


def test_scene_nouns_are_not_action_tags():
    refs = [["hug", "bed", "window", "curtains", "carrying"]] * 2
    assert preselect("action", refs)[0] == ["hug", "carrying"]


def test_infinite_people_falls_back():
    assert build_concept_bible("action", [("hug", '{"people": Infinity}')]).people == 1


# ---------- interactions (2026-12-05) ----------
def test_action_analysis_asks_for_roles():
    assert '"roles"' in analyze_prompt("action") and '"roles"' not in analyze_prompt("outfit")
    # listed in the image's left-to-right order: shots place the people in the order they are listed (spike)
    assert "from left to right" in analyze_prompt("action")


def test_bible_gets_roles_and_views():
    vlm = ('{"description": "A piggyback ride.", "people": 2, "roles": ["carries the other on their back", '
           '"rides on the other\'s back"], "style": "anime"}')
    b = build_concept_bible("action", [("1boy, 1girl, piggyback, from side", vlm), ("1boy, 1girl, piggyback", vlm)])
    assert [s.role for s in b.slots] == ["carries the other on their back", "rides on the other's back"]
    assert b.views == ["side", "three_quarter"]


def test_bad_roles_are_ignored():
    assert build_concept_bible("action", [("2girls", '{"people": 2, "roles": "hugging"}')]).slots == []
    assert build_concept_bible("action", [("2girls", '{"people": 2, "roles": ["", " "]}')]).slots == []
    assert build_concept_bible("action", [("2girls", '{"people": 2, "roles": [1, 2]}')]).slots == []
    three = build_concept_bible("action", [("2girls", '{"people": 2, "roles": ["a", "b", "c"]}')])
    assert [s.role for s in three.slots] == ["a", "b"]  # never more roles than people


def test_outfits_get_no_roles():
    b = build_concept_bible("outfit", [("serafuku, from side", '{"roles": ["wears it"]}')])
    assert b.slots == [] and b.views == ["side"]  # views: mannequins off (design 2026-12-08)


# ---------- cast characters (2026-12-05) ----------
def _character(approved=("front", "three_quarter", "side", "back", "face_front", "face_three_quarter")):
    from chargen.models import Candidate, CharacterBible, Project, Tag, TagCategory
    p = Project(name="Rika", bible=CharacterBible(trigger="Rika Chan", subject="1girl", tags=[
        Tag(name="red hair", category=TagCategory.IDENTITY), Tag(name="green_eyes", category=TagCategory.IDENTITY),
        Tag(name="school uniform", category=TagCategory.OUTFIT)]))
    for pl in p.panels:
        if pl.key in approved:
            pl.candidates = [Candidate(id="c", seed=0, status="done", path=f"sheet/{pl.key}.png")]
            pl.approved = "c"
    return p


def test_character_slot_snapshots_the_character():
    from chargen.concept_bible import character_slot
    slot = character_slot(_character(), role="rides", share=40)
    assert (slot.character, slot.trigger, slot.subject, slot.share, slot.role) == ("Rika", "rika chan", "1girl", 40,
                                                                                    "rides")
    assert slot.identity == ["red hair", "green eyes"]  # identity only, booru-style
    assert slot.design_image == ""
    made = _character().model_copy(update={"design": "mira", "design_image": "the tagger reads it as a minor (child)"})
    assert character_slot(made).design_image == made.design_image


def test_character_slot_needs_a_finished_character():
    import pytest
    from chargen.concept_bible import CastError, character_slot
    with pytest.raises(CastError, match="Rika: approve its side panel first"):
        character_slot(_character(approved=("front", "three_quarter", "back")))
    no_trigger = _character()
    no_trigger.bible.trigger = " "
    with pytest.raises(CastError, match="Rika has no trigger word"):
        character_slot(no_trigger)
    from chargen.models import ConceptBible, Project
    with pytest.raises(CastError, match="uni is not a character project"):
        character_slot(Project(name="uni", bible=ConceptBible()))


def test_character_slot_refuses_a_missing_panel_or_an_odd_subject():
    import pytest
    from chargen.concept_bible import CastError, character_slot
    rika = _character()
    rika.panels = [pl for pl in rika.panels if pl.key != "back"]
    with pytest.raises(CastError, match="approve its back panel first"):
        character_slot(rika)
    odd = _character()
    odd.bible.subject = "1girl, solo"
    with pytest.raises(CastError, match="subject '1girl, solo' is not one of"):
        character_slot(odd)


# ---------- POV ----------
def test_action_analysis_asks_about_the_first_person_view():
    q = analyze_prompt("action")
    assert '"pov"' in q and '"viewer"' in q and "do not count the viewer" in q
    assert '"pov"' not in analyze_prompt("outfit") and "viewer" not in analyze_prompt("outfit")


def test_pov_references_make_a_pov_bible():
    vlm = '{"description": "She takes money.", "people": 2, "pov": true, "viewer": "Holds out banknotes.", "roles": []}'
    b = build_concept_bible("action", [("1girl, pov, pov hands, banknote", vlm), ("1girl, pov, from below", vlm)])
    assert b.camera == "pov" and b.people == 1  # one girl tagged: the VLM counted the viewer's hands
    assert b.viewer.role == "holds out banknotes"  # CastSlot's role cleaner
    assert b.viewer_body == [True, False] and b.views == ["front", "below"]
    assert "pov" not in b.tags and "pov hands" not in b.tags


def test_pov_clamps_people_on_screen():
    assert build_concept_bible("action", [("pov", '{"people": 3, "pov": true}')]).people == 2


def test_half_the_references_make_it_pov():
    assert build_concept_bible("action", [("1girl, pov", "{}"), ("1girl", "{}")]).camera == "pov"
    assert build_concept_bible("action", [("1girl", '{"pov": true}'), ("1girl", "{}")]).camera == "pov"
    b = build_concept_bible("action", [("1girl, pov", "{}"), ("1girl", "{}"), ("1girl", '{"pov": "yes"}')])
    assert b.camera == "scene"  # one of three; a non-boolean answer is no answer


def test_scene_actions_stay_scene():
    b = build_concept_bible("action", [("2girls, hug", '{"people": 2, "pov": false, "viewer": "watches"}')])
    assert b.camera == "scene" and b.viewer.role == "" and b.viewer_body == [] and b.views == ["three_quarter"]


def test_pov_tags_are_never_concept_tags():
    assert preselect("action", [["pov", "pov hands", "hug"], ["pov", "pov hands", "hug"]])[0] == ["hug"]



def test_a_pov_hands_tag_alone_votes_pov():
    assert build_concept_bible("action", [("1girl, pov hands", "{}")]).camera == "pov"


def test_pov_people_leave_out_a_viewer_the_vlm_counted():
    # real run 2026-12-06: the VLM counted the viewer's arm ("people": 2, "pov": true), the tagger tagged it 1boy
    vlm = '{"people": 2, "pov": true, "viewer": "holds out banknotes to her", "roles": ["stands behind the bar", "extends hand holding money"]}'
    b = build_concept_bible("action", [("1girl, 1boy, pov, pov hands, banknote", vlm)])
    assert b.camera == "pov" and b.people == 1 and [s.role for s in b.slots] == ["stands behind the bar"]
    # two women and the viewer's hand: the tagger sees three, so the VLM's 2 already left the viewer out
    b = build_concept_bible("action", [("2girls, 1boy, pov, pov hands", '{"people": 2, "pov": true}')])
    assert b.people == 2
    # no hands: nothing to leave out
    assert build_concept_bible("action", [("2girls, pov", '{"people": 2, "pov": true}')]).people == 2



def test_only_the_viewers_hands_tick_viewer_body():
    # shots draw the viewer's hands and forearms only (real run): a lap / legs reference is not a hands reference
    vlm = '{"people": 1, "pov": true}'
    b = build_concept_bible("action", [("1girl, pov, pov crotch", vlm), ("1girl, pov, pov hands", vlm)])
    assert b.viewer_body == [False, True]


def test_outfit_analysis_reads_a_view_per_reference():
    b = build_concept_bible("outfit", [("1girl, serafuku, from behind", "{}"), ("1girl, serafuku", "{}")])
    assert b.views == ["back", "front"]
