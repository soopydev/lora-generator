from chargen.concept_prompts import panel_prompt, panel_refs, shot_prompt, shot_refs
from chargen.models import ConceptBible, Panel, Person, Project, Shot

OUTFIT = ConceptBible(concept_type="outfit", trigger="serafukucpt", description="A white sailor uniform.",
                      tags=["serafuku", "red neckerchief"])
ACTION = ConceptBible(concept_type="action", trigger="backhugcpt", description="One hugs the other from behind.",
                      people=2, tags=["hug from behind"])
SOLO_ACTION = ConceptBible(concept_type="action", trigger="wavecpt", people=1)
ANNA = Person(gender="1girl", age="young adult", skin="dark skin", hair_color="red hair", hair_style="short hair",
              outfit="hoodie, shorts")
BEN = Person(gender="1boy", age="adult", hair_color="black hair")


def _p(bible, n=2):
    return Project(name="x", bible=bible, input_images=[f"input/ref{i}.png" for i in range(1, n + 1)])


def _shot(**kw):
    base = dict(id="s001", framing="upper_body", angle="three_quarter", pose="standing", expression="smile",
                background="cafe", cast=[ANNA])
    return Shot(**(base | kw))


# ---------- panels ----------
def test_first_panel_uses_only_the_references():
    refs = panel_refs(_p(OUTFIT), "front")
    assert [(r.role, r.source) for r in refs] == [("source1", 0), ("source2", 1)]
    assert [r.role for r in panel_refs(_p(OUTFIT), "back")] == ["source1", "source2", "front"]


def test_outfit_panel_prompt():
    p = _p(OUTFIT)
    text = panel_prompt(p, Panel(key="back", notes="bow at the back"), panel_refs(p, "back"))
    assert text.startswith("Draw a full-body outfit reference: a plain featureless grey female mannequin")
    assert "seen directly from behind" in text and "<image3> is a full-body front view of the outfit" in text
    assert "<image1> is reference image 1, showing the outfit" in text
    assert "do not copy their face, hair, skin color or body" in text and "Outfit notes: A white sailor uniform." in text
    assert "Key elements: serafuku, red neckerchief." in text and "Details: bow at the back" in text
    assert "Keep the outfit identical to <image3>; only the view changes" in text


def test_panels_copy_only_what_the_references_share():
    p = _p(OUTFIT)
    text = panel_prompt(p, Panel(key="front"), panel_refs(p, "front"))
    assert "an average female build" in text and "no jewelry" in text
    assert "Leave out jewelry, accessories and details that only one person in the references wears." in text


def test_action_panel_prompt_counts_the_mannequins():
    p = _p(ACTION, 1)
    text = panel_prompt(p, Panel(key="front"), panel_refs(p, "front"))
    assert "two plain featureless grey mannequins" in text and "seen from the front" in text
    assert "contact points" in text and "Draw only the mannequins." in text


def test_action_angle_panels_rotate_the_front_mannequins_only():
    """Spike 2026-12-04: with the references in, their camera won and all three panels were the same view."""
    p = _p(ACTION, 2)
    refs = panel_refs(p, "side")
    assert [r.role for r in refs] == ["front"]
    text = panel_prompt(p, Panel(key="side"), refs)
    assert "Move the camera around the mannequins in <image1>" in text and "seen exactly from the side" in text
    assert "reference images" not in text
    assert "only the view changes" not in text  # outfit wording: an action's front is not a garment


def test_panel_override_renders_roles():
    p = _p(OUTFIT, 1)
    assert panel_prompt(p, Panel(key="side", prompt_override="like {front}"), panel_refs(p, "side")) == "like <image2>"


# ---------- shots ----------
def test_outfit_shot_refs_are_mannequin_panels_only():
    p = _p(OUTFIT)
    assert [(r.role, r.panel) for r in shot_refs(p, _shot())] == [("concept", "front")]  # spike: no detail panel
    assert [(r.role, r.panel) for r in shot_refs(p, _shot(framing="full_body", angle="back"))] == [("concept", "back")]
    assert all(r.source is None for r in shot_refs(p, _shot()))  # never the raw references


def test_action_shot_refs_follow_the_angle():
    p = _p(ACTION)  # a group action made before view panels: front / three-quarter / side
    p.panels = [Panel(key=k) for k in ("front", "three_quarter", "side")]
    assert shot_refs(p, _shot(pose="action", angle="side", cast=[ANNA, BEN]))[0].panel == "side"
    assert shot_refs(p, _shot(pose="action", angle="back", cast=[ANNA, BEN]))[0].panel == "three_quarter"
    text = shot_prompt(p, s := _shot(pose="action", angle="side", cast=[ANNA, BEN]), shot_refs(p, s))
    assert "seen from the camera angle and framing given above, not from the angle of <image1>" in text
    assert "outside the framing are out of frame" in text  # upper body: crop, not a full figure


def test_outfit_shot_prompt():
    p = _p(OUTFIT)
    s = _shot()
    text = shot_prompt(p, s, shot_refs(p, s))
    assert text.startswith("Place the person in a new scene: inside a cafe")
    assert "exactly one person" in text and "The person is a young adult woman (dark skin, red hair, short hair)." in text
    assert "<image1> is a full-body front view of the outfit" in text and "Dress the person in exactly this outfit" in text
    assert "<image2>" not in text
    assert "Fit the outfit to the person's own body: their gender, build and proportions as described" in text
    assert "hands, feet and face are the person's own" in text
    assert "the mannequin's grey skin" in text
    assert "hoodie" not in text  # outfit concepts ignore the pool's outfit
    assert "grey skin" in text and "Only one person in the image" in text
    assert "standing naturally" in text  # outfit shots keep the pose axis


def test_action_shot_prompt_with_two_people():
    p = _p(ACTION)
    s = _shot(pose="action", framing="full_body", cast=[ANNA, BEN])
    text = shot_prompt(p, s, shot_refs(p, s))
    assert "exactly two people" in text and "Person 1 is the person in <image2> (a young adult woman" in text
    assert "Person 2 is the person in <image3> (an adult man (black hair))." in text
    assert "wearing hoodie, shorts" in text
    assert "The people perform exactly the action the mannequins show in <image1>" in text
    assert "Exactly two people in the image" in text and "Action notes: One hugs the other from behind." in text


def test_action_shot_prompt_with_one_person():
    p = _p(SOLO_ACTION)
    s = _shot(pose="action", cast=[BEN])
    text = shot_prompt(p, s, shot_refs(p, s))
    assert "The person performs exactly the action the mannequin shows in <image1>" in text


def test_back_view_has_no_expression_and_override_renders_roles():
    p = _p(OUTFIT)
    back = _shot(framing="full_body", angle="back")
    assert "gentle smile" not in shot_prompt(p, back, shot_refs(p, back))
    s = _shot(prompt_override="dress her like {concept}, details in {detail}")
    assert shot_prompt(p, s, shot_refs(p, s)) == "dress her like <image1>, details in {detail}"


def test_alt_style_replaces_the_house_style():
    p = _p(OUTFIT)
    s = _shot(style="watercolor (medium)")
    text = shot_prompt(p, s, shot_refs(p, s))
    assert "watercolor style" in text and "anime-style" not in text
    assert "anime-style illustration" in shot_prompt(p, _shot(), shot_refs(p, _shot()))


def test_a_fixed_setting_replaces_random_backgrounds():
    from chargen.concept_vocab import SETTING_LIGHT
    from chargen.kinds.concept import CONCEPT
    bible = ACTION.model_copy(update={"setting": "at a bar counter"})
    p = _p(bible)
    assert CONCEPT.axes(p)["background"] is SETTING_LIGHT and CONCEPT.axes(_p(ACTION))["background"] is not SETTING_LIGHT
    s = _shot(pose="action", background="set_night", cast=[ANNA, BEN])
    text = shot_prompt(p, s, shot_refs(p, s))
    assert text.startswith("Place the people at a bar counter, at night, lit by lamps and neon signs, a fully rendered")
    shots = CONCEPT.generate_shots(p.model_copy(update={"options": p.options.model_copy(update={"shot_count": 10})}))
    assert {s.background for s in shots} <= set(SETTING_LIGHT) and len({s.background for s in shots}) > 2


def test_setting_shots_flag_plain_backgrounds():
    from chargen.concept_captions import concept_mismatches
    from chargen.models import Candidate
    p = _p(ACTION.model_copy(update={"setting": "at a bar counter"}))
    s = _shot(pose="action", framing="full_body", angle="front", background="set_day", cast=[ANNA, BEN])
    c = Candidate(id="c", seed=0, tags=["1boy", "1girl", "hug from behind", "white background", "full body"])
    assert "plain background instead of set_day" in concept_mismatches(p, s, c)


# ---------- genders: women / men / both (real run 2026-12-04: a skin-tight suit copied the mannequin's chest) ----------
def _gp(genders, concept_type="outfit"):
    from chargen.concept_vocab import concept_panel_keys
    b = ConceptBible(concept_type=concept_type, trigger="suitcpt", genders=genders, tags=["bodysuit"])
    return Project(name="x", bible=b, input_images=["input/ref1.png"],
                   panels=[Panel(key=k) for k in concept_panel_keys(concept_type, genders)])


def test_panel_keys_per_gender_option():
    from chargen.concept_vocab import concept_panel_keys
    assert concept_panel_keys("outfit", "both") == ["front", "side", "back", "front_m", "side_m", "back_m"]
    assert concept_panel_keys("outfit", "women") == ["front", "side", "back"]
    assert concept_panel_keys("outfit", "men") == ["front", "side", "back"]
    assert concept_panel_keys("action", "both") == ["front", "three_quarter", "side"]


def test_mannequin_sex_follows_the_gender_option():
    def prompt(p):
        return panel_prompt(p, p.panel("front"), panel_refs(p, "front"))
    assert "female mannequin" in prompt(_gp("both")) and "female mannequin" in prompt(_gp("women"))
    assert "a plain featureless grey male mannequin" in prompt(_gp("men"))
    assert "male mannequin" not in prompt(_gp("both", "action"))  # an action's body shape is not a garment's
    assert "a plain featureless grey male mannequin" in prompt(_gp("men", "action"))


def test_male_panels_are_edited_from_the_approved_female_panel():
    p = _gp("both")
    refs = panel_refs(p, "side_m")
    assert [(r.role, r.panel) for r in refs] == [("women", "side")]
    text = panel_prompt(p, p.panel("side_m"), refs)
    assert "<image1>" in text and "male mannequin" in text and "no breasts" in text
    assert "identical" in text and "reference image" not in text  # the sources are not needed any more


def test_mens_shots_copy_the_male_panels():
    p = _gp("both")
    man = _shot(angle="side", cast=[BEN])
    assert [r.panel for r in shot_refs(p, man)] == ["side_m"]
    assert [r.panel for r in shot_refs(p, _shot(angle="side", cast=[ANNA]))] == ["side"]
    old = _gp("both")
    old.panels = old.panels[:3]  # a project made before the male panels existed
    assert [r.panel for r in shot_refs(old, man)] == ["side"]


def test_a_male_back_panel_stays_a_back_view():
    """Real run: all three male back panels, edited from the approved back view, came out facing the viewer."""
    p = _gp("both")
    back = panel_prompt(p, p.panel("back_m"), panel_refs(p, "back_m"))
    assert "seen directly from behind" in back and "do not turn" in back.lower()
    assert "only the view changes" not in back  # male panels are edits of the approved view, not of the front
    side = panel_prompt(p, p.panel("side_m"), panel_refs(p, "side_m"))
    assert "exact side profile" in side and "only the view changes" not in side


def test_outfit_side_and_back_panels_match_the_front():
    p = _p(OUTFIT)
    back = panel_prompt(p, Panel(key="back"), panel_refs(p, "back"))
    # batch C review: one sentence, so the front image is named once
    assert ("Keep the outfit identical to <image3>; only the view changes: the garment lengths, hem, waist and seam "
            "heights stay the same") in back
    assert back.count("<image3>") == 2  # its role line and this sentence
    assert "the face and front not visible" in back
    side = panel_prompt(p, Panel(key="side"), panel_refs(p, "side"))
    assert "Keep the outfit identical to <image3>; only the view changes" in side
    assert "only the view changes" not in panel_prompt(p, Panel(key="front"), panel_refs(p, "front"))


# ---------- interactions: view panels (2026-12-05) ----------
def _views(views=("front", "side", "back"), shots=()):
    from chargen.models import Candidate
    p = Project(name="i", bible=ACTION.model_copy(update={"views": list(views)}),
                input_images=[f"input/ref{i}.png" for i in range(1, len(views) + 1)],
                panels=[Panel(key=f"view{i}") for i in range(1, len(views) + 1)], shots=list(shots))
    for pl in p.panels:
        pl.candidates = [Candidate(id="c", seed=0, status="done", path=f"sheet/{pl.key}_c.png")]
        pl.approved = "c"
    return p


def test_view_panel_uses_only_its_reference():
    p = _views()
    refs = panel_refs(p, "view2")
    assert [(r.role, r.source) for r in refs] == [("source2", 1)]
    text = panel_prompt(p, p.panel("view2"), refs)
    assert text.startswith("Draw two plain featureless grey mannequins")
    assert "seen from exactly the same camera angle and distance as <image1>" in text
    assert "Ignore the people in the reference images" in text and "Move the camera" not in text


def test_view_panel_choice_is_stable_and_uses_variants():
    shots = [_shot(id=f"s{i:03d}", angle="side", cast=[ANNA, BEN]) for i in range(40)]
    p = _views(("side", "side", "back"), shots)
    picks = {s.id: shot_refs(p, s)[0].panel for s in shots}
    assert set(picks.values()) == {"view1", "view2"}  # both side variants get used
    p.shots = p.shots[5:]  # deleting shots never moves another shot to the other variant
    assert {s.id: shot_refs(p, s)[0].panel for s in p.shots} == {k: v for k, v in picks.items() if k in
                                                                  {s.id for s in p.shots}}
    back = _shot(id="b", angle="back", cast=[ANNA, BEN])
    assert shot_refs(p, back)[0].label == "a full-body back view of the action on mannequins"


def test_an_angle_no_panel_shows_takes_the_nearest_view():
    p = _views(("back", "three_quarter", "side"))
    assert shot_refs(p, _shot(id="x", angle="front", cast=[ANNA, BEN]))[0].panel == "view2"  # three-quarter
    assert shot_refs(p, _shot(id="y", angle="above", cast=[ANNA, BEN]))[0].panel == "view2"


def test_interaction_shot_copies_its_view_panels_angle():
    shot = _shot(angle="side", cast=[ANNA, BEN])
    p = _views(("side",), [shot])
    text = shot_prompt(p, shot, shot_refs(p, shot))
    assert "contact points and spacing, seen from the same camera angle as <image1>." in text
    assert "not from the angle of" not in text
    other = _shot(id="o", angle="front", cast=[ANNA, BEN])  # no front panel: the nearest one, and its own angle
    assert "not from the angle of <image1>" in shot_prompt(p, other, shot_refs(p, other))


def test_old_group_actions_gain_portraits():
    """Kept on purpose (Batch B review): portraits are the fix for the trait swaps old group projects had."""
    p = _p(ACTION)
    p.panels = [Panel(key=k) for k in ("front", "three_quarter", "side")]
    refs = shot_refs(p, _shot(pose="action", angle="side", cast=[ANNA, BEN]))
    assert [(r.role, r.panel, r.portrait) for r in refs] == [("concept", "side", None), ("person1", None, 0),
                                                             ("person2", None, 1)]


# ---------- interactions: person references (2026-12-05) ----------
RIKA = Person(gender="1girl", character="Rika", trigger="rikachan", identity=["red hair"])


def test_interaction_shot_refs():
    shot = _shot(angle="side", cast=[BEN, RIKA])
    p = _views(("side",), [shot])
    refs = shot_refs(p, shot)
    assert [r.role for r in refs] == ["concept", "person1", "person2"]
    assert refs[1].portrait == 0 and refs[1].label == "a portrait of person 1" and refs[1].panel is None
    assert (refs[2].project, refs[2].panel, refs[2].portrait) == ("Rika", "side", None)
    assert refs[2].label == "a full-body side view of the character who is person 2"


def test_character_panel_for_above_and_below_is_the_front():
    shot = _shot(angle="above", cast=[BEN, RIKA])
    assert shot_refs(_views(("above",), [shot]), shot)[2].panel == "front"


def test_text_only_switch_keeps_character_images(monkeypatch):  # the spike's text-only arm
    from chargen import concept_prompts
    monkeypatch.setattr(concept_prompts, "PORTRAITS", False)
    shot = _shot(angle="side", cast=[BEN, RIKA])
    assert [r.role for r in shot_refs(_views(("side",), [shot]), shot)] == ["concept", "person2"]


def test_one_person_actions_and_outfits_get_no_person_refs():
    assert [r.role for r in shot_refs(_p(SOLO_ACTION), _shot(pose="action"))] == ["concept"]
    assert [r.role for r in shot_refs(_p(OUTFIT), _shot())] == ["concept"]


def test_interaction_prompt_names_people_by_image_and_role():
    cast = [BEN.model_copy(update={"role": "carries the other on their back"}),
            RIKA.model_copy(update={"role": "rides on the other's back"})]
    shot = _shot(framing="full_body", angle="side", cast=cast)
    p = _views(("side",), [shot])
    text = shot_prompt(p, shot, shot_refs(p, shot))
    assert ("Person 1 is the person in <image2> (an adult man (black hair)) and carries the other on their back. "
            "Person 2 is the character in <image3> and rides on the other's back.") in text
    assert ("Draw each person exactly as in their image: face, hair, skin, body and clothes. Take nothing else from "
            "those images: not their pose, camera angle or plain background.") in text
    assert "<image2> is a portrait of person 1." in text


def test_text_only_interaction_keeps_trait_lines(monkeypatch):
    from chargen import concept_prompts
    monkeypatch.setattr(concept_prompts, "PORTRAITS", False)
    shot = _shot(framing="full_body", angle="side", cast=[BEN, ANNA])
    p = _views(("side",), [shot])
    text = shot_prompt(p, shot, shot_refs(p, shot))
    assert "Person 1 is an adult man (black hair). Person 2 is a young adult woman" in text
    assert "Draw each person exactly as in their image" not in text


# ---------- POV ----------
def test_a_pov_action_is_an_interaction_even_with_one_person():
    from chargen.concept_prompts import is_interaction, is_pov
    p = _p(SOLO_ACTION.model_copy(update={"camera": "pov"}))
    assert is_pov(p) and is_interaction(p)
    assert not is_pov(_p(SOLO_ACTION)) and not is_interaction(_p(SOLO_ACTION))
    assert not is_pov(_p(OUTFIT))


def _pov(views=("front", "back"), body=(True, False), people=1, shots=()):
    p = _views(views, shots)
    p.bible = p.bible.model_copy(update={"camera": "pov", "people": people, "viewer_body": list(body), "slots": []})
    p.input_sizes = [(1256, 1672)] * len(views)
    return p


def test_viewer_shows_follows_the_shots_panel():
    from chargen.concept_prompts import viewer_shows
    p = _pov()
    assert viewer_shows(p, _shot(angle="front")) and not viewer_shows(p, _shot(angle="back"))
    assert not viewer_shows(_pov(body=()), _shot(angle="front"))  # a bible switched to POV by hand: not marked yet
    assert not viewer_shows(_views(("front",)), _shot(angle="front"))  # not POV


def test_pov_view_panels_are_first_person_views():
    from chargen.concept_prompts import concept_panel_ref
    assert concept_panel_ref(_pov(), "view1").label == "the first-person view of the action on a mannequin"


def test_pov_panel_redraws_the_reference_with_its_camera():
    p = _pov(people=2, views=("below", "front"))
    q = panel_prompt(p, p.panel("view1"), panel_refs(p, "view1"))
    assert q.startswith("Redraw <image1> exactly as it is: the same camera position, angle, lens, framing and crop")
    assert "first-person point of view" in q and "looking up at the people from below" in q
    assert "There are exactly two people in the image. Turn both people into" in q
    assert "and the viewer's own hands, arms or legs at the edge of the frame into grey mannequin" in q
    assert "Replace the background with plain white." in q and "full body" not in q.lower()
    assert "Key elements: hug from behind." in q and q.endswith("No text, no watermark.")
    q2 = panel_prompt(p, p.panel("view2"), panel_refs(p, "view2"))
    assert "The viewer's own body is not in the image." in q2 and "viewer's own hands" not in q2


def test_pov_panel_for_one_person_and_override():
    p = _pov()
    q = panel_prompt(p, p.panel("view1"), panel_refs(p, "view1"))
    assert "There is exactly one person in the image. Turn the person into a plain, featureless" in q
    assert "Keep the objects the person holds exactly as they are." in q
    p.panel("view1").prompt_override = "Just {source1}."
    assert panel_prompt(p, p.panel("view1"), panel_refs(p, "view1")) == "Just <image1>."


VIEWER = Person(gender="1boy", skin="light skin", outfit="suit", role="holds out banknotes to her")


def test_pov_shot_copies_the_panels_camera_and_draws_the_viewers_hands():
    p = _pov()
    s = _shot(angle="front", framing="full_body", cast=[ANNA], viewer=VIEWER)
    refs = shot_refs(p, s)
    assert [r.role for r in refs] == ["concept"]  # no portraits: they turned POV shots to the front (A/B 2026-12-06)
    q = shot_prompt(p, s, refs)
    assert q.startswith("Place the person in a new scene: ")
    assert "Exactly as in <image1>, the person faces the viewer, in exactly the mannequin's pose." in q
    assert ("A new single illustration from a first-person point of view: the camera is the viewer's eyes, with "
            "exactly the camera position, angle, framing and crop of <image1>.") in q
    assert "Expression: gentle smile." in q
    assert "Person 1 is a young adult woman" in q and "<image2>" not in q
    assert ("The viewer is a man with light skin, wearing suit: only their hands and forearms show, exactly where "
            "the viewer's grey mannequin hands are at the edge of <image1>, and nothing else of the viewer's body (no "
            "legs, knees or lap); the viewer holds out banknotes to her.") in q
    assert "<image1> shows the action on a grey mannequin." in q
    assert "<image1> is the first-person view of the action on a mannequin." in q
    assert q.endswith("Exactly one person in the image, plus the viewer's hands, no text, no watermark, no border.")
    assert "full body" not in q and "three-quarter" not in q and "seen from" not in q  # the panel's camera only


def test_pov_shot_without_viewer_body_and_from_behind():
    p = _pov()
    s = _shot(angle="back", framing="full_body", cast=[ANNA], viewer=VIEWER)
    q = shot_prompt(p, s, shot_refs(p, s))
    assert "The viewer's body is not visible: no hands, arms or legs of the viewer in the image." in q
    assert "plus the viewer's hands" not in q and "holds out banknotes" not in q
    assert "Expression:" not in q  # the face cannot be seen from behind
    assert "Exactly as in <image1>, the person faces away from the viewer, their back to the camera, in exactly" in q


def test_pov_shot_with_two_people_and_no_viewer_dealt():
    p = _pov(people=2)
    s = _shot(angle="front", framing="full_body", cast=[ANNA, BEN], viewer=None)
    q = shot_prompt(p, s, shot_refs(p, s))
    assert "The viewer is a person: only their hands" in q
    assert "<image1> shows the action on grey mannequins." in q
    assert "The people perform exactly that action" in q
    assert q.endswith("Exactly two people in the image, plus the viewer's hands, no text, no watermark, no border.")


def test_pov_background_fix_keeps_the_viewers_hands():
    from chargen.concept_prompts import background_fix_prompt
    p = _pov()
    s = _shot(angle="front", framing="full_body", background="cafe", cast=[ANNA], viewer=VIEWER)
    assert "Keep the person and the viewer's hands exactly as they are" in background_fix_prompt(
        p, s, ["white background", "simple background"])
    s.angle = "back"
    assert "Keep the person exactly as they are" in background_fix_prompt(p, s, ["white background", "simple background"])



def test_viewer_shows_without_view_panels():
    from chargen.concept_prompts import viewer_shows
    p = _p(SOLO_ACTION.model_copy(update={"camera": "pov", "viewer_body": [True]}))
    p.panels = []
    assert not viewer_shows(p, _shot(angle="front"))



def test_pov_facing_follows_the_panels_view_and_a_cast_character_keeps_its_sheet():
    from chargen.models import Person
    p = _pov(views=("front", "below"), people=2)
    rika = Person(gender="1girl", character="rika", trigger="rikachr")
    s = _shot(angle="below", framing="full_body", cast=[rika, ANNA], viewer=VIEWER)
    refs = shot_refs(p, s)
    assert [r.role for r in refs] == ["concept", "person1"] and refs[1].panel == "front"
    q = shot_prompt(p, s, refs)
    assert "Exactly as in <image1>, the viewer looks up at the people from below, in exactly the mannequins' poses." in q
    assert "Person 1 is the character in <image2>" in q and "Person 2 is a young adult woman" in q


def test_uses_references_and_uses_depth_follow_the_options():
    from chargen.concept_prompts import uses_depth, uses_references
    assert uses_references(_p(OUTFIT.model_copy(update={"mannequins": False})))
    assert not uses_references(_p(OUTFIT)) and not uses_references(Project(name="c"))
    deep = _p(ACTION.model_copy(update={"depth_panels": True}))
    assert uses_depth(deep, "view1") and not uses_depth(deep, "front") and not uses_depth(_p(ACTION), "view1")
    assert not uses_depth(Project(name="c"), "view1")


def test_an_unlabelled_outfit_view_panel_shows_the_front():
    from chargen.concept_prompts import panel_view
    p = _p(ConceptBible(concept_type="outfit", mannequins=False))
    assert panel_view(p, "view2") == "front"  # actions keep three-quarter (the tagger cannot tell the two apart)
    assert panel_view(_p(ConceptBible(concept_type="action", people=2)), "view2") == "three_quarter"


# ---------- mannequins off: the references are the panels (design 2026-12-08) ----------
def test_reference_panels_are_labelled_as_someone_elses():
    from chargen.concept_prompts import concept_panel_ref
    from chargen.kinds.concept import rebuild_panels
    p = _p(ConceptBible(concept_type="outfit", mannequins=False, views=["front", "side"]))
    rebuild_panels(p)
    assert concept_panel_ref(p, "view2").label == "a full-body side view of the outfit, worn by someone else"
    q = _p(ConceptBible(concept_type="action", people=2, mannequins=False, views=["front", "back"]))
    assert concept_panel_ref(q, "view1").label == "a full-body front view of the action, performed by other people"
    solo = _p(ConceptBible(concept_type="action", people=1, mannequins=False, views=["side"]), n=1)
    assert concept_panel_ref(solo, "view1").label == "a full-body side view of the action, performed by someone else"
    pov = _p(ConceptBible(concept_type="action", people=1, camera="pov", mannequins=False, views=["front"]), n=1)
    assert concept_panel_ref(pov, "view1").label == "the first-person view of the action, performed by someone else"


def _ref_project(bible, views):
    from chargen.kinds.concept import rebuild_panels
    p = _p(bible.model_copy(update={"mannequins": False, "views": views}), n=len(views))
    rebuild_panels(p)
    return p


def test_outfit_shots_copy_the_reference_of_their_angle():
    p = _ref_project(OUTFIT, ["front", "back"])
    refs = shot_refs(p, _shot(angle="back", cast=[BEN]))  # no male twins: men copy the same reference
    assert [(r.role, r.panel) for r in refs] == [("concept", "view2")]
    text = shot_prompt(p, _shot(angle="back"), refs)
    assert "<image1> shows the outfit worn by someone else" in text
    assert "Take only the outfit from <image1>: not the wearer's face, hair, skin color or body." in text
    assert "not those of the person in <image1>" in text
    assert "mannequin" not in text


def test_action_shots_take_only_the_action_and_not_the_reference_clothes():
    bible = ACTION.model_copy(update={"seen_tags": ["white shirt", "black pants", "brown hair", "smile"]})
    p = _ref_project(bible, ["front", "side"])
    s = _shot(angle="side", framing="full_body", cast=[ANNA, BEN])
    text = shot_prompt(p, s, shot_refs(p, s))
    assert "perform exactly the action shown in <image1>" in text
    assert "not those of the people in <image1>" in text
    assert ("Take only the action from <image1>, not the look of the people in it: draw the people with the "
            "appearance described above.") in text
    assert ("The people in <image1> wear white shirt, black pants: nobody in the new image wears those unless their "
            "own description says so.") in text
    assert "mannequin" not in text


def test_solo_action_shots_without_mannequins_and_no_reference_clothes():
    from chargen.concept_prompts import reference_clothes
    p = _ref_project(SOLO_ACTION.model_copy(update={"seen_tags": ["brown hair", "wavecpt"]}), ["front"])
    s = _shot(angle="front", framing="full_body", cast=[ANNA])
    text = shot_prompt(p, s, shot_refs(p, s))
    assert "The person performs exactly the action shown in <image1>" in text
    assert "not those of the person in <image1>" in text
    assert "Take only the action from <image1>, not the look of the person in it" in text
    assert " wear" not in text.split("Take only the action")[1]  # nothing seen to warn about
    assert "mannequin" not in text
    bible = ACTION.model_copy(update={"seen_tags": ["hug from behind", "school uniform", "red hair"] +
                                                   [f"{c} shirt" for c in "abcdefghij"]})
    assert reference_clothes(bible) == ["school uniform"] + [f"{c} shirt" for c in "abcdefg"]  # not the concept's, max 8


def test_reference_clothes_name_garments_only():
    from chargen.concept_prompts import reference_clothes
    # props (an action may be built around them) and accessories are not clothes to avoid; the bare garment words
    # the tagger adds next to any outfit ("shirt" beside "t-shirt") would forbid every planned outfit too
    bible = SOLO_ACTION.model_copy(update={"seen_tags": [
        "white shirt", "shirt", "long sleeves", "short sleeves", "pants", "shoes", "footwear", "headphones",
        "backpack", "shoulder bag", "glasses", "earrings", "necklace", "hair ornament", "mask", "black skirt"]})
    assert reference_clothes(bible) == ["white shirt", "black skirt"]


def test_pov_shots_without_mannequins_copy_the_reference():
    bible = SOLO_ACTION.model_copy(update={"camera": "pov", "viewer_body": [True], "seen_tags": ["white shirt"]})
    p = _ref_project(bible, ["front"])
    s = _shot(angle="front", framing="full_body", cast=[ANNA], viewer=VIEWER)
    refs = shot_refs(p, s)
    assert [(r.role, r.panel) for r in refs] == [("concept", "view1")]
    q = shot_prompt(p, s, refs)
    assert "Exactly as in <image1>, the person faces the viewer, in exactly the pose of the person in <image1>." in q
    assert "exactly where the viewer's hands are at the edge of <image1>" in q
    assert ("<image1> shows the action, performed by someone else. The person performs exactly that action, in "
            "exactly the place and pose of the person in <image1>, with the same contact points.") in q
    assert ("Take only the action from <image1>, not the look of the person in it: draw the person with the "
            "appearance described above.") in q
    assert "The person in <image1> wears white shirt: nobody in the new image wears those" in q
    assert "mannequin" not in q


def test_pov_shots_without_mannequins_for_two_people():
    bible = ACTION.model_copy(update={"camera": "pov", "viewer_body": [False], "slots": []})
    p = _ref_project(bible, ["front"])
    s = _shot(angle="front", framing="full_body", cast=[ANNA, BEN], viewer=VIEWER)
    q = shot_prompt(p, s, shot_refs(p, s))
    assert "in exactly the poses of the people in <image1>." in q
    assert ("<image1> shows the action, performed by other people. The people perform exactly that action, in exactly "
            "the places and poses of the people in <image1>") in q
    assert "Take only the action from <image1>, not the look of the people in it" in q
    assert "mannequin" not in q


def test_depth_panels_ask_for_featureless_mannequins():
    from chargen.concept_prompts import DEPTH_FEATURELESS
    p = _views()
    plain = panel_prompt(p, p.panel("view1"), panel_refs(p, "view1"))
    assert "smooth and featureless" not in plain
    p.bible = p.bible.model_copy(update={"depth_panels": True})
    q = panel_prompt(p, p.panel("view1"), panel_refs(p, "view1"))
    assert DEPTH_FEATURELESS[2] == "The mannequins are smooth and featureless: no clothing, folds, sleeves or hems."
    assert q.endswith(f"{DEPTH_FEATURELESS[2]} No text, no watermark.")
    pov = _pov()
    assert "smooth and featureless" not in panel_prompt(pov, pov.panel("view1"), panel_refs(pov, "view1"))
    pov.bible = pov.bible.model_copy(update={"depth_panels": True})
    q = panel_prompt(pov, pov.panel("view1"), panel_refs(pov, "view1"))
    assert q.endswith("The mannequin is smooth and featureless: no clothing, folds, sleeves or hems. "
                      "No text, no watermark.")
