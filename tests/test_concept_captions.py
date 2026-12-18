from chargen.concept_captions import concept_mismatches, count_tags, nl_instruction, tag_caption
from chargen.models import Candidate, ConceptBible, Panel, Person, Project, RunOptions, Shot

OUTFIT = ConceptBible(concept_type="outfit", trigger="SerafukuCpt", tags=["serafuku", "red neckerchief", "pleated skirt"])
ACTION = ConceptBible(concept_type="action", trigger="backhugcpt", people=2, tags=["hug from behind", "hug"])
TAGS = ["1boy", "solo", "serafuku", "red neckerchief", "pleated skirt", "short hair", "brown hair", "glasses",
        "sitting", "from side", "indoors", "cafe", "anime coloring"]


def _shot(**kw):
    base = dict(id="s1", framing="full_body", angle="side", pose="sitting", expression="smile", background="cafe",
                cast=[Person(gender="1boy")], tagger_tags=TAGS)
    return Shot(**(base | kw))


def _p(bible):
    return Project(name="x", bible=bible)


# ---------- tag captions ----------
def test_concept_tags_are_absorbed_and_the_person_stays_explicit():
    assert tag_caption(_shot(), OUTFIT, RunOptions()) == (
        "1boy, solo, serafukucpt, short hair, brown hair, glasses, sitting, from side, indoors, cafe")


def test_alt_style_keeps_style_tags():
    cap = tag_caption(_shot(style="sketch"), OUTFIT, RunOptions())
    assert cap.startswith("1boy, solo, serafukucpt, sketch,") and "anime coloring" in cap


def test_group_count_tags_come_from_the_tagger_without_solo():
    tags = ["1boy", "1girl", "hug from behind", "hug", "blonde hair", "black hair", "outdoors"]
    cast = [Person(gender="1girl"), Person(gender="1boy")]
    cap = tag_caption(_shot(pose="action", tagger_tags=tags, cast=cast), ACTION, RunOptions())
    assert cap == "1boy, 1girl, backhugcpt, blonde hair, black hair, outdoors"


def test_count_tags_fall_back_to_the_plan():
    assert count_tags([], [Person(gender="1girl"), Person(gender="1girl"), Person(gender="1boy")]) == ["2girls", "1boy"]
    assert count_tags(["solo", "smile"], [Person(gender="1boy")]) == ["1boy"]


# ---------- NL instructions ----------
def test_nl_instructions():
    outfit = nl_instruction(_shot(), OUTFIT, RunOptions())
    assert 'call the outfit only "serafukucpt"' in outfit and "hair color" in outfit and "the pose" in outfit
    assert "Do not describe the art style." in outfit and "which person" not in outfit
    action = nl_instruction(_shot(pose="action", cast=[Person(), Person(gender="1boy")]), ACTION, RunOptions())
    assert 'doing "backhugcpt"' in action and "which person has which appearance" in action and "clothing" in action
    assert "the pose" not in action


# ---------- mismatch flags ----------
def test_missing_concept_tags_and_mannequin_bleed_are_flagged():
    s = _shot(cast=[Person(gender="1boy", hair_color="brown hair")])
    bad = Candidate(id="c", seed=0, tags=["1boy", "solo", "grey skin", "bald", "brown hair", "from side", "cafe", "indoors"])
    problems = concept_mismatches(_p(OUTFIT), s, bad)
    assert any(p.startswith("concept not rendered") for p in problems)
    assert "mannequin traits: bald, grey skin" in problems


def test_planned_hair_color_is_checked_and_groups_may_have_several_people():
    s = _shot(pose="action", cast=[Person(hair_color="red hair"), Person(gender="1boy", hair_color="black hair")])
    c = Candidate(id="c", seed=0, tags=["1boy", "1girl", "hug from behind", "hug", "black hair", "from side", "cafe",
                                        "indoors", "full body"])
    assert concept_mismatches(_p(ACTION), s, c) == ["hair color not as planned: red hair"]
    solo = Candidate(id="c", seed=0, tags=["1girl", "solo", "hug", "hug from behind", "red hair", "black hair",
                                           "from side", "cafe", "indoors", "full body"])
    assert "only one person" in concept_mismatches(_p(ACTION), s, solo)


def test_single_person_concepts_still_flag_extra_people():
    s = _shot(cast=[Person(gender="1boy")])
    c = Candidate(id="c", seed=0, tags=["2boys", *OUTFIT.tags, "from side", "cafe", "indoors", "full body"])
    assert concept_mismatches(_p(OUTFIT), s, c) == ["more than one person"]


def test_panels_only_check_the_concept():
    c = Candidate(id="c", seed=0, tags=["1other", "mannequin", "serafuku"])
    assert concept_mismatches(_p(OUTFIT), Panel(key="front"), c) == [
        "concept not rendered: missing red neckerchief, pleated skirt"]
    assert concept_mismatches(_p(OUTFIT), Panel(key="front"), Candidate(id="c", seed=0)) == []


def test_garment_words_outside_the_concept_are_flagged_on_outfit_shots():
    s = _shot(cast=[Person(gender="1boy")])
    c = Candidate(id="c", seed=0, tags=["1boy", "solo", *OUTFIT.tags, "school uniform", "from side", "cafe",
                                        "indoors", "full body"])
    assert concept_mismatches(_p(OUTFIT), s, c) == ["outfit tags not in the concept: school uniform"]


def test_mannequin_panels_are_checked_for_their_view():
    """Real run: a back panel candidate came out facing the viewer and nothing flagged it."""
    concept = ["serafuku", "red neckerchief", "pleated skirt"]
    front_facing = Candidate(id="c", seed=0, tags=["1girl", "solo", "full body", "facing viewer", *concept])
    assert concept_mismatches(_p(OUTFIT), Panel(key="back"), front_facing) == ["not seen from behind"]
    assert concept_mismatches(_p(OUTFIT), Panel(key="side"), front_facing) == ["not a side view"]
    assert concept_mismatches(_p(OUTFIT), Panel(key="front"), front_facing) == []
    duo = Candidate(id="c", seed=0, tags=["2girls", "from behind", "hug from behind", "hug"])
    assert concept_mismatches(_p(ACTION), Panel(key="back"), duo) == []  # several mannequins are planned


def test_male_panels_are_checked_for_their_view_too():
    front_facing = Candidate(id="c", seed=0, tags=["1boy", "solo", "facing viewer", "serafuku", "red neckerchief"])
    assert concept_mismatches(_p(OUTFIT), Panel(key="back_m"), front_facing) == ["not seen from behind"]


# ---------- interactions: cast characters (2026-12-05) ----------
from chargen.models import CastSlot  # noqa: E402

PIGGY = ConceptBible(concept_type="action", trigger="XyzPiggyback", people=2, tags=["piggyback"])
RIKA = Person(gender="1girl", character="Rika", trigger="RikaChan", identity=["red hair", "green eyes", "ahoge"])
BEN = Person(gender="1boy", body="muscular", hair_color="red hair", hair_style="short hair")
PIGGY_TAGS = ["1boy", "1girl", "piggyback", "red hair", "green eyes", "ahoge", "short hair", "muscular", "park",
              "from side"]


def test_character_trigger_follows_the_concept_trigger():
    caption = tag_caption(_shot(cast=[BEN, RIKA], tagger_tags=PIGGY_TAGS), PIGGY, RunOptions())
    assert caption.startswith("1boy, 1girl, xyzpiggyback, rikachan, ")


def test_character_identity_is_pruned_unless_someone_else_was_planned_with_it():
    caption = tag_caption(_shot(cast=[BEN, RIKA], tagger_tags=PIGGY_TAGS), PIGGY, RunOptions())
    assert "green eyes" not in caption and "ahoge" not in caption  # Rika's: absorbed by her trigger
    assert "red hair" in caption  # Ben was planned with red hair, and tags cannot say whose it is
    assert caption == "1boy, 1girl, xyzpiggyback, rikachan, red hair, short hair, muscular, park, from side"


def test_caption_without_a_character_is_unchanged():
    caption = tag_caption(_shot(cast=[BEN, BEN], tagger_tags=PIGGY_TAGS), PIGGY, RunOptions())
    assert caption.startswith("1boy, 1girl, xyzpiggyback, red hair, green eyes, ahoge,")


ROLES = PIGGY.model_copy(update={"slots": [CastSlot(role="carries the other on their back"),
                                           CastSlot(role="rides on the other's back")]})


def test_nl_names_roles_and_characters():
    cast = [BEN.model_copy(update={"role": "carries the other on their back"}),
            RIKA.model_copy(update={"role": "rides on the other's back"})]
    text = nl_instruction(_shot(cast=cast), ROLES.model_copy(update={"slots": []}), RunOptions())  # as dealt
    assert "do not describe the body positions it involves beyond saying who does what." in text
    assert "Say who does what: one person carries the other on their back; one person rides on the other's back." in text
    assert ('The person who rides on the other\'s back is "rikachan": call her only "rikachan" and do not describe '
            'her appearance.') in text
    assert "Describe the appearance of everyone else: hair color, hairstyle, skin and build, and their clothing." in text


def test_nl_character_without_a_role_is_named_by_gender():
    text = nl_instruction(_shot(cast=[RIKA, BEN]), PIGGY, RunOptions())
    assert 'The woman is "rikachan": call her only "rikachan"' in text and "Say who does what" not in text


def test_nl_everyone_a_character():
    natsume = RIKA.model_copy(update={"character": "Natsume", "trigger": "natsu", "gender": "1boy"})
    text = nl_instruction(_shot(cast=[natsume, RIKA]), PIGGY, RunOptions())
    assert 'The man is "natsu": call him only "natsu" and do not describe his appearance.' in text
    assert "appearance:" not in text and "Make clear" not in text  # nobody left to describe


def test_nl_without_characters_or_roles_is_unchanged():
    text = nl_instruction(_shot(cast=[BEN, BEN]), PIGGY, RunOptions())
    assert "Describe each person's appearance" in text and "Make clear which person has which appearance." in text


def test_wrong_number_of_people():
    p = _p(PIGGY)
    flags = concept_mismatches(p, _shot(cast=[BEN, BEN]), Candidate(id="c", seed=0, tags=["3girls", "piggyback"]))
    assert "3 people instead of 2" in flags
    flags = concept_mismatches(p, _shot(cast=[BEN, BEN]), Candidate(id="c", seed=0, tags=["1boy", "1girl", "piggyback"]))
    assert not any("people instead" in f for f in flags)
    flags = concept_mismatches(p, _shot(cast=[BEN, BEN]), Candidate(id="c", seed=0, tags=["1girl", "solo", "piggyback"]))
    assert "only one person" in flags and not any("people instead" in f for f in flags)  # said once


def test_character_off_model():
    p = _p(PIGGY)
    shot = _shot(cast=[BEN, RIKA])
    flags = concept_mismatches(p, shot, Candidate(id="c", seed=0, tags=["1boy", "1girl", "piggyback", "blue hair"]))
    assert "Rika off-model: missing red hair, green eyes, ahoge" in flags
    flags = concept_mismatches(p, shot, Candidate(id="c", seed=0, tags=["1boy", "1girl", "piggyback", "red hair",
                                                                         "green eyes"]))
    assert not any("off-model" in f for f in flags)  # one tag missed: the tagger misses single tags


def test_count_flag_with_multiple_girls_and_one_person():
    p = _p(PIGGY)
    tags = ["3girls", "multiple girls", "piggyback"]
    assert "3 people instead of 2" in concept_mismatches(p, _shot(cast=[BEN, BEN]), Candidate(id="c", seed=0, tags=tags))
    flags = concept_mismatches(p, _shot(cast=[BEN, BEN]), Candidate(id="c", seed=0, tags=["1girl", "piggyback"]))
    assert "1 person instead of 2" in flags


def test_off_model_ignores_the_face_from_behind():
    p = _p(PIGGY)
    shot = _shot(angle="back", cast=[BEN, RIKA])
    flags = concept_mismatches(p, shot, Candidate(id="c", seed=0, tags=["1boy", "1girl", "piggyback", "red hair"]))
    assert not any("off-model" in f for f in flags)  # green eyes cannot be seen; ahoge alone is not most
    flags = concept_mismatches(p, shot, Candidate(id="c", seed=0, tags=["1boy", "1girl", "piggyback", "blue hair"]))
    assert "Rika off-model: missing red hair, ahoge" in flags


def test_two_characters_in_one_caption():
    natsume = Person(gender="1boy", character="Natsume", trigger="natsu", identity=["black hair", "ahoge"])
    tags = ["1boy", "1girl", "piggyback", "red hair", "green eyes", "ahoge", "black hair", "park"]
    assert tag_caption(_shot(cast=[natsume, RIKA], tagger_tags=tags), PIGGY, RunOptions()) == (
        "1boy, 1girl, xyzpiggyback, natsu, rikachan, park")


def test_three_people_one_character_keeps_the_who_has_what_rule():
    shot = _shot(cast=[BEN, RIKA, BEN.model_copy(update={"hair_color": "blue hair"})])
    text = nl_instruction(shot, PIGGY.model_copy(update={"people": 3}), RunOptions())
    assert "Describe the appearance of everyone else" in text and "Make clear which person has which" in text


# ---------- POV ----------
POV = ConceptBible(concept_type="action", camera="pov", trigger="paycpt", tags=["banknote"])


def test_pov_tags_follow_the_triggers():
    s = _shot(angle="front", cast=[Person(gender="1girl")],
              tagger_tags=["1girl", "1boy", "banknote", "red dress", "pov hands", "pov", "smile"])
    assert tag_caption(s, POV, RunOptions()) == "1girl, 1boy, paycpt, pov, pov hands, red dress, smile"


def test_scene_captions_keep_pov_where_the_tagger_put_it():
    s = _shot(cast=[Person(gender="1girl")], tagger_tags=["1girl", "red dress", "pov", "smile"])
    b = POV.model_copy(update={"camera": "scene"})
    assert tag_caption(s, b, RunOptions()) == "1girl, solo, paycpt, red dress, pov, smile"


def test_pov_nl_caption_explains_the_viewer():
    s = _shot(cast=[Person()])
    q = nl_instruction(s, POV, RunOptions())
    assert "The image is seen through the viewer's eyes: the viewer is not a person in the scene." in q
    assert "seen through the viewer's eyes" not in nl_instruction(s, POV.model_copy(update={"camera": "scene"}),
                                                                   RunOptions())


def _pov_project(people=1):
    """Panels: view1 at eye level with the viewer's hands, view2 facing away without them."""
    p = Project(name="pv", input_images=["input/ref1.png", "input/ref2.png"],
                bible=POV.model_copy(update={"people": people, "views": ["front", "back"],
                                             "viewer_body": [True, False]}))
    for pl in p.panels:
        pl.candidates = [Candidate(id="c", seed=0, status="done", path=f"sheet/{pl.key}_c.png")]
        pl.approved = "c"
    return p


def _check(p, angle, tags, n=1):
    cast = [Person(gender="1girl")] * n
    s = _shot(angle=angle, framing="full_body", background="cafe", cast=cast, viewer=Person(gender="1boy"))
    return concept_mismatches(p, s, Candidate(id="c", seed=0, tags=tags))


def test_pov_checks_count_the_viewers_hands():
    p = _pov_project()
    assert _check(p, "front", ["1girl", "1boy", "pov", "pov hands", "banknote", "cafe"]) == []
    assert _check(p, "front", ["1girl", "solo", "pov", "pov hands", "banknote", "cafe"]) == []  # hands not counted
    assert _check(p, "front", ["1girl", "pov", "banknote", "cafe"]) == ["viewer's hands missing"]
    assert _check(p, "front", ["1girl", "1boy", "pov hands", "banknote", "cafe"]) == ["not a POV image"]
    # no viewer's hands: the tagger rarely says pov for a camera alone (real run: 0/20), so nothing to check
    assert _check(p, "back", ["1girl", "banknote", "cafe"]) == []
    assert _check(p, "front", ["3girls", "pov", "pov hands", "banknote", "cafe"]) == \
        ["counted 3girls instead of 1girl and the viewer"]
    # the viewer is a man: a second woman is someone else
    assert _check(p, "front", ["2girls", "pov", "pov hands", "banknote", "cafe"]) == \
        ["counted 2girls instead of 1girl and the viewer"]


def test_pov_checks_without_viewer_body():
    p = _pov_project()
    # facing away: no "not seen from behind" (the camera is the panel's), but a plain background is flagged
    assert _check(p, "back", ["1girl", "solo", "pov", "banknote", "white background", "simple background"]) == \
        ["plain background instead of cafe"]
    assert _check(p, "back", ["1girl", "1boy", "pov", "banknote", "cafe"]) == ["counted 1girl, 1boy instead of 1girl"]
    assert _check(p, "back", ["1girl", "pov", "pov hands", "banknote", "cafe"]) == ["viewer's hands drawn"]
    assert _check(p, "back", ["multiple girls", "pov", "banknote", "cafe"]) == ["more than one person"]
    p2 = _pov_project(people=2)
    assert _check(p2, "back", ["1girl", "solo", "pov", "banknote", "cafe"], n=2) == ["only one person"]


def test_pov_panels_check_only_the_concept():
    p = _pov_project()
    c = Candidate(id="c", seed=0, tags=["mannequin", "from behind", "white background"])
    assert concept_mismatches(p, p.panel("view2"), c) == ["concept not rendered: missing banknote"]



def test_pov_count_check_knows_the_genders():
    p = _pov_project(people=2)  # two women on screen, a male viewer
    assert _check(p, "front", ["2girls", "1boy", "pov", "pov hands", "banknote", "cafe"], n=2) == []
    assert _check(p, "front", ["1girl", "1boy", "pov", "pov hands", "banknote", "cafe"], n=2) == \
        ["counted 1girl, 1boy instead of 2girls and the viewer"]  # the spike's lost second person


def test_pov_tag_caption_counts_the_viewers_hands():
    viewer = Person(gender="1boy")
    s = _shot(angle="front", cast=[Person(gender="1girl")], viewer=viewer,
              tagger_tags=["1girl", "solo", "banknote", "pov hands", "pov"])
    assert tag_caption(s, POV, RunOptions()) == "1girl, 1boy, paycpt, pov, pov hands"
    s.tagger_tags = ["banknote", "pov hands", "pov"]  # nothing counted: the plan, with the viewer
    assert tag_caption(s, POV, RunOptions()) == "1girl, 1boy, paycpt, pov, pov hands"
    s.tagger_tags = ["1girl", "solo", "banknote", "pov"]  # no hands seen: no viewer in the count
    assert tag_caption(s, POV, RunOptions()) == "1girl, solo, paycpt, pov"
    # the tagger rarely says pov without the viewer's hands (real run: 0/20): every POV caption has it all the same
    s.tagger_tags = ["1girl", "solo", "banknote", "from below"]
    assert tag_caption(s, POV, RunOptions()) == "1girl, solo, paycpt, pov, from below"


def test_pov_nl_caption_names_a_lone_cast_character():
    rika = Person(gender="1girl", character="rika", trigger="rikachan", role="takes his hand")
    s = _shot(angle="front", cast=[rika])
    q = nl_instruction(s, POV, RunOptions())
    assert 'is "rikachan": call her only "rikachan"' in q and "one person takes his hand" in q


# ---------- mannequins off: the shots copy the references (design 2026-12-08) ----------
LIFT_TAGS = ["1boy", "1girl", "white shirt", "black hair", "brown hair", "lifting person", "colored skin"]


def _lift(mannequins: bool):
    from chargen.kinds.concept import rebuild_panels
    bible = ConceptBible(concept_type="action", people=2, mannequins=mannequins, views=["front"],
                         tags=["lifting person"], seen_tags=["white shirt", "black pants", "brown hair", "smile"])
    p = Project(name="x", bible=bible, input_images=["input/ref1.png"])
    rebuild_panels(p)
    lifter = Person(gender="1boy", hair_color="black hair", outfit="leather jacket, jeans")
    s = Shot(id="s001", framing="full_body", angle="front", pose="standing", expression="smile",
             background="cafe", cast=[lifter, Person(gender="1girl", hair_color="brown hair")])
    return p, s, Candidate(id="c1", seed=0, status="done", path="shots/a.png", tags=LIFT_TAGS)


def test_reference_look_is_flagged_when_the_mannequins_are_off():
    p, s, c = _lift(mannequins=False)
    problems = concept_mismatches(p, s, c)
    assert "looks like the reference people: white shirt" in problems  # brown hair was planned for person 2
    assert not any(x.startswith("mannequin traits") for x in problems)  # no mannequin to copy
    s.cast[0] = s.cast[0].model_copy(update={"outfit": "white shirt, jeans"})  # planned: not a leak
    assert not any(x.startswith("looks like") for x in concept_mismatches(p, s, c))


def test_mannequin_projects_keep_the_bleed_check_and_no_leak_check():
    p, s, c = _lift(mannequins=True)
    problems = concept_mismatches(p, s, c)
    assert "mannequin traits: colored skin" in problems
    assert not any(x.startswith("looks like") for x in problems)


def test_reference_look_ignores_expressions_and_poses():
    from chargen.concept_captions import reference_look
    from chargen.tags import classify
    from chargen.models import TagCategory
    p, s, _ = _lift(mannequins=False)
    p.bible.seen_tags = ["smile", "standing", "looking at viewer", "blue eyes", "red scarf", "red hair"]
    assert classify("smile") == TagCategory.OTHER
    # eye colour is never planned: a render cannot contradict the plan with it
    assert reference_look(p, s, ["smile", "standing", "looking at viewer", "blue eyes", "red scarf",
                                 "red hair"]) == ["red scarf", "red hair"]
    s.viewer = Person(gender="1boy", outfit="red scarf")  # a POV viewer's planned scarf is not a leak
    assert reference_look(p, s, ["blue eyes", "red scarf"]) == []


def test_shoes_belts_and_a_top_under_a_planned_jacket_are_not_flagged():
    """Final review (GPU check: the flag fired on 48/48 shots, clean ones too): the pool outfits never name shoes,
    socks or belts, and a planned jacket the render shows has a top under it the plan does not set."""
    from chargen.concept_captions import reference_look
    p, s, _ = _lift(mannequins=False)  # the lifter is planned in "leather jacket, jeans"
    p.bible.seen_tags = ["white shirt", "t-shirt", "black pants", "belt", "white footwear", "sneakers", "socks",
                         "boots"]
    tags = ["1boy", "1girl", "black hair", "brown hair", "lifting person", "leather jacket", "open jacket",
            "white shirt", "t-shirt", "jeans", "belt", "white footwear", "sneakers", "socks", "boots"]
    assert reference_look(p, s, tags) == []
    # no jacket drawn: the tee is the reference's
    assert reference_look(p, s, [t for t in tags if "jacket" not in t]) == ["white shirt", "t-shirt"]
    assert reference_look(p, s, [*tags, "black pants"]) == ["black pants"]  # the reference's trousers still flag


def test_a_render_that_follows_the_plan_is_not_flagged():
    """Realistic tagger output (review of Batch B): the plain garment words beside a planned outfit, the hair length a
    ponytail implies, eye colour and breasts are seen on any woman, so they say nothing about the reference."""
    from chargen.kinds.concept import rebuild_panels
    bible = ConceptBible(concept_type="action", people=1, mannequins=False, views=["front"], tags=["waving"],
                         seen_tags=["long hair", "brown hair", "blue eyes", "breasts", "shirt", "long sleeves",
                                    "pants", "shoes", "white shirt", "sneakers", "black skirt"])
    p = Project(name="x", bible=bible, input_images=["input/ref1.png"])
    rebuild_panels(p)
    girl = Person(gender="1girl", hair_color="blonde hair", hair_style="ponytail", skin="pale skin",
                  outfit="t-shirt, jeans")
    s = Shot(id="s001", framing="full_body", angle="front", pose="standing", expression="smile", background="cafe",
             cast=[girl])
    tags = ["1girl", "blonde hair", "ponytail", "long hair", "blue eyes", "breasts", "t-shirt", "shirt", "jeans",
            "pants", "denim", "shoes", "waving", "white shirt"]  # a white t-shirt: the plan did not set its color
    c = Candidate(id="c1", seed=0, status="done", path="shots/a.png", tags=tags)
    assert not any(x.startswith("looks like") for x in concept_mismatches(p, s, c))
    c.tags = [*tags, "black skirt"]  # a reference garment no planned one accounts for is still a leak
    assert "looks like the reference people: black skirt" in concept_mismatches(p, s, c)
    c.tags = [*tags, "sneakers"]  # but not shoes: the pool outfits never name them (final review)
    assert not any(x.startswith("looks like") for x in concept_mismatches(p, s, c))
    # what the plan does control still counts: the reference's brown hair instead of the planned blonde
    c.tags = [*tags[:1], "brown hair", *tags[2:]]
    assert "looks like the reference people: brown hair" in concept_mismatches(p, s, c)
    # a hair length the plan set is controlled too
    s.cast[0] = girl.model_copy(update={"hair_style": "short hair"})
    c.tags = tags
    assert "looks like the reference people: long hair" in concept_mismatches(p, s, c)


def test_outfit_shots_report_a_stray_garment_once():
    from chargen.kinds.concept import rebuild_panels
    bible = ConceptBible(concept_type="outfit", mannequins=False, views=["front"], tags=["serafuku", "pleated skirt"],
                         seen_tags=["sneakers", "brown hair"])
    p = Project(name="x", bible=bible, input_images=["input/ref1.png"])
    rebuild_panels(p)
    s = Shot(id="s001", framing="full_body", angle="front", pose="standing", expression="smile", background="cafe",
             cast=[Person(gender="1girl", hair_color="black hair")])
    c = Candidate(id="c1", seed=0, status="done", path="shots/a.png",
                  tags=["1girl", "serafuku", "pleated skirt", "sneakers", "black hair", "brown hair"])
    problems = concept_mismatches(p, s, c)
    assert "outfit tags not in the concept: sneakers" in problems
    assert not any("sneakers" in x for x in problems if x.startswith("looks like"))  # reported once
    assert "looks like the reference people: brown hair" in problems  # the look is still checked
