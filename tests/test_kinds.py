import random

from chargen.kinds import kind_of
from chargen.kinds.character import CHARACTER
from chargen.models import Project
from chargen.vocab import AXES, PANEL_KEYS


def test_existing_projects_are_characters():
    p = Project(name="x")
    k = kind_of(p)
    assert k is CHARACTER and k.panel_keys(p) == PANEL_KEYS and k.axes(p) is AXES
    assert k.default_trigger(p) == "xchr" and k.export_prefix == "character"
    assert [r.role for r in k.panel_refs(p, "back")] == ["original", "front"]


def _concept(concept_type="outfit", people=1, shots=6):
    from chargen.concept_vocab import ACTION_PANELS, OUTFIT_PANELS
    from chargen.models import ConceptBible, Panel, RunOptions
    keys = OUTFIT_PANELS if concept_type == "outfit" else ACTION_PANELS
    return Project(name="c", input_images=["input/ref1.png"], panels=[Panel(key=k) for k in keys],
                   bible=ConceptBible(concept_type=concept_type, people=people, trigger="ccpt"),
                   options=RunOptions(shot_count=shots, outfit_mode="varied"))


def test_concept_kind_plans_shots_with_a_cast():
    from chargen.kinds.concept import CONCEPT
    p = _concept("action", people=2)
    assert kind_of(p) is CONCEPT and CONCEPT.panel_keys(p) == ["front", "three_quarter", "side"]
    assert CONCEPT.default_trigger(p) == "ccpt" and CONCEPT.export_prefix == "concept"
    shots = CONCEPT.generate_shots(p)
    assert len(shots) == 6 and all(len(s.cast) == 2 and s.pose == "action" and s.outfit is None for s in shots)
    assert all(CONCEPT.shot_size(p, s)[0] > CONCEPT.shot_size(p, s)[1] for s in shots)  # groups: landscape
    assert CONCEPT.sheet_shots(p) == []  # mannequins never enter the dataset
    assert shots == CONCEPT.generate_shots(p)  # seeded


def test_outfit_concept_shots_keep_poses_and_have_one_person():
    from chargen.kinds.concept import CONCEPT
    p = _concept("outfit", shots=12)
    shots = CONCEPT.generate_shots(p)
    assert all(len(s.cast) == 1 for s in shots) and len({s.pose for s in shots}) > 1
    assert all(s.outfit is None for s in shots)  # outfit_mode is ignored: the concept is the outfit


def test_concept_fill_shot_can_force_a_cast_trait():
    import random
    from chargen.kinds.concept import CONCEPT
    p = _concept()
    s = CONCEPT.fill_shot(p, "cast.hair_color", "red hair", random.Random(1))
    assert s.cast[0].hair_color == "red hair" and s in p.shots
    t = CONCEPT.fill_shot(p, "background", "night", random.Random(1))
    assert t.background == "night" and len(t.cast) == 1


def test_outfit_casts_never_carry_a_pool_outfit_and_projects_get_their_own_people():
    from chargen.kinds.concept import CONCEPT
    p = _concept("outfit", shots=8)
    shots = CONCEPT.generate_shots(p)
    assert all(s.cast[0].outfit == "" for s in shots)
    other = p.model_copy(update={"name": "d"})
    assert [s.cast for s in CONCEPT.generate_shots(other)] != [s.cast for s in shots]


def test_action_plans_stop_early_when_the_bound_is_out_of_reach(monkeypatch):
    from chargen import shotlist
    from chargen.concept_vocab import ACTION_AXES
    from chargen.models import RunOptions
    deals = []
    real = shotlist._deal
    monkeypatch.setattr(shotlist, "_deal", lambda *a: deals.append(1) or real(*a))
    shots = shotlist.generate_shots(RunOptions(shot_count=100), axes=ACTION_AXES, pair=("framing", "angle"))
    assert len(shots) == 100 and len(deals) < shotlist._RESTARTS  # not every restart for an unreachable bound


def test_single_casts_can_be_same_gender_pairs():
    """Review D: drawing one 2-person cast at a time from [1girl, 1boy] always gave a mixed pair."""
    from chargen.kinds.concept import CONCEPT
    p = _concept("action", people=2)
    pairs = {tuple(sorted(x.gender for x in CONCEPT.new_casts(p, 1, seed)[0])) for seed in range(40)}
    assert ("1girl", "1girl") in pairs and ("1boy", "1boy") in pairs and ("1boy", "1girl") in pairs


def test_panel_sources():
    from chargen.kinds import kind_of
    from chargen.concept_vocab import concept_panel_keys
    from chargen.models import ConceptBible, Panel
    p = Project(name="x", bible=ConceptBible(concept_type="outfit"), input_images=["input/ref1.png"],
                panels=[Panel(key=k) for k in concept_panel_keys("outfit", "both")])
    k = kind_of(p)
    assert [k.panel_source(p, x) for x in k.panel_keys(p)] == [None, "front", "front", "front", "side", "back"]
    assert kind_of(p).panel_label(p, "back_m") == "a full-body back view, male mannequin"
    rika = Project(name="r")
    assert [kind_of(rika).panel_source(rika, x.key) for x in rika.panels][:2] == [None, "front"]


def test_a_one_gender_trait_fills_a_person_of_that_gender():
    import random
    from chargen.kinds.concept import CONCEPT
    from chargen.models import ConceptBible
    p = Project(name="x", bible=ConceptBible(concept_type="action", trigger="t", genders="both"),
                input_images=["input/ref1.png"])
    for i in range(10):
        shot = CONCEPT.fill_shot(p, "cast.hair_style", "buzz cut", random.Random(i))
        assert shot.cast[0].hair_style == "buzz cut" and shot.cast[0].gender == "1boy"
        assert shot.cast[0].body not in p.options.subject_pool["body:1girl"]  # redrawn as a man, not relabelled


def test_filling_a_gender_redraws_the_person_as_that_gender():
    # batch B review: a +1 for "1boy" relabelled a woman's draw and gave men sundresses and twin braids
    import random
    from chargen.kinds.concept import CONCEPT
    from chargen.models import ConceptBible
    p = Project(name="x", bible=ConceptBible(concept_type="action", trigger="t", genders="both"),
                input_images=["input/ref1.png"])
    pool = p.options.subject_pool
    women_only = {*pool["body:1girl"], *pool["hair_style:1girl"], *pool["outfit:1girl"]}
    for i in range(40):
        man = CONCEPT.fill_shot(p, "cast.gender", "1boy", random.Random(i)).cast[0]
        assert man.gender == "1boy" and not {man.body, man.hair_style, man.outfit} & women_only


def test_a_value_in_both_gender_lists_keeps_either_gender():
    import random
    from chargen.kinds.concept import CONCEPT
    from chargen.models import ConceptBible
    p = Project(name="x", bible=ConceptBible(concept_type="action", trigger="t", genders="both"),
                input_images=["input/ref1.png"])
    p.options.subject_pool |= {"hair_style:1girl": ["side braid"], "hair_style:1boy": ["side braid"]}  # not shared
    genders = {CONCEPT.fill_shot(p, "cast.hair_style", "side braid", random.Random(i)).cast[0].gender for i in range(30)}
    assert genders == {"1girl", "1boy"}


def test_outfit_concepts_never_draw_outfits_from_any_list():
    from chargen.kinds.concept import CONCEPT
    from chargen.models import ConceptBible
    p = Project(name="x", bible=ConceptBible(concept_type="outfit", trigger="t", genders="both"),
                input_images=["input/ref1.png"])
    assert "outfit:1girl" in p.options.subject_pool  # the default pool has a women's outfit list
    assert all(x.outfit == "" for cast in CONCEPT.new_casts(p, 20, 0) for x in cast)


# ---------- interactions (2026-12-05) ----------
def _rika(share=100):
    from chargen.models import CastSlot
    return CastSlot(role="rides", character="Rika", share=share, trigger="rikachan", subject="1girl",
                    identity=["red hair"])


def test_interaction_casts_get_their_characters():
    from chargen.kinds.concept import CONCEPT
    from chargen.models import CastSlot
    p = _concept("action", people=2, shots=10)
    p.bible.slots = [CastSlot(), _rika(50)]
    shots = CONCEPT.generate_shots(p)
    assert sum(s.cast[1].character == "Rika" for s in shots) == 5
    assert not any(s.cast[0].is_character() for s in shots)


def test_one_person_actions_and_outfits_never_cast_characters():
    from chargen.kinds.concept import CONCEPT
    p = _concept("action", people=1, shots=4)
    p.bible.slots = [_rika()]
    assert not any(s.cast[0].is_character() for s in CONCEPT.generate_shots(p))


def test_fill_in_forces_its_trait_on_a_pool_person():
    import random
    from chargen.kinds.concept import CONCEPT
    from chargen.models import CastSlot
    p = _concept("action", people=2, shots=2)
    p.bible.slots = [_rika(), CastSlot()]
    p.shots = CONCEPT.generate_shots(p)
    shot = CONCEPT.fill_shot(p, "cast.hair_color", "pink hair", random.Random(3))
    assert shot.cast[0].character == "Rika" and shot.cast[1].hair_color == "pink hair"
    p.bible.slots = [_rika(), _rika().model_copy(update={"character": "Natsume"})]
    shot = CONCEPT.fill_shot(p, "cast.hair_color", "pink hair", random.Random(3))
    assert all(c.is_character() and c.hair_color == "" for c in shot.cast)  # nobody to give it to


def _interaction(views=("side", "back")):
    from chargen.models import ConceptBible, Panel, RunOptions
    n = len(views)
    return Project(name="i", input_images=[f"input/ref{i}.png" for i in range(1, n + 1)],
                   panels=[Panel(key=f"view{i}") for i in range(1, n + 1)],
                   bible=ConceptBible(concept_type="action", people=2, trigger="icpt", views=list(views)),
                   options=RunOptions(shot_count=6))


def test_old_two_person_action_keeps_its_panels():
    from chargen.kinds.concept import CONCEPT
    p = _concept("action", people=2)
    assert CONCEPT.panel_keys(p) == ["front", "three_quarter", "side"]
    assert CONCEPT.panel_source(p, "side") == "front"


def test_view_panels_are_drawn_first_and_labelled():
    from chargen.kinds.concept import CONCEPT
    p = _interaction()
    assert CONCEPT.panel_keys(p) == ["view1", "view2"]
    assert CONCEPT.panel_source(p, "view2") is None
    assert CONCEPT.panel_label(p, "view2") == "reference 2, back view"
    p.bible.views = ["side"]  # a view list cut short: three-quarter until the user labels it
    assert CONCEPT.panel_label(p, "view2") == "reference 2, three-quarter view"


def test_rebuild_panels_keeps_what_stays():
    from chargen.kinds.concept import rebuild_panels
    from chargen.models import Candidate
    p = _concept("action", people=1)
    p.input_images = ["input/ref1.png", "input/ref2.png"]
    p.panel("front").candidates = [Candidate(id="c", seed=0)]
    rebuild_panels(p)
    assert [x.key for x in p.panels] == ["front", "three_quarter", "side"] and p.panel("front").candidates
    p.bible.people = 2
    rebuild_panels(p)
    assert [x.key for x in p.panels] == ["view1", "view2"]


def test_interaction_angles_come_from_the_view_panels():
    from chargen.kinds.concept import CONCEPT
    p = _interaction(("side", "side", "back"))
    assert list(CONCEPT.axes(p)["angle"]) == ["side", "back"]
    assert {s.angle for s in CONCEPT.generate_shots(p)} <= {"side", "back"}
    assert "front" in CONCEPT.axes(_concept("action", people=2))["angle"]  # an old group action: every angle


def test_view_panel_checks_its_view():
    from chargen.kinds.concept import CONCEPT
    from chargen.models import Candidate
    p = _interaction(("back",))
    flags = CONCEPT.mismatches(p, p.panel("view1"), Candidate(id="c", seed=0, tags=["2girls", "hug"]))
    assert any(f.startswith("not ") for f in flags)  # labelled back, not read as from behind
    p.bible.views = ["front"]
    assert not CONCEPT.mismatches(p, p.panel("view1"), Candidate(id="c", seed=0, tags=["2girls", "hug"]))


def test_fill_for_a_gender_never_changes_a_fixed_slot():
    from chargen.kinds.concept import CONCEPT
    from chargen.models import CastSlot
    p = _interaction()
    p.options.subject_pool = {"gender": ["1girl", "1boy"], "hair_style:1boy": ["buzz cut"],
                              "hair_style:1girl": ["twintails"]}
    p.bible.slots = [CastSlot(gender="1girl"), CastSlot()]
    for i in range(10):
        cast = CONCEPT.fill_shot(p, "cast.gender", "1boy", random.Random(i)).cast
        assert cast[0].gender == "1girl" and cast[1].gender == "1boy"
        cast = CONCEPT.fill_shot(p, "cast.hair_style", "buzz cut", random.Random(i)).cast
        assert cast[0].gender == "1girl" and (cast[1].gender, cast[1].hair_style) == ("1boy", "buzz cut")


# ---------- POV viewers ----------
def _pov_project(**bible):
    from chargen.kinds.concept import rebuild_panels
    from chargen.models import CastSlot, ConceptBible
    b = dict(concept_type="action", camera="pov", people=1, views=["front"],
             viewer=CastSlot(role="holds her hand", gender="1boy")) | bible
    p = Project(name="pv", input_images=["input/ref1.png"], bible=ConceptBible(**b))
    rebuild_panels(p)
    return p


def test_pov_shots_get_a_viewer_and_scene_shots_none():
    from chargen.kinds.concept import CONCEPT, rebuild_panels
    from chargen.models import ConceptBible
    p = _pov_project()
    shots = CONCEPT.generate_shots(p)
    assert shots and all(s.viewer and s.viewer.gender == "1boy" and s.viewer.role == "holds her hand" for s in shots)
    assert all(len(s.cast) == 1 and not s.cast[0].role for s in shots)  # the viewer is not on screen
    assert CONCEPT.fill_shot(p, None, None, random.Random(1)).viewer is not None
    p.bible = ConceptBible(concept_type="action", people=1)
    rebuild_panels(p)
    assert all(s.viewer is None for s in CONCEPT.generate_shots(p))
    assert CONCEPT.fill_shot(p, None, None, random.Random(1)).viewer is None


def test_deal_gives_new_people_and_viewers():
    from chargen.kinds.concept import CONCEPT
    p = _pov_project(viewer={})
    shots = CONCEPT.generate_shots(p)
    for s in shots:
        s.cast, s.viewer = [], None
    CONCEPT.deal(p, shots, 7)
    assert all(len(s.cast) == 1 and s.viewer is not None for s in shots)
    assert {s.viewer.gender for s in shots} == {"1girl", "1boy"}  # no gender set: dealt from "Who"


def test_pov_plans_no_framing_and_labels_the_viewers_gaze():
    from chargen.kinds.concept import CONCEPT
    from chargen.models import Candidate
    p = _pov_project(views=["front", "below"])
    p.input_images = ["input/ref1.png", "input/ref2.png"]
    from chargen.kinds.concept import rebuild_panels
    rebuild_panels(p)
    p.input_sizes = [(1256, 1672), (1920, 1080)]
    for pl in p.panels:
        pl.candidates = [Candidate(id="c", seed=0, status="done", path=f"sheet/{pl.key}_c.png")]
        pl.approved = "c"
    assert list(CONCEPT.axes(p)["framing"]) == ["full_body"]  # no framing axis: the panel's crop is kept
    assert sorted(CONCEPT.axes(p)["angle"]) == ["below", "front"]
    assert CONCEPT.panel_label(p, "view2") == "reference 2, looking up at them"
    assert CONCEPT.panel_size(p, "view1") == (1152, 1536) and CONCEPT.panel_size(p, "view2") == (1664, 928)
    shot = CONCEPT.generate_shots(p)[0]
    shot.angle = "below"
    assert CONCEPT.shot_size(p, shot) == (1664, 928)  # the panel's reference shape
    assert CONCEPT.reframe(p, shot) is None
    p.input_sizes = []  # an old project: as other concepts
    assert CONCEPT.panel_size(p, "view1") == (1152, 1536)


def test_scene_fill_ins_draw_as_before_pov():
    """Pinned from feat/interactions (before POV): a scene action's fill-in shots draw no viewer number."""
    from chargen.kinds.concept import CONCEPT, rebuild_panels
    from chargen.models import CastSlot, ConceptBible
    got = []
    for people, slots in ((1, []), (2, [CastSlot(role="hugs", gender="1boy"), CastSlot()])):
        p = Project(name="pin", input_images=["input/ref1.png", "input/ref2.png"],
                    bible=ConceptBible(concept_type="action", people=people, views=["front", "side"], slots=slots))
        rebuild_panels(p)
        p.shots = CONCEPT.generate_shots(p)
        for s in (CONCEPT.fill_shot(p, None, None, random.Random(5)),
                  CONCEPT.fill_shot(p, "cast.hair_color", "blue hair", random.Random(6))):
            assert s.viewer is None
            got.append((s.framing, s.angle, s.expression, s.background,
                        [c.describe() + "|" + c.outfit + "|" + c.role for c in s.cast]))
    assert got == [
        ("upper_body", "below", "neutral", "night",
         ["a young adult man (plump, pale skin, red hair, curly hair)|hoodie, shorts|"]),
        ("full_body", "back", "neutral", "white",
         ["an adult woman (athletic, dark skin, blue hair, single braid)|sundress|"]),
        ("upper_body", "side", "eyes_closed", "night",
         ["a young adult man (average build, tan skin, blue hair, long hair)|kimono|hugs",
          "a middle-aged woman (athletic, light skin, blue hair, swept bangs)|sweater, skirt|"]),
        ("full_body", "side", "neutral", "white",
         ["an adult man (athletic, dark skin, blue hair, undercut)|suit|hugs",
          "a middle-aged woman (athletic, dark skin, blue hair, single braid)|sundress|"]),
    ]


def test_a_pov_fill_in_forces_the_trait_on_the_person_on_screen():
    from chargen.kinds.concept import CONCEPT
    p = _pov_project()
    p.shots = CONCEPT.generate_shots(p)
    for seed in range(6):
        s = CONCEPT.fill_shot(p, "cast.hair_color", "blue hair", random.Random(seed))
        assert s.cast[0].hair_color == "blue hair" and s.viewer is not None
        s = CONCEPT.fill_shot(p, "cast.hair_style", "buzz cut", random.Random(seed))  # a men-only trait
        assert s.cast[0].gender == "1boy" and s.cast[0].hair_style == "buzz cut" and s.viewer.gender == "1boy"


def test_rebuild_panels_follows_the_mannequin_option():
    from chargen.kinds.concept import CONCEPT, rebuild_panels
    from chargen.models import ConceptBible
    p = Project(name="x", bible=ConceptBible(concept_type="outfit", mannequins=False),
                input_images=["input/ref1.png", "input/ref2.png"])
    rebuild_panels(p)
    assert [pl.key for pl in p.panels] == ["view1", "view2"]
    assert CONCEPT.panel_keys(p) == ["view1", "view2"]
    assert Project.model_validate({"name": "y", "input_images": ["input/ref1.png"],
                                   "bible": {"kind": "concept", "mannequins": False}}).panels[0].key == "view1"


def _imp(sid, tags):
    from chargen.models import Candidate, Shot
    return Shot(id=sid, imported=True, framing="unknown", angle="unknown", pose="unknown", expression="unknown",
                background="unknown", approved="import",
                candidates=[Candidate(id="import", seed=0, status="done", path=f"import/{sid}.png", tags=tags)])


def _import_project():
    from chargen.dataset import set_references
    from chargen.models import Project
    p = Project(name="ds", source="import", panels=[],
                shots=[_imp("i001", ["1girl", "silver hair", "full body"]),
                       _imp("i002", ["1girl", "silver hair", "from behind", "full body"]),
                       _imp("i003", ["1girl", "red hoodie", "portrait"])])
    set_references(p, ["i001", "i002"])
    return p


def test_kind_of_import_character():
    from chargen.kinds import kind_of
    from chargen.kinds.imported import IMPORTED_CHARACTER
    from chargen.models import Project
    assert kind_of(_import_project()) is IMPORTED_CHARACTER
    assert kind_of(Project(name="x")) is not IMPORTED_CHARACTER


def test_imported_character_has_no_sheet():
    from chargen.kinds.imported import IMPORTED_CHARACTER
    p = _import_project()
    assert IMPORTED_CHARACTER.panel_keys(p) == [] and IMPORTED_CHARACTER.sheet_shots(p) == []


def test_shot_refs_put_the_angle_matched_reference_first():
    from chargen.kinds.imported import IMPORTED_CHARACTER
    from chargen.models import Shot
    p = _import_project()
    back = Shot(id="s001", framing="full_body", angle="back", pose="standing", expression="neutral", background="park")
    refs = IMPORTED_CHARACTER.shot_refs(p, back)
    assert [r.source for r in refs] == [1, 0] and "from behind" in refs[0].label
    front = back.model_copy(update={"angle": "front"})
    assert [r.source for r in IMPORTED_CHARACTER.shot_refs(p, front)] == [0, 1]


def test_shot_refs_with_a_pose_guide():
    from chargen.kinds.imported import IMPORTED_CHARACTER
    from chargen.models import Shot
    from chargen.prompts import POSE_REF
    p = _import_project()
    walk = Shot(id="s002", framing="full_body", angle="side", pose="walking", expression="smile", background="street")
    refs = IMPORTED_CHARACTER.shot_refs(p, walk)
    assert refs[0] == POSE_REF and len(refs) == 3  # pose guide + 2 references: 3 of the 4 slots


def test_shot_prompt_names_the_references():
    from chargen.kinds.imported import IMPORTED_CHARACTER
    from chargen.models import Shot
    p = _import_project()
    s = Shot(id="s001", framing="upper_body", angle="front", pose="standing", expression="smile", background="cafe")
    prompt = IMPORTED_CHARACTER.shot_prompt(p, s, IMPORTED_CHARACTER.shot_refs(p, s))
    assert "<image1> is an existing image of the character." in prompt
    assert "<image2> is an existing image of the character, seen from behind." in prompt


def test_imported_bible_uses_the_tags_most_images_share():
    from chargen.kinds.imported import IMPORTED_CHARACTER
    p = _import_project()
    vlm = '{"subject": "1girl", "appearance": "silver hair", "outfit": "", "style": "cel"}'
    b = IMPORTED_CHARACTER.build_bible(p, [("ignored, tags", vlm)])
    assert [t.name for t in b.tags] == ["silver hair"] and b.style == "cel"  # 1girl: subject; full body: per shot


def test_imported_bible_never_falls_back_to_per_image_tags():
    from chargen.kinds.imported import IMPORTED_CHARACTER
    from chargen.models import Project
    p = Project(name="ds", source="import", panels=[], shots=[_imp("i001", ["full body", "smile", "silver hair"]),
                                                              _imp("i002", [])])  # untagged: not counted
    b = IMPORTED_CHARACTER.build_bible(p, [("full body, smile, red hoodie", "{}")])
    assert [t.name for t in b.tags] == ["silver hair"]
    p = Project(name="ds", source="import", panels=[], shots=[_imp("i001", [])])
    b = IMPORTED_CHARACTER.build_bible(p, [("full body, smile, red hoodie", "{}")])
    assert [t.name for t in b.tags] == ["red hoodie"]  # nothing tagged: the description's tags, filtered too
