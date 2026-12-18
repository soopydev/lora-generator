from chargen.dataset import FEATURES, item_tags, read_axes, shared_tags
from chargen.models import Candidate, Shot


def shot(sid="s001", tags=(), **axes):
    plan = dict(framing="full_body", angle="front", pose="standing", expression="smile", background="white") | axes
    return Shot(id=sid, **plan, candidates=[Candidate(id="c1", seed=0, status="done", path="x.png", tags=list(tags))],
                approved="c1")


def test_item_tags_prefers_the_tagger_reading_over_the_plan():
    assert item_tags(shot(tags=["from behind", "full body"], angle="front")) == {"from behind", "full body"}
    # no reading (a sheet panel, a hand upload): the plan's tags
    assert {"full body", "from behind", "white background"} <= item_tags(shot(angle="back"))


def test_item_tags_of_an_unknown_plan_is_empty():
    s = shot(framing="unknown", angle="unknown", background="unknown")
    assert item_tags(s) == set()


def test_features():
    assert FEATURES["back view"]({"from behind"}) and not FEATURES["back view"]({"from side"})
    assert FEATURES["face close-up"]({"portrait"}) and FEATURES["face close-up"]({"close-up"})
    assert FEATURES["scene background"]({"outdoors", "street"})
    assert not FEATURES["scene background"]({"simple background", "white background"})
    assert not FEATURES["scene background"](set())  # nothing read: not counted as a scene
    assert not FEATURES["scene background"]({"full body", "from behind"})  # no background tag at all


def test_read_axes_picks_the_most_specific_value():
    axes = read_axes(["1girl", "full body", "from behind", "standing", "simple background", "white background"])
    assert axes == {"framing": "full_body", "angle": "back", "pose": "standing", "expression": "unknown",
                    "background": "white"}  # white (2 tags) beats color (simple background only)


def test_read_axes_unknown_where_no_tag_fits():
    axes = read_axes(["1girl", "smile"])
    assert axes["framing"] == axes["angle"] == axes["background"] == axes["pose"] == "unknown"
    assert axes["expression"] == "smile"


def test_shared_tags_keeps_tags_in_at_least_half_of_the_images():
    lists = [["1girl", "silver hair", "red hoodie"], ["1girl", "silver hair", "smile"], ["1girl", "jeans"]]
    assert shared_tags(lists) == ["1girl", "silver hair"]
    assert shared_tags([]) == []


from chargen.dataset import DEFAULT_MIN, DEFAULT_RULES, meter, target_of  # noqa: E402
from chargen.models import ConceptBible, DatasetTarget, Project, RunOptions  # noqa: E402


def project(shots, **target):
    return Project(name="p", shots=shots, options=RunOptions(target=DatasetTarget(**target)))


def test_target_defaults_follow_the_kind():
    assert target_of(project([])) == (DEFAULT_MIN["character"], DEFAULT_RULES["character"])
    concept = Project(name="c", bible=ConceptBible())
    assert target_of(concept) == (DEFAULT_MIN["concept"], DEFAULT_RULES["concept"])
    assert target_of(project([], min_images=5, rules={})) == (5, {})


def test_meter_counts_approved_items_and_features():
    shots = [shot("s001", ["from behind", "full body"]), shot("s002", ["full body", "outdoors"]),
             shot("s003", ["from behind"]).model_copy(update={"rejected": True})]
    m = meter(project(shots, min_images=2, rules={"back view": 1, "full body": 2, "scene background": 2}))
    assert m.count == 2 and m.need == 2
    assert [(r.name, r.have, r.need) for r in m.rules] == [("back view", 1, 1), ("full body", 2, 2),
                                                          ("scene background", 1, 2)]
    assert not m.full  # one scene short
    assert meter(project(shots, min_images=2, rules={"back view": 1})).full


def test_meter_ignores_unapproved_shots():
    planned = Shot(id="s009", framing="full_body", angle="back", pose="standing", expression="neutral",
                   background="white")
    assert meter(project([planned], min_images=1, rules={})).count == 0


import random  # noqa: E402

from chargen.dataset import MAX_ROUNDS, OVERPLAN, gap, pending, plan_topup  # noqa: E402
from chargen.kinds import kind_of  # noqa: E402


def test_gap_targets_coverage_misses_first_then_free_shots_times_one_and_a_half():
    p = project([shot("s001", ["full body", "outdoors"])], min_images=5, rules={"back view": 2})
    entries = gap(p, kind_of(p))
    # 4 missing (5 - 1), of which 2 must be back views; x1.5 -> 6 entries
    assert len(entries) == 6 == round(4 * OVERPLAN)
    assert entries[:3] == [("angle", ["back"])] * 3  # each kind of entry x1.5: 2 back -> 3, 2 free -> 3
    assert all(axis is None for axis, _ in entries[3:])


def test_gap_scene_rule_offers_every_scene_background():
    p = project([], min_images=1, rules={"scene background": 1})
    axis, values = gap(p, kind_of(p))[0]
    assert axis == "background" and "street" in values and "white" not in values and "color" not in values


def test_pending_shots_count_against_the_gap():
    planned = Shot(id="s002", framing="full_body", angle="back", pose="standing", expression="neutral",
                   background="white")
    p = project([shot("s001", ["full body"]), planned], min_images=2, rules={"back view": 1})
    assert pending(p) == [planned]
    assert gap(p, kind_of(p)) == []  # the pending back view covers the one missing image


def test_full_dataset_has_no_gap():
    p = project([shot("s001", ["full body"])], min_images=1, rules={})
    assert gap(p, kind_of(p)) == []


def test_plan_topup_adds_shots_for_the_gap():
    p = project([], min_images=2, rules={"back view": 1})
    shots = plan_topup(p, kind_of(p), random.Random(0))
    assert len(shots) == 4 and shots == p.shots[-4:]  # 1 back + 1 free, each x1.5
    assert shots[0].angle == "back" and all(not s.candidates for s in shots)
    assert MAX_ROUNDS == 3


def test_a_rule_the_kind_cannot_plan_shows_but_does_not_block():
    p = Project(name="a", bible=ConceptBible(concept_type="action"), shots=[shot("s001", ["full body"])],
                options=RunOptions(target=DatasetTarget(min_images=1, rules={"face close-up": 2})))
    m = meter(p)
    assert m.rules[0].plannable is False and m.full  # actions have no face framing
    assert gap(p, kind_of(p)) == []


def test_face_close_up_plans_portraits_where_there_is_no_close_up():
    p = Project(name="o", bible=ConceptBible(concept_type="outfit"),
                options=RunOptions(target=DatasetTarget(min_images=1, rules={"face close-up": 1})))
    assert gap(p, kind_of(p))[0] == ("framing", ["portrait"])


def test_shots_whose_candidates_all_failed_are_not_pending():
    failed = Shot(id="s002", framing="full_body", angle="back", pose="standing", expression="neutral",
                  background="white", candidates=[Candidate(id="c1", seed=0, status="failed")])
    p = project([shot("s001", ["full body"]), failed], min_images=2, rules={})
    assert pending(p) == [] and len(gap(p, kind_of(p))) == 2  # 1 missing, x1.5


def test_overplanning_scales_coverage_entries_too():
    p = project([shot(f"s00{i}", ["full body"]) for i in range(1, 4)], min_images=3, rules={"back view": 2})
    assert gap(p, kind_of(p)) == [("angle", ["back"])] * 3  # count met: only back views, 2 x1.5


def test_read_axes_prefers_a_real_expression_over_closed_mouth():
    assert read_axes(["smile", "closed mouth"])["expression"] == "smile"
    assert read_axes(["angry", "closed mouth"])["expression"] == "angry"
    assert read_axes(["closed mouth"])["expression"] == "neutral"


def test_item_tags_falls_back_to_the_caption_reading():
    s = shot(angle="back").model_copy(update={"tagger_tags": ["upper body"]})  # captioned, rendered without tags
    assert item_tags(s) == {"upper body"}


def test_target_of_returns_a_copy_of_the_defaults():
    target_of(project([]))[1]["back view"] = 99
    assert DEFAULT_RULES["character"]["back view"] == 3


import pytest  # noqa: E402

from chargen.dataset import pick_references, reference_limit, reference_views, set_references  # noqa: E402


def imported(sid, tags):
    return Shot(id=sid, imported=True, framing="unknown", angle="unknown", pose="unknown", expression="unknown",
                background="unknown", approved="import",
                candidates=[Candidate(id="import", seed=0, status="done", path=f"import/{sid}.png", tags=tags)])


def test_pick_references_front_full_body_first_then_a_back_view():
    shots = [imported("i001", ["portrait"]), imported("i002", ["full body", "from behind"]),
             imported("i003", ["full body"]), imported("i004", ["full body", "from side"])]
    p = Project(name="p", source="import", shots=shots)
    assert pick_references(p) == ["i003", "i002", "i004"]  # 3 for a character
    assert reference_limit(Project(name="c", bible=ConceptBible())) == 5


def test_set_references_makes_them_the_inputs():
    p = Project(name="p", source="import", shots=[imported("i001", []), imported("i002", [])])
    set_references(p, ["i002", "i001"])
    assert p.input_images == ["import/i002.png", "import/i001.png"] and p.inputs()[0] == "import/i002.png"
    with pytest.raises(ValueError, match="at least one"):
        set_references(p, [])
    with pytest.raises(ValueError, match="not an imported image"):
        set_references(p, ["s001"])
    with pytest.raises(ValueError, match="at most 3"):
        set_references(p, ["i001"] * 4)
    with pytest.raises(ValueError, match="once"):
        set_references(p, ["i001", "i001"])


def test_reference_views_from_the_reference_tags():
    p = Project(name="p", source="import", shots=[imported("i001", ["full body"]),
                                                  imported("i002", ["from behind"]), imported("i003", ["profile"])])
    set_references(p, ["i001", "i002", "i003"])
    assert reference_views(p) == ["", "back", "side"]


from PIL import Image  # noqa: E402

from chargen.dataset import COPY_BITS, copy_flags, dhash  # noqa: E402


def _gradient(path, flip=False):
    im = Image.linear_gradient("L").rotate(90)  # left-right: dhash compares horizontal neighbours
    (im.transpose(Image.FLIP_LEFT_RIGHT) if flip else im).convert("RGB").save(path)
    return path


def test_dhash_finds_copies_not_different_images(tmp_path):
    a = dhash(_gradient(tmp_path / "a.png"))
    assert a == dhash(_gradient(tmp_path / "b.png"))
    assert (a ^ dhash(_gradient(tmp_path / "c.png", flip=True))).bit_count() > COPY_BITS


def test_copy_bits_sits_between_copies_and_different_pictures():
    # GPU check (Task 17, Rika imported): a resized, re-encoded copy was 0-2 bits off; different pictures on the
    # same background (renders vs imports, imports vs each other) came down to 7. A margin on both sides.
    assert 2 + 2 <= COPY_BITS <= 7 - 3


def test_copy_flags_only_for_generated_candidates_of_imports(tmp_path):
    from chargen.models import Project
    _gradient(tmp_path / "import_i001.png")
    _gradient(tmp_path / "gen.png")
    _gradient(tmp_path / "other.png", flip=True)
    p = Project(name="p", source="import", shots=[imported("i001", [])])
    p.shots[0].candidates[0].path = "import_i001.png"
    gen = shot("s001")
    cand = gen.candidates[0].model_copy(update={"path": "gen.png"})
    path = lambda rel: tmp_path / rel  # noqa: E731
    assert copy_flags(p, gen, cand, path) == ["near-copy of imported image i001"]
    assert copy_flags(p, gen, cand.model_copy(update={"path": "other.png"}), path) == []
    assert copy_flags(p, p.shots[0], p.shots[0].candidates[0], path) == []  # the imported image itself
    assert copy_flags(p, gen.model_copy(update={"panel": "front"}), cand, path) == []  # a sheet panel
    assert copy_flags(p.model_copy(update={"source": "illustration"}), gen, cand, path) == []
    assert copy_flags(p, gen, cand.model_copy(update={"path": "gone.png"}), path) == []  # no file: no flag
