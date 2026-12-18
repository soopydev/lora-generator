from chargen.coverage import coverage, plan_mismatches, warnings
from chargen.models import Candidate, Project, Shot


def _shot(i, angle, approved):
    s = Shot(id=f"s{i:03d}", framing="full_body", angle=angle, pose="standing", expression="smile", background="white")
    if approved:
        s.candidates = [Candidate(id="c", seed=0, status="done", path="x.png")]
        s.approved = "c"
    return s


def test_coverage_counts_and_thin_warning():
    p = Project(name="d", shots=[_shot(1, "back", True), _shot(2, "back", False), _shot(3, "back", False),
                                  _shot(4, "front", True)])
    rows = {r["value"]: r for r in coverage(p)["angle"]}
    assert rows["back"] == {"value": "back", "planned": 3, "approved": 1, "thin": True}
    assert rows["front"]["thin"] is False
    assert any("angle = back" in w for w in warnings(coverage(p)))



def _plan(**kw):
    return dict(framing="full_body", angle="front", pose="standing", expression="smile", background="white") | kw


def test_plan_mismatches():
    assert plan_mismatches(_plan(), ["1girl", "solo", "full body", "white background"]) == []
    assert plan_mismatches(_plan(angle="back"), ["looking at viewer", "full body"]) == ["not seen from behind"]
    assert plan_mismatches(_plan(angle="side"), ["full body"]) == ["not a side view"]
    assert plan_mismatches(_plan(framing="close_up"), ["full body"]) == ["full body instead of close up"]
    assert plan_mismatches(_plan(), ["2girls"]) == ["more than one person"]
    assert plan_mismatches(_plan(background="cafe"), ["simple background", "full body"]) == ["plain background instead of cafe"]
    assert plan_mismatches(_plan(angle="back"), []) == []  # no tags (tagger failed): nothing to compare


def test_coverage_warns_about_approved_mismatches():
    s = _shot(1, "back", True)
    s.candidates[0].tags = ["looking at viewer", "full body"]
    p = Project(name="d", shots=[s])
    assert any("1 approved image" in w for w in warnings(coverage(p), p))


def test_coverage_takes_the_axes_to_count():
    from chargen.coverage import coverage
    from chargen.models import Project, Shot
    p = Project(name="x", shots=[Shot(id="s1", framing="full_body", angle="front", pose="standing",
                                      expression="smile", background="white")])
    cov = coverage(p, axes={"framing": {"full_body": None, "portrait": None}})
    assert list(cov) == ["framing"] and cov["framing"][0]["planned"] == 1


def test_groups_are_not_flagged_for_having_several_people():
    from chargen.coverage import plan_mismatches
    plan = {"framing": "full_body", "angle": "front", "background": "white"}
    tags = ["2girls", "full body", "white background"]
    assert plan_mismatches(plan, tags) == ["more than one person"]
    assert plan_mismatches(plan, tags, people=2) == []


def test_cast_coverage_rows():
    from chargen.coverage import coverage
    from chargen.models import ConceptBible, Person, Project, Shot
    s = Shot(id="s1", framing="full_body", angle="front", pose="action", expression="smile", background="white",
             cast=[Person(hair_color="red hair"), Person(gender="1boy", hair_color="red hair")])
    cov = coverage(Project(name="x", bible=ConceptBible(concept_type="action", people=2), shots=[s]))
    assert cov["cast.hair_color"] == [{"value": "red hair", "planned": 2, "approved": 0, "thin": True}]
    assert [r["value"] for r in cov["cast.gender"]] == ["1girl", "1boy"]
    assert "pose" not in cov  # an action's single pose value is not worth a row
    assert "cast.outfit" not in cov


def test_cast_traits_raise_no_warnings():
    from chargen.coverage import warnings
    cov = {"cast.hair_color": [{"value": "red hair", "planned": 2, "approved": 0, "thin": True}],
           "angle": [{"value": "side", "planned": 2, "approved": 0, "thin": True}]}
    assert warnings(cov) == ["only 0/2 approved for angle = side"]


def test_cast_characters_are_not_pool_traits():
    from chargen.coverage import coverage
    from chargen.models import ConceptBible, Person, Project, Shot
    s = Shot(id="s1", framing="full_body", angle="front", pose="action", expression="smile", background="white",
             cast=[Person(gender="1boy", hair_color="red hair"),
                   Person(gender="1girl", character="Rika", trigger="rikachan")])
    cov = coverage(Project(name="x", bible=ConceptBible(concept_type="action", people=2), shots=[s]))
    assert [(r["value"], r["planned"]) for r in cov["cast.gender"]] == [("1boy", 1)]


def test_coverage_counts_the_viewers_gender():
    from chargen.models import ConceptBible, Person
    shots = [Shot(id=f"s{i}", framing="full_body", angle="front", pose="action", expression="smile",
                  background="cafe", cast=[Person()], viewer=Person(gender=g)) for i, g in enumerate(
                      ["1boy", "1boy", "1girl"])]
    shots[0].candidates = [Candidate(id="c", seed=0, status="done", path="shots/a.png")]
    shots[0].approved = "c"
    p = Project(name="x", bible=ConceptBible(concept_type="action", camera="pov", views=["front"], viewer_body=[True]),
                input_images=["input/ref1.png"], shots=shots)
    cov = coverage(p, axes={})
    assert cov["viewer.gender"] == [{"value": "1boy", "planned": 2, "approved": 1, "thin": True},
                                    {"value": "1girl", "planned": 1, "approved": 0, "thin": True}]
    assert not any("viewer" in w for w in warnings(cov))
    scene = Project(name="y", bible=ConceptBible(concept_type="action"), shots=[s.model_copy(update={"viewer": None})
                                                                               for s in shots])
    assert "viewer.gender" not in coverage(scene, axes={})



def test_viewers_whose_hands_never_show_are_not_counted():
    from chargen.models import ConceptBible, Person
    s = Shot(id="s1", framing="full_body", angle="front", pose="action", expression="smile", background="cafe",
             cast=[Person()], viewer=Person(gender="1boy"))
    p = Project(name="x", bible=ConceptBible(concept_type="action", camera="pov", views=["front"], viewer_body=[False]),
                input_images=["input/ref1.png"], shots=[s])
    assert "viewer.gender" not in coverage(p, axes={})
