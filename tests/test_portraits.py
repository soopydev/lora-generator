from chargen.models import ConceptBible, Person, Project, Shot
from chargen.portraits import PORTRAIT_SIZE, portrait_job, portrait_rel

BEN = Person(gender="1boy", age="adult", body="muscular", skin="tan skin", hair_color="black hair",
             hair_style="buzz cut", outfit="t-shirt, jeans")


def _p():
    return Project(name="pig", bible=ConceptBible(concept_type="action", people=2, trigger="xyzpiggyback"))


def _shot(sid="s001", cast=None):
    return Shot(id=sid, framing="full_body", angle="side", pose="action", expression="smile", background="park",
                cast=cast or [BEN, Person()])


def test_portrait_job():
    p = _p()
    job = portrait_job(p, _shot(), 0)
    assert job["prompt"] == ("masterpiece, best quality, score_7, safe, 1boy, solo, adult, muscular, tan skin, "
                             "black hair, buzz cut, t-shirt, jeans, full body, standing, looking at viewer, "
                             "simple background, white background")
    assert job["size"] == list(PORTRAIT_SIZE) and job["model"] == p.grid.model and job["negative"] == p.grid.negative
    assert portrait_job(p, _shot(), 0) == job  # stable: the cache key


def test_portrait_files_are_per_person_shot_and_take():
    p = _p()
    rel = portrait_rel(p, _shot(), 0)
    assert rel.startswith("shots/portrait_") and rel.endswith(".png") and rel == portrait_rel(p, _shot(), 0)
    assert portrait_rel(p, _shot("s002"), 0) != rel  # same traits, another shot: another face
    changed = _shot(cast=[BEN.model_copy(update={"hair_color": "red hair"}), Person()])
    assert portrait_rel(p, changed, 0) != rel  # a changed person is rendered again
    again = _shot(cast=[BEN.model_copy(update={"take": 1}), Person()])
    assert portrait_rel(p, again, 0) != rel and portrait_job(p, again, 0)["seed"] != portrait_job(p, _shot(), 0)["seed"]
    p.grid.model, p.grid.negative = "anima-other.safetensors", "ugly"
    assert portrait_rel(p, _shot(), 0) == rel  # the Test page's settings never swap reviewed people


def test_parentheses_are_escaped():
    job = portrait_job(_p(), _shot(cast=[BEN.model_copy(update={"outfit": "hoodie (red)"}), Person()]), 0)
    assert r"hoodie \(red\)" in job["prompt"]
