"""The AI's check of the plan (design 2026-12-14, changed by its trial): one question per value, without an image."""
import pytest

from chargen.basalt import BasaltError
from chargen.comfy import ComfyError
from chargen.llm_prompts import PLAN
from chargen.kinds import kind_of
from chargen.models import ConceptBible, FitAnswer, PlanFit, Project, Shot
from chargen.pipeline import AdultsOnlyError, PipelineError
from chargen.plan_check import DOES, balance, card, PLACES, drawing, questions, teaches
from chargen.vocab import BACKGROUND, EXPRESSION, POSE
from tests.conftest import questions as asked


def concept(kind="outfit", **bible):
    return Project(name="uni", bible=ConceptBible(concept_type=kind, **bible))


def by_axis(p):
    out = {}
    for axis, value in questions(p):
        out.setdefault(axis, []).append(value)
    return out


def test_every_value_has_words():
    assert set(DOES) == set(POSE) | set(EXPRESSION)
    assert set(PLACES) == {k for k in BACKGROUND if k not in ("white", "color")}


def test_what_is_asked_depends_on_the_kind():
    q = by_axis(Project(name="demo"))
    assert set(q) == {"pose", "expression", "background"}  # a character is in every framing
    assert "white" not in q["background"] and len(q["pose"]) == len(POSE)
    q = by_axis(concept())
    assert q["framing"] == ["full_body", "cowboy_shot", "upper_body", "portrait"] and q["angle"] == ["front", "back"]
    q = by_axis(concept("action", tags=["sleeping"]))
    assert "pose" not in q and q["framing"] == ["full_body", "upper_body"]
    q = by_axis(concept("action", tags=["holding money"], camera="pov", setting="at a bar counter"))
    assert set(q) == {"expression"}  # a POV's angle is the viewer's; a fixed setting only changes its light


def test_the_questions_are_the_trials():
    tail = " Answer with one word, yes or no."
    p = concept()
    assert drawing(p, "framing", "portrait", "thigh-high boots") == (
        "Someone draws a person who is wearing thigh-high boots. The drawing shows the person from the chest up. Everything "
        "else is cut off by the edge of the picture. Does the drawing show thigh-high boots?" + tail)
    assert drawing(p, "background", "cafe", "a swimsuit") == (
        "Would a drawing of a person who is wearing a swimsuit look natural with a cafe as the setting?" + tail)
    a = concept("action")
    assert drawing(a, "angle", "back", "sleeping") == (
        "Someone draws a person who is sleeping. The drawing shows the person from directly behind. Does the drawing show "
        "that the person is sleeping?" + tail)
    assert drawing(a, "expression", "laughing", "sleeping") == (
        "Can one drawing show a person who is sleeping and, at the same time, laughing with a wide open mouth?" + tail)
    a.bible.people = 2
    assert drawing(a, "expression", "angry", "hugging").startswith("Can one drawing show two people who are hugging and")


def test_teaches_is_prefilled_from_the_bible():
    p = Project(name="demo")
    p.bible.outfit = "She wears a black suit with a white shirt. She has earrings."
    assert teaches(p) == "a black suit with a white shirt"
    assert teaches(concept(description="A white sailor uniform with a red neckerchief.")) == (
        "a white sailor uniform with a red neckerchief")
    assert teaches(concept("action", description="A person is sleeping on their side.")) == "sleeping on their side"
    assert teaches(concept("action", tags=["holding money", "banknote"])) == "holding money, banknote"
    assert teaches(concept("action", tags=["sitting"], setting="at a bar counter")) == "sitting at a bar counter"


def test_verdicts():
    say = lambda **kw: FitAnswer(axis="pose", value="running", **kw).verdict()
    assert say() == "open" and say(done=True) == "none"
    assert [say(done=True, sure=x) for x in (0.0, 0.1, 0.2, 0.5, 0.7, 1.0)] == ["no", "no", "unsure", "unsure", "ok", "ok"]


@pytest.fixture
def boots(store, concept_project):
    def setup(p):
        p.bible.description, p.bible.tags = "Thigh-high boots.", ["boots"]
        p.shots = kind_of(p).generate_shots(p)
    store.update("uni", setup)
    return "uni"


def hates(*words, doubts=()):
    """An AI that says these do not suit, and is not sure about the doubts."""
    return lambda q: "no" if any(w in q for w in words) else 0.4 if any(w in q for w in doubts) else "yes"


def check(pipeline, name, text="thigh-high boots"):
    pipeline.start_plan_check(name, text)
    pipeline.ask_plan_check(name)


def test_check_asks_without_an_image_and_changes_nothing(store, pipeline, fake_comfy, boots):
    before = store.load("uni").shots
    fake_comfy.llm.answer = hates("chest up", "a cafe", doubts=("squatting",))
    check(pipeline, "uni", "thigh-high  boots.")
    p = store.load("uni")
    fit = p.plan_fit
    assert not fit.queued and fit.error is None and fit.teaches == "thigh-high boots"
    assert len(fit.answers) == len(questions(p)) and all(a.done for a in fit.answers)
    assert len(asked(fake_comfy)) == len(questions(p)) and fake_comfy.runs == []
    assert all(q.image is None and q.system == PLAN for q in fake_comfy.llm.asked)
    assert fake_comfy.uploaded == [] and p.shots == before and fit.values == {}
    found = {(f.axis, f.value): (f.level, f.choice) for f in card(p).listed}
    assert found == {("framing", "portrait"): ("no", "never"), ("background", "cafe"): ("no", "rarely"),
                     ("pose", "squatting"): ("unsure", "normal")}
    assert all(f.reason and f.shots > 0 for f in card(p).listed if f.axis == "framing")


def test_what_the_user_decided_is_not_proposed_again(store, pipeline, fake_comfy, boots):
    fake_comfy.llm.answer = hates("chest up", "a cafe")
    check(pipeline, "uni")
    pipeline.apply_plan_fit("uni", {"framing": {"portrait": "never"}, "background": {"cafe": "normal"}})
    p = store.load("uni")
    assert {(f.value, f.choice) for f in card(p).listed} == {("portrait", "never"), ("cafe", "normal")}
    check(pipeline, "uni")  # a new check proposes again, but keeps what is set
    store.update("uni", lambda p: p.plan_fit.values.update({"background": {"cafe": "never"}}))
    assert {(f.value, f.choice) for f in card(store.load("uni")).listed} == {("portrait", "never"), ("cafe", "never")}


def test_unusable_answers_can_be_asked_again(store, pipeline, fake_comfy, boots):
    fake_comfy.llm.answer = lambda q: "maybe" if "a park" in q else "yes"
    check(pipeline, "uni")
    p = store.load("uni")
    assert [(f.value, f.level, f.choice) for f in card(p).listed] == [("park", "none", "normal")]
    n = len(asked(fake_comfy))
    fake_comfy.llm.answer = "yes"
    pipeline.requeue_plan_check("uni")
    pipeline.ask_plan_check("uni")
    assert len(asked(fake_comfy)) == n + 1 and card(store.load("uni")).listed == []


def test_a_failure_keeps_the_answers(store, pipeline, fake_comfy, boots):
    count = []

    def answer(q):
        count.append(q)
        if len(count) == 4:
            raise BasaltError("connection lost")
        return "yes"
    fake_comfy.llm.answer = answer
    check(pipeline, "uni")
    fit = store.load("uni").plan_fit
    assert fit.error == "connection lost" and not fit.queued and sum(a.done for a in fit.answers) == 3
    pipeline.requeue_plan_check("uni")
    pipeline.ask_plan_check("uni")
    fit = store.load("uni").plan_fit
    assert fit.error is None and all(a.done for a in fit.answers)


def test_a_changed_bible_stops_the_check_and_outdates_it(store, pipeline, fake_comfy, boots):
    pipeline.start_plan_check("uni", "boots")
    store.update("uni", lambda p: setattr(p.bible, "tags", ["sandals"]))
    pipeline.ask_plan_check("uni")
    p = store.load("uni")
    assert "bible changed" in p.plan_fit.error and not p.plan_fit.queued and asked(fake_comfy) == []
    with pytest.raises(PipelineError, match="check again"):
        pipeline.requeue_plan_check("uni")
    check(pipeline, "uni")
    assert not card(store.load("uni")).outdated
    store.update("uni", lambda p: setattr(p.bible, "people", 1))
    assert not card(store.load("uni")).outdated
    store.update("uni", lambda p: setattr(p.bible, "description", "Red sandals."))
    assert card(store.load("uni")).outdated


def test_refusals(store, pipeline, fake_comfy, boots):
    with pytest.raises(PipelineError, match="what the LoRA teaches"):
        pipeline.start_plan_check("uni", " . ")
    pipeline.start_plan_check("uni", "boots")
    for call in (lambda: pipeline.start_plan_check("uni", "boots"), lambda: pipeline.requeue_plan_check("uni"),
                 lambda: pipeline.apply_plan_fit("uni", {})):
        with pytest.raises(PipelineError, match="still answering"):
            call()


def test_no_question_about_a_minor_in_an_adult_project(store, pipeline, fake_comfy, boots):
    store.update("uni", lambda p: setattr(p, "rating", "explicit"))
    with pytest.raises(AdultsOnlyError):
        pipeline.start_plan_check("uni", "a child's dress")
    pipeline.knowledge.save("boots", "boots a child wears")
    check(pipeline, "uni")
    assert "adults only" in store.load("uni").plan_fit.error and asked(fake_comfy) == []


def test_knowledge_explains_the_words(store, pipeline, fake_comfy, boots):
    pipeline.knowledge.save("boots", "shoes that cover the ankle")
    check(pipeline, "uni")
    assert all("boots: shoes that cover the ankle." in q for q in asked(fake_comfy))


def test_cancel_and_restart_end_the_check(store, pipeline, boots):
    from types import SimpleNamespace
    pipeline.start_plan_check("uni", "boots")
    pipeline.cancelled(SimpleNamespace(fn=pipeline.ask_plan_check, args=("uni",), label="x"))
    assert store.load("uni").plan_fit.error == "cancelled" and not store.load("uni").plan_fit.queued
    pipeline.requeue_plan_check("uni")
    pipeline.reconcile("uni", online=False)
    fit = store.load("uni").plan_fit
    assert not fit.queued and "ask again" in fit.error


def test_balance_names_what_is_short():
    p = concept(tags=["boots"])
    p.shots = kind_of(p).generate_shots(p)
    assert balance(p) == []
    base = dict(angle="front", pose="standing", expression="smile", background="white")
    p.shots = [Shot(id=f"s{i:03d}", framing="portrait" if i < 9 else "full_body", **base) for i in range(12)]
    (note,) = balance(p)
    assert "3 of 12" in note and "portrait" in note
    p.plan_fit = PlanFit(values={"framing": {"full_body": "never", "cowboy_shot": "never"}})
    assert balance(p) == []  # the whole body is not wanted here
    p.plan_fit, p.shots = PlanFit(), p.shots[:8]
    assert balance(p) == []  # too few to tell


# ---------- findings of the review (2026-12-14) ----------
def test_answers_after_an_apply_are_still_proposed(store, pipeline, fake_comfy, boots):
    count = []

    def answer(q):
        count.append(q)
        if len(count) == 3:
            raise ComfyError("connection lost")
        return hates("chest up")(q)
    fake_comfy.llm.answer = answer
    check(pipeline, "uni")
    assert card(store.load("uni")).listed == []
    pipeline.apply_plan_fit("uni", {"pose": {"running": "rarely"}})
    pipeline.requeue_plan_check("uni")
    pipeline.ask_plan_check("uni")
    c = card(store.load("uni"))
    assert ("portrait", "never") in {(f.value, f.choice) for f in c.listed} and c.fresh
    pipeline.apply_plan_fit("uni", {"framing": {"portrait": "normal"}})
    c = card(store.load("uni"))
    assert ("portrait", "normal") in {(f.value, f.choice) for f in c.listed} and not c.fresh


def test_groups_are_people_in_every_question():
    p = concept("action", people=2)
    for axis, value in (("framing", "full_body"), ("framing", "upper_body"), ("angle", "back")):
        assert "person" not in drawing(p, axis, value, "hugging")
    assert "that the people are hugging" in drawing(p, "angle", "back", "hugging")


def test_an_answer_that_is_no_yes_or_no_is_asked_once_more(store, pipeline, fake_comfy, boots):
    fake_comfy.llm.answer = lambda q: "yes" if "Only the word yes" in q or "a park" not in q else "hm"
    check(pipeline, "uni")
    p = store.load("uni")
    assert len(asked(fake_comfy)) == len(questions(p)) + 1 and card(p).listed == []
