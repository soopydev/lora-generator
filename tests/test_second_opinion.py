"""Second opinion (plan 2026-12-14): the AI looks at what the tagger flagged, and at what it cannot read."""
import html

import pytest

from chargen.corrections import set_reading
from chargen.kinds import kind_of
from chargen.models import Candidate, Person, Shot, Tag, TagCategory
from chargen.pipeline import AdultsOnlyError
from chargen.vision import MAX_DOUBTS, doubts
from chargen.web import app  # noqa: F401  (first: the route modules import each other through it)
from chargen.web.routes_shots import submit_opinion
from chargen.worker import Worker
from tests.conftest import questions
from tests.test_pipeline_translate import library  # noqa: F401  (a fixture)
from tests.test_translated import character, concept, shot
from tests.test_web import client  # noqa: F401  (a fixture)
from tests.test_web_corrections import demo  # noqa: F401  (a fixture)
from tests.test_web_translate import to_dataset


def read(tags, **kw):
    return Candidate(id="c", seed=1, status="done", path="a.png", tags=[t.strip() for t in tags.split(",")], **kw)


def asked(p, s, c):
    return [tag for tag, _ in doubts(p, s, c)]


def test_doubts_are_the_tags_behind_a_flag():
    p = character()
    p.bible.tags = [Tag(name=t, category=TagCategory.IDENTITY) for t in ("white hair", "tail", "horns")]
    p.source_lora.readable = ["white hair", "tail", "horns"]
    s = shot(framing="full_body", angle="front", background="white")
    assert asked(p, s, read("1girl, white hair, horns, full body")) == []  # one tag missing is no flag
    flagged = read("1girl, horns, upper body")
    assert any("off-model" in f for f in kind_of(p).mismatches(p, s, flagged))
    assert asked(p, s, flagged) == ["white hair", "tail", "full body"]
    look = dict(doubts(p, s, flagged))
    assert "head to feet" in look["full body"] and look["tail"] == "tail"
    s.angle = "back"  # what is out of sight is no flag
    assert asked(p, s, flagged) == ["from behind", "full body"]
    s.angle = "side"
    assert asked(p, s, flagged)[-2:] == ["from side", "full body"]
    s.angle = "front"
    flagged.opinions = {"tail": False, "white hair": None}
    assert asked(p, s, flagged) == ["full body"]  # each is asked once
    p.source_lora.readable = p.source_lora.readable + [f"tag{i}" for i in range(9)]
    assert len(asked(p, s, read("1girl, horns, upper body"))) == MAX_DOUBTS


def test_a_concept_the_tagger_cannot_read_is_always_asked_about():
    p = concept(tags=["money", "hand signal"])
    p.source_lora.checkpoints, p.source_lora.readable = ["a.safetensors"], ["money"]
    s = shot(pose="action", angle="front", framing="full_body", cast=[Person()])
    assert asked(p, s, read("1girl, money")) == ["hand signal"]
    assert asked(p, s, read("1girl, money, hand signal")) == []
    assert "money" in asked(p, s, read("1girl"))  # flagged: concept missing


def test_unread_images_and_imports_are_not_asked_about():
    p = character()
    p.source_lora.readable = ["white hair"]
    assert asked(p, shot(angle="back"), Candidate(id="c", seed=1, status="done", path="a.png")) == []
    s = shot(angle="back")
    s.imported = True
    assert asked(p, s, read("1girl")) == []


@pytest.fixture
def flagged(store, demo):  # noqa: F811
    store.update("demo", lambda p: setattr(p.shot("s001"), "angle", "back"))
    return "demo"


def test_the_answers_are_stored_and_shown(client, pipeline, store, flagged, fake_comfy):  # noqa: F811
    pipeline.second_opinion(flagged, None)
    assert len(questions(fake_comfy)) == 1 and "back to the camera" in questions(fake_comfy)[0]
    c = store.load(flagged).shot("s001").candidates[0]
    assert c.opinions == {"from behind": True} and "from behind" not in c.tags
    pipeline.second_opinion(flagged, None)
    assert len(questions(fake_comfy)) == 1
    page = html.unescape(client.get("/p/demo/review").text)
    assert "not seen from behind" in page and "the AI sees “from behind”" in page  # both readings
    client.post("/p/demo/review/s001/add-tag/cs001", data={"tag": "from behind"})
    page = client.get("/p/demo/review").text
    assert "not seen from behind" not in page and "the AI sees" not in page
    assert store.load(flagged).shot("s001").candidates[0].read == ["1girl", "collar", "smile"]


def test_a_no_is_shown_too_and_rejected_shots_are_left_out(client, pipeline, store, flagged, fake_comfy):  # noqa: F811
    fake_comfy.llm.answer = "no"
    store.update(flagged, lambda p: setattr(p.shot("s001"), "rejected", True))
    pipeline.second_opinion(flagged, None)
    assert questions(fake_comfy) == []
    store.update(flagged, lambda p: setattr(p.shot("s001"), "rejected", False))
    pipeline.second_opinion(flagged, ["s002"])
    assert questions(fake_comfy) == []
    assert "Ask the AI about 1 flagged image" in client.get("/p/demo/review").text
    client.post("/p/demo/review/opinions")
    page = client.get("/p/demo/review").text
    assert "the AI does not see “from behind”" in page and "flagged image" not in page


def test_new_images_are_asked_about_after_the_renders(client, store, demo, fake_comfy):  # noqa: F811
    def setup(p):
        for panel in p.panels:
            panel.candidates, panel.approved = [Candidate(id="a", seed=1, status="done", path="shots/s001.png")], "a"
        p.shots.append(Shot(id="s009", framing="full_body", angle="back", pose="standing", expression="smile",
                            background="white"))
    store.update("demo", setup)
    client.post("/p/demo/review/s009/regenerate")
    cands = store.load("demo").shot("s009").candidates
    assert cands and [c.opinions for c in cands] == [{"from behind": True}] * len(cands)
    assert "the AI sees “from behind”" in client.get("/p/demo/review").text


def test_a_top_up_asks_too(client, library, store, fake_comfy):  # noqa: F811
    fake_comfy.tags = "1girl, pov"  # no money anywhere
    to_dataset(client)
    client.post("/p/money/dataset/topup")
    assert questions(fake_comfy)


def test_opinions_wait_until_no_render_waits(pipeline):
    """Each change between the image models and the AI's costs a load."""
    w = Worker()
    for sid in ("s001", "s002"):
        w.submit(f"demo: shot {sid}", pipeline.render_shot, "demo", sid, "c")
        submit_opinion(worker=w, pipeline=pipeline, name="demo", sids=[sid])
    submit_opinion(worker=w, pipeline=pipeline, name="other", sids=["s001"])
    w.submit("third: shot s001", pipeline.render_shot, "third", "s001", "c")
    assert [j.fn.__name__ for j in w.jobs()] == ["render_shot"] * 3 + ["second_opinion"] * 2


def test_waiting_jobs_are_merged_behind_the_last_render(pipeline):
    w = Worker()  # not started: everything waits
    submit_opinion(worker=w, pipeline=pipeline, name="demo", sids=["s001"])
    w.submit("demo: shot s002", pipeline.render_shot, "demo", "s002", "c")
    submit_opinion(worker=w, pipeline=pipeline, name="demo", sids=["s002"])
    submit_opinion(worker=w, pipeline=pipeline, name="other", sids=["s001"])
    assert [(j.project, j.fn.__name__) for j in w.jobs()] == [("demo", "render_shot"), ("demo", "second_opinion"),
                                                            ("other", "second_opinion")]
    assert sorted(w.jobs()[1].args[1]) == ["s001", "s002"]
    submit_opinion(worker=w, pipeline=pipeline, name="demo", sids=None)
    assert w.jobs()[-1].args == ("demo", None)


def test_knowledge_explains_a_doubt(pipeline, store, flagged, fake_comfy):
    store.update(flagged, lambda p: set_reading(p, p.shot("s001").candidates[0], ["1girl"]))
    pipeline.knowledge.save("from behind", "you see the back of the head")
    pipeline.second_opinion(flagged, ["s001"])
    assert "from behind: you see the back of the head." in questions(fake_comfy)[0]


# ---------- findings of the review ----------
def test_a_refused_question_does_not_stop_the_others(pipeline, store, flagged, fake_comfy):
    def setup(p):
        p.rating = "nsfw"
        p.shot("s001").angle, p.shot("s002").angle, p.shot("s003").angle = "side", "back", "back"
    store.update(flagged, setup)
    store.path(flagged, "shots/s002.png").unlink()
    pipeline.knowledge.save("from side", "how a schoolgirl is drawn")
    with pytest.raises(AdultsOnlyError, match="schoolgirl"):  # shown in the header
        pipeline.second_opinion(flagged, None)
    p = store.load(flagged)
    assert p.shot("s003").candidates[0].opinions == {"from behind": True}
    assert p.shot("s001").candidates[0].opinions == {}


def test_an_unusable_answer_is_asked_again_only_by_the_button(client, pipeline, store, flagged, fake_comfy):  # noqa: F811
    fake_comfy.llm.answer = "hm"
    pipeline.second_opinion(flagged, ["s001"])
    n = len(questions(fake_comfy))
    fake_comfy.llm.answer = "yes"
    pipeline.second_opinion(flagged, ["s001"])
    assert len(questions(fake_comfy)) == n
    assert "Ask the AI about 1 flagged image" in client.get("/p/demo/review").text
    client.post("/p/demo/review/opinions")
    assert store.load(flagged).shot("s001").candidates[0].opinions == {"from behind": True}
