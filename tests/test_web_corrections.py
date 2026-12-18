"""Corrections page (plan 2026-12-14): ask about a change, apply it, rules."""
import html
from types import SimpleNamespace

import pytest

from chargen.corrections import set_reading
from chargen.models import Candidate, Shot, Stage, Tag, TagCategory
from chargen.pipeline import PipelineError
from chargen.models import TagChange
from tests.conftest import png_bytes, questions
from tests.test_web import client  # noqa: F401  (a fixture)

READ = {"s001": ["1girl", "collar", "smile"], "s002": ["1girl", "collar", "thigh strap"], "s003": ["1girl", "hat"]}


@pytest.fixture
def demo(store, project):
    def setup(p):
        p.stage, p.bible.trigger = Stage.REVIEW, "demochr"
        p.options.outfit_mode = "varied"
        p.bible.tags = [Tag(name="collar", category=TagCategory.OUTFIT)]
        for sid, tags in READ.items():
            rel = f"shots/{sid}.png"
            store.path("demo", rel).write_bytes(png_bytes((64, 64)))
            s = Shot(id=sid, framing="full_body", angle="front", pose="standing", expression="smile", background="white",
                     candidates=[Candidate(id="c" + sid, seed=1, status="done", path=rel)], approved="c" + sid)
            set_reading(p, s.candidates[0], tags)
            p.shots.append(s)
    store.update("demo", setup)
    return "demo"


def tags_of(store, sid):
    return store.load("demo").shot(sid).candidates[0].tags


def ask(client, **form):
    return client.post("/p/demo/corrections", data={"action": "ask", "scope": "all"} | form, follow_redirects=False)


def test_missing_tag_is_asked_only_where_it_is_missing(client, store, demo, fake_comfy):  # noqa: F811
    fake_comfy.llm.answer = lambda q: "yes" if len(questions(fake_comfy)) == 1 else "no"
    r = ask(client, op="add", tag="Thigh_Strap", look="a strap around the thigh")
    assert r.status_code == 303 and r.headers["location"].startswith("/p/demo/corrections")
    (c,) = store.load("demo").corrections
    assert [(a.shot, a.seen) for a in c.items] == [("s001", True), ("s003", False)] and not c.queued
    assert all("a strap around the thigh" in q for q in questions(fake_comfy))
    assert tags_of(store, "s001") == READ["s001"]  # nothing is changed before the user says so
    page = html.unescape(client.get("/p/demo/corrections").text)
    assert 'value="s001:cs001" checked' in page and 'value="s003:cs003"' in page
    assert 'value="s003:cs003" checked' not in page
    client.post(f"/p/demo/corrections/{c.id}/apply", data={"item": ["s001:cs001"], "action": "images"})
    assert tags_of(store, "s001") == [*READ["s001"], "thigh strap"] and tags_of(store, "s003") == READ["s003"]
    assert store.load("demo").corrections == []


def test_wrong_tag_is_proposed_where_the_ai_does_not_see_it(client, store, demo, fake_comfy):  # noqa: F811
    fake_comfy.llm.answer = "no"
    ask(client, op="remove", tag="hat")
    (c,) = store.load("demo").corrections
    assert [a.shot for a in c.items] == ["s003"] and c.proposed(c.items[0])
    assert "Is this clearly visible: hat?" in questions(fake_comfy)[0]


def test_a_rename_becomes_a_rule_and_a_core_tag(client, store, demo, fake_comfy):  # noqa: F811
    ask(client, op="rename", tag="collar", to="choker", look="a tight band around the neck")
    (c,) = store.load("demo").corrections
    r = client.post(f"/p/demo/corrections/{c.id}/apply", data={"action": "rule", "core": "1"}, follow_redirects=False)
    p = store.load("demo")
    assert [x.label() for x in p.rules] == ["collar → choker"] and p.bible.tags_in(TagCategory.OUTFIT) == ["choker"]
    assert tags_of(store, "s001") == ["1girl", "choker", "smile"]
    assert "Save" in client.get(r.headers["location"]).text  # offered as knowledge
    client.post("/p/demo/rules/delete", data={"op": "rename", "tag": "collar", "to": "choker"})
    assert store.load("demo").rules == [] and tags_of(store, "s001") == READ["s001"]


def test_a_rule_added_by_hand_can_change_the_core_tags(client, store, demo):  # noqa: F811
    client.post("/p/demo/rules", data={"op": "rename", "tag": "collar", "to": "choker", "core": "1"})
    p = store.load("demo")
    assert p.bible.tags_in(TagCategory.OUTFIT) == ["choker"] and tags_of(store, "s002")[1] == "choker"
    assert client.post("/p/demo/rules", data={"op": "add", "tag": "x"}).status_code == 400


def test_one_image_can_be_corrected_without_asking(client, store, demo, fake_comfy):  # noqa: F811
    r = client.post("/p/demo/corrections", data={"action": "apply", "scope": "image", "shot": "s002", "op": "remove",
                                                 "tag": "collar"}, follow_redirects=False)
    assert r.status_code == 303 and fake_comfy.llm.asked == []
    assert tags_of(store, "s002") == ["1girl", "thigh strap"] and tags_of(store, "s001") == READ["s001"]
    page = html.unescape(client.get("/p/demo/corrections?shot=s002").text)
    assert "remove collar" in page and "undo" in page
    client.post("/p/demo/corrections/undo", data={"shot": "s002", "op": "remove", "tag": "collar"})
    assert tags_of(store, "s002") == READ["s002"]


@pytest.mark.parametrize("form, why", [
    (dict(op="add", tag=""), "exactly one tag"), (dict(op="add", tag="a, b"), "exactly one tag"),
    (dict(op="rename", tag="collar"), "new name"), (dict(op="wish", tag="a"), "missing, wrong"),
    (dict(op="remove", tag="scarf"), "no approved image has the tag scarf"),
    (dict(op="add", tag="collar", scope="image", shot="s001"), "already has the tag collar"),
    (dict(op="add", tag="scarf", action="apply"), "one image"),
])
def test_a_bad_form_says_why_and_keeps_what_was_typed(client, store, demo, form, why):  # noqa: F811
    r = client.post("/p/demo/corrections", data={"action": "ask", "scope": "all", "look": "my words"} | form)
    assert r.status_code == 400 and why in html.unescape(r.text) and "my words" in r.text
    assert store.load("demo").corrections == []


def test_a_failure_keeps_the_correction_and_the_answers(client, store, demo, fake_comfy):  # noqa: F811
    def answer(q):
        if len(questions(fake_comfy)) == 2:
            fake_comfy.llm.fail = RuntimeError("out of memory")
        return "yes"
    fake_comfy.llm.answer = answer
    store.update("demo", lambda p: p.shots[0].candidates[0].tags.remove("collar"))
    ask(client, op="add", tag="scarf")
    (c,) = store.load("demo").corrections
    assert [a.seen for a in c.items] == [True, True, None] and "out of memory" in c.error and not c.queued
    assert "out of memory" in client.get("/p/demo/corrections").text
    fake_comfy.llm.fail = None
    client.post(f"/p/demo/corrections/{c.id}/ask")
    (c,) = store.load("demo").corrections
    assert [a.seen for a in c.items] == [True, True, True] and c.error is None and len(questions(fake_comfy)) == 3


def test_unusable_answers_are_shown_and_propose_nothing(client, store, demo, fake_comfy):  # noqa: F811
    fake_comfy.llm.answer = "hm"
    ask(client, op="remove", tag="hat")
    (c,) = store.load("demo").corrections
    assert c.items[0].done and not c.proposed(c.items[0])
    assert "no usable answer" in client.get("/p/demo/corrections").text


def test_an_image_deleted_meanwhile_is_left_out(client, store, demo):  # noqa: F811
    ask(client, op="add", tag="scarf")
    (c,) = store.load("demo").corrections
    store.update("demo", lambda p: p.shots.pop(0))
    assert client.get("/p/demo/corrections").status_code == 200
    r = client.post(f"/p/demo/corrections/{c.id}/apply", data={"item": ["s001:cs001", "s002:cs002"], "action": "images"})
    assert r.status_code == 200 and "scarf" in tags_of(store, "s002")


def test_dismiss_and_unknown_ids(client, store, demo):  # noqa: F811
    ask(client, op="add", tag="scarf")
    (c,) = store.load("demo").corrections
    client.post(f"/p/demo/corrections/{c.id}/dismiss")
    assert store.load("demo").corrections == []
    assert client.post(f"/p/demo/corrections/{c.id}/apply", data={"action": "rule"}).status_code == 404
    assert client.get("/p/demo/corrections?shot=nope").status_code == 404


def test_an_adult_project_asks_nothing_about_a_minor(client, store, demo, fake_comfy):  # noqa: F811
    store.update("demo", lambda p: setattr(p, "rating", "nsfw"))
    r = ask(client, op="add", tag="scarf", look="a schoolgirl's scarf")
    assert r.status_code == 400 and "adults only" in r.text and fake_comfy.llm.asked == []


def test_cancel_and_restart_free_the_correction(pipeline, store, demo):
    cid = pipeline.start_correction("demo", TagChange(op="add", tag="scarf"), "")
    pipeline.cancelled(SimpleNamespace(fn=pipeline.ask_correction, args=("demo", cid), label="x"))
    c = store.load("demo").corrections[0]
    assert not c.queued and c.error == "cancelled"
    pipeline.requeue_correction("demo", cid)
    with pytest.raises(PipelineError):
        pipeline.requeue_correction("demo", cid)  # a double click
    pipeline.reconcile("demo")
    assert not store.load("demo").corrections[0].queued


def test_pages_link_to_the_corrections(client, store, demo):  # noqa: F811
    assert "/p/demo/corrections?shot=s001" in client.get("/p/demo/review").text
    assert "/p/demo/corrections?shot=s001" in client.get("/p/demo/captions").text
    assert "/p/demo/corrections" in client.get("/p/demo/bible").text


# ---------- findings of the review ----------
def test_a_rule_on_a_core_tag_must_change_the_bible_too(client, store, demo):  # noqa: F811
    ask(client, op="rename", tag="collar", to="choker")
    (c,) = store.load("demo").corrections
    page = client.get("/p/demo/corrections").text
    assert 'name="core" value="1" checked' in page
    assert client.post(f"/p/demo/corrections/{c.id}/apply", data={"action": "rule"}).status_code == 409
    r = client.post("/p/demo/rules", data={"op": "rename", "tag": "collar", "to": "choker"})
    assert r.status_code == 400 and "one of the bible" in html.unescape(r.text) and store.load("demo").rules == []
    client.post("/p/demo/rules", data={"op": "rename", "tag": "collar", "to": "choker", "core": "1"})
    client.post("/p/demo/rules/delete", data={"op": "rename", "tag": "collar", "to": "choker", "core": "1"})
    p = store.load("demo")
    assert p.rules == [] and p.bible.tags_in(TagCategory.OUTFIT) == ["collar"] and "collar" in tags_of(store, "s001")


def test_only_the_running_correction_refreshes(client, pipeline, store, demo):  # noqa: F811
    ask(client, op="add", tag="scarf")
    assert "hx-trigger" not in client.get("/p/demo/corrections").text.split("<main>")[1]
    cid = pipeline.start_correction("demo", TagChange(op="remove", tag="hat"), "")
    main = client.get("/p/demo/corrections").text.split("<main>")[1]
    done = store.load("demo").corrections[0].id
    assert f'hx-select="#{cid}"' in main and f'hx-select="#{done}"' not in main and main.count("hx-trigger") == 1


def test_a_missing_file_does_not_stop_the_others(client, pipeline, store, demo, fake_comfy):  # noqa: F811
    store.path("demo", "shots/s001.png").unlink()
    ask(client, op="add", tag="scarf")
    (c,) = store.load("demo").corrections
    assert [(a.done, a.seen) for a in c.items] == [(True, None), (True, True), (True, True)] and c.error is None


def test_answers_about_another_picture_are_dropped(client, store, demo):  # noqa: F811
    ask(client, op="add", tag="scarf")
    (c,) = store.load("demo").corrections

    def swap(p):
        p.shot("s001").candidates[0].path = "shots/s003.png"  # a sheet item keeps its id with a new panel
        p.shot("s002").candidates.append(Candidate(id="new", seed=1, status="done", path="shots/s003.png", tags=["1girl"]))
        p.shot("s002").approved = "new"
    store.update("demo", swap)
    page = html.unescape(client.get("/p/demo/corrections").text)
    assert "s003:cs003" in page and "s001:cs001" not in page and "s002:cs002" not in page
    assert "2 images have changed since" in page
    client.post(f"/p/demo/corrections/{c.id}/apply", data={"item": ["s001:cs001", "s002:cs002", "s003:cs003"], "action": "images"})
    assert "scarf" not in tags_of(store, "s001") + tags_of(store, "s002") and "scarf" in tags_of(store, "s003")


def test_dismissing_a_running_correction_stops_the_questions(client, pipeline, store, demo, fake_comfy):  # noqa: F811
    cid = pipeline.start_correction("demo", TagChange(op="add", tag="scarf"), "")

    def answer(q):
        store.update("demo", lambda p: setattr(p, "corrections", []))
        return "yes"
    fake_comfy.llm.answer = answer
    pipeline.ask_correction("demo", cid)
    assert len(questions(fake_comfy)) == 1


def test_a_fix_of_another_image_of_the_shot_can_be_undone(client, pipeline, store, demo):  # noqa: F811
    store.update("demo", lambda p: p.shot("s001").candidates.insert(
        0, Candidate(id="old", seed=1, status="done", path="shots/s003.png", tags=["1girl"])))
    client.post("/p/demo/review/s001/add-tag/old", data={"tag": "from behind"})
    page = html.unescape(client.get("/p/demo/corrections?shot=s001").text)
    assert "add from behind" in page and 'name="cand" value="old"' in page
    client.post("/p/demo/corrections/undo", data={"shot": "s001", "cand": "old", "op": "add", "tag": "from behind"})
    assert store.load("demo").shot("s001").candidate("old").tags == ["1girl"]


def test_sentence_captions_are_mentioned(client, store, demo):  # noqa: F811
    store.update("demo", lambda p: setattr(p.shot("s002"), "nl_caption", "demochr wears a collar."))
    ask(client, op="add", tag="scarf")
    (c,) = store.load("demo").corrections
    r = client.post(f"/p/demo/corrections/{c.id}/apply", data={"item": ["s002:cs002"], "action": "images"})
    assert "sentence captions are not changed" in r.text
