"""Going on from a design's pinned image: edits by Qwen-Image, traits from what it shows, and a project made from it."""
import json
from contextlib import contextmanager

import pytest

from chargen import design_chat
from chargen.designs import DesignLora, Message, Trait
from chargen.errors import AdultsOnlyError, PipelineError
from chargen.llm_prompts import CHAT, EDIT_REMINDER, chat_schema, chat_system
from chargen.models import Project, Stage
from chargen.prompts import design_edit_prompt
from chargen.rating import generation_block
from chargen.workflow import find_node
from tests.conftest import manage
from tests.test_design_chat import ai, said, talk  # noqa: F401
from tests.test_designer import HOOD, add, designer, draw, mira, put, renders, root  # noqa: F401


@contextmanager
def guarded(designer):  # noqa: F811
    """The ratings the designer's guard is asked with."""
    ratings, guard = [], designer.guard
    with pytest.MonkeyPatch.context() as m:
        m.setattr(designer, "guard", lambda d, *a, **k: (ratings.append(d.rating), guard(d, *a, **k)))
        yield ratings


@pytest.fixture
def look(designer):  # noqa: F811
    (i,) = draw(designer)
    designer.pin("mira", i.id)
    return i


def change(designer, text="make her hair shorter", count=1, **kw):  # noqa: F811
    ids = designer.queue_edit("mira", text, count, **kw)
    for i in ids:
        designer.render("design:mira", i)
    return [mira(designer).image(i) for i in ids]


# ---------- edits ----------
def test_an_edit(designer, look, fake_comfy):  # noqa: F811
    add(designer)
    a, b = change(designer, " make her  hair shorter. ", 2, seed=5)
    assert (a.status, a.parent, a.instruction, a.loras, a.family, a.checkpoint) == (
        "done", look.id, "make her hair shorter.", [], look.family, "Qwen-Image")
    assert (a.seed, b.seed) == (5, 6) and "green eyes" in a.tags and a.traits == ["green eyes", "red hair"]
    wf = renders(fake_comfy)[-2]
    of = lambda title: wf[find_node(wf, title)]["inputs"]
    assert of("IN_PROMPT")["prompt"] == a.prompt == design_edit_prompt("make her hair shorter.")
    assert a.prompt.startswith("Edit <image1>: make her hair shorter. Change only that.")
    assert (of("IN_LATENT")["width"], of("IN_LATENT")["height"], of("IN_SEED")["seed"]) == (832, 1216, 5)
    assert of("IN_REF_1")["image"].endswith(look.path) and "IN_REF_2" not in json.dumps(wf)
    assert mira(designer).look == look.id  # the user pins a result
    designer.pin("mira", a.id)
    (c,) = change(designer, "a hat")
    assert c.parent == a.id


def test_an_edit_never_has_the_seed_of_the_image_before(designer, look):  # noqa: F811
    for seed in (look.seed, look.seed - 1):
        made = [mira(designer).image(i).seed for i in designer.queue_edit("mira", "a hat", 2, seed=seed)]
        assert made == [look.seed + 1, look.seed + 2]


def test_refused_edits(designer):  # noqa: F811
    with pytest.raises(PipelineError, match="pin the image"):
        designer.queue_edit("mira", "x", 1)
    (i,) = draw(designer)
    designer.pin("mira", i.id)
    for text, count, why in (("  ", 1, "write what"), ("x" * 501, 1, "500"), ("x", 0, "1 to"), ("x", 99, "1 to")):
        with pytest.raises(PipelineError, match=why):
            designer.queue_edit("mira", text, count)


def test_the_image_an_edit_starts_from_is_deleted(designer, look):  # noqa: F811
    (iid,) = designer.queue_edit("mira", "a hat", 1)
    designer.delete_image("mira", look.id)
    designer.render("design:mira", iid)
    assert mira(designer).image(iid).error == "the image this edit starts from was deleted"
    with pytest.raises(PipelineError, match="was deleted"):
        designer.retry("mira", iid)


def test_a_failed_edit_is_retried_from_the_same_image(designer, look, fake_comfy):  # noqa: F811
    fake_comfy.fail = PipelineError("broken")
    (i,) = change(designer)
    assert (i.status, i.error) == ("failed", "broken")
    fake_comfy.fail = None
    designer.pin("mira", None)
    assert designer.retry("mira", i.id)
    designer.render("design:mira", i.id)
    assert mira(designer).image(i.id).status == "done"


def test_edits_are_guarded(designer, look):  # noqa: F811
    (waiting,) = designer.queue_edit("mira", "make her a child", 1)  # a safe design
    designer.store.update("mira", put(rating="nsfw"))
    designer.render("design:mira", waiting)
    assert "adults only" in mira(designer).image(waiting).error
    with pytest.raises(AdultsOnlyError):
        designer.queue_edit("mira", "make her a child", 1)
    with pytest.raises(AdultsOnlyError):
        designer.retry("mira", waiting)
    (i,) = change(designer)
    designer.store.update("mira", put(rating="safe"))
    assert i.rating == "nsfw"
    designer.store.update("mira", lambda d: setattr(d.image(i.id), "rating", "sensitive"))
    designer.pin("mira", i.id)
    assert change(designer, "a hat")[0].rating == "sensitive"  # never lower than what it starts from


def test_an_edit_of_an_adult_loras_image_stays_adult(designer, root, fake_comfy):  # noqa: F811
    manage(root, HOOD, model_name="Red hood", civitai={"model": {"nsfw": True}})
    add(designer)
    (i,) = draw(designer)
    designer.pin("mira", i.id)
    designer.store.update("mira", put(loras=[]))
    (e,) = change(designer)
    assert e.adult and e.rating == "safe" and e.status == "done"
    fake_comfy.tags = "1girl, child"
    (e,) = change(designer, "a hat")
    assert e.id in designer.image_blocks(mira(designer))


def test_an_image_that_is_blocked_cannot_be_edited(designer, fake_comfy):  # noqa: F811
    fake_comfy.tags = "1girl, child"
    (i,) = draw(designer)
    designer.pin("mira", i.id)
    (waiting,) = designer.queue_edit("mira", "a hat", 1)
    designer.store.update("mira", put(rating="nsfw"))
    designer.render("design:mira", waiting)
    assert mira(designer).image(waiting).status == "failed"


def test_a_lora_nobody_knows_makes_an_edit_strict(designer, look):  # noqa: F811
    designer.store.update("mira", put(loras=[DesignLora(file="gone.safetensors", title="Gone", family="anima")]))
    with pytest.raises(AdultsOnlyError, match="the edit names: child"):
        designer.queue_edit("mira", "make her a child", 1)


# ---------- traits from an image ----------
def test_taking_over_what_an_image_shows(designer, look):  # noqa: F811
    designer.take_over("mira", look.id, ["short hair", "red hoodie"], ["red hair"])
    d = mira(designer)
    assert [(t.group, t.tag, t.by) for t in d.traits] == [("face", "green eyes", "user"), ("hair", "short hair", "user"),
                                                          ("outfit", "red hoodie", "user")]
    assert d.versions[-1].what == "as the image shows: + short hair, + red hoodie, - red hair"
    for add_, remove in ((["short hair"], []), (["smile"], []), ([], ["green eyes"]), ([], [])):
        with pytest.raises(PipelineError, match="not there any more"):
            designer.take_over("mira", look.id, add_, remove)
    with pytest.raises(PipelineError):
        designer.take_over("mira", "nope", ["hat"], [])


def test_the_taggers_words_are_not_asked_for_while_comfyui_is_down(designer, pipeline, monkeypatch):  # noqa: F811
    monkeypatch.setattr(pipeline, "tagger_words", lambda: 1 / 0)
    monkeypatch.setattr(type(pipeline.catalog), "down", True)
    assert designer.words() is None


# ---------- the chat suggests an edit ----------
def test_the_chat_suggests_an_edit(designer, ai, look):  # noqa: F811
    ai.chat = said(dict(op="suggest_edit", text="make her hair shorter"), reply="Try this.")
    m = talk(designer, "shorter hair")
    assert m.edit == "make her hair shorter" and m.changes == []
    assert "- suggest_edit: " in ai.llm.asked[-1].system and "An image of the design is pinned." in ai.llm.asked[-1].prompt
    talk(designer, "and now?")
    assert "(suggested edit of the pinned image: make her hair shorter)" in ai.llm.asked[-1].prompt
    designer.store.update("mira", put(rating="nsfw"))
    ai.chat = said(dict(op="suggest_edit", text="make her a child"))
    m = talk(designer, "another face")
    assert m.edit == "" and "adults only" in m.rejected[0]
    designer.pin("mira", None)
    m = talk(designer, "shorter")
    assert m.edit == "" and m.rejected == ["an edit: no image is pinned"] and "suggest_edit" not in ai.llm.asked[-1].system


def test_without_a_pinned_image_the_question_is_as_it_was_tested():
    assert chat_system(False) == CHAT and "suggest_edit" not in json.dumps(chat_schema(["face"]))
    assert "suggest_edit" in json.dumps(chat_schema(["face"], True)) and chat_system(True).count("- suggest_edit: ") == 1
    example = chat_system(True).split("EXAMPLE", 1)[1]
    example = json.loads(example[example.index("{"):example.rindex("}") + 1])  # the AI copies it: it must be right
    assert [c["op"] for c in example["changes"]] == ["replace_trait", "add_lora", "add_trait", "suggest_edit"] and example["reply"]


def test_the_ai_is_reminded_of_edits_right_before_it_answers(designer, ai, look):  # noqa: F811
    ai.chat = said(reply="ok")
    talk(designer, "x")
    assert EDIT_REMINDER in ai.llm.asked[-1].prompt[-900:]
    talk(designer, "do they go together?", only_suggest=True)
    assert EDIT_REMINDER not in ai.llm.asked[-1].prompt
    designer.pin("mira", None)
    talk(designer, "x")
    assert EDIT_REMINDER not in ai.llm.asked[-1].prompt


# ---------- a project ----------
def test_a_project_from_a_design(designer, look, store, fake_comfy):  # noqa: F811
    designer.store.update("mira", put(loras=[], rating="sensitive"))
    assert designer.make_project("mira", " Mira2 ") == "Mira2"
    p = store.load("Mira2")
    assert (p.stage, p.rating, p.design, p.bible.trigger, p.kind) == (Stage.BIBLE, "sensitive", "mira", "mira2chr", "character")
    assert store.path("Mira2", p.input_image).read_bytes() == (designer.store.image_dir("mira") / look.path).read_bytes()
    assert p.bible.description == "green eyes, red hair" and mira(designer).project == "Mira2" and len(p.panels) > 1
    for name, why in (("Mira2", "exists already"), ("../x", "."), ("", ".")):
        with pytest.raises(PipelineError, match=why):
            designer.make_project("mira", name)
    assert mira(designer).project == "Mira2"


def test_a_project_needs_a_pinned_image_that_is_there(designer, store):  # noqa: F811
    with pytest.raises(PipelineError, match="pin the image"):
        designer.make_project("mira", "M")
    (i,) = draw(designer)
    designer.pin("mira", i.id)
    (designer.store.image_dir("mira") / i.path).unlink()
    with pytest.raises(PipelineError, match="cannot be read"):
        designer.make_project("mira", "M")
    assert store.names() == []


def test_the_projects_rating(designer, look, root, store):  # noqa: F811
    d = mira(designer)
    assert designer.project_rating(d) == "safe"
    for image, design, rating in ((dict(adult=True), "safe", "nsfw"), (dict(rating="explicit"), "nsfw", "explicit"),
                                  (dict(adult=True), "explicit", "explicit"), ({}, "sensitive", "sensitive"),
                                  (dict(loras=[DesignLora(file="gone", family="anima")]), "safe", "nsfw")):
        d = mira(designer)
        d.rating = design
        for k, v in image.items():
            setattr(d.image(d.look), k, v)
        assert designer.project_rating(d) == rating
    designer.store.update("mira", lambda d: (setattr(d.image(d.look), "adult", True), d.traits.append(Trait(group="body", tag="child"))))
    with pytest.raises(AdultsOnlyError):
        designer.make_project("mira", "M")
    assert store.names() == [] and mira(designer).project is None


def test_old_files_still_load():
    assert Project.model_validate({"name": "x"}).design is None and Message(text="x").edit == ""


# ---------- what an image was made from stays with it ----------
def step(designer, text="a hat"):  # noqa: F811
    """An edit of the pinned image, pinned itself; the image before it is deleted."""
    before = mira(designer).look
    (i,) = change(designer, text)
    assert i.status == "done", i.error
    designer.pin("mira", i.id)
    designer.delete_image("mira", before)
    return mira(designer).image(i.id)


def nsfw(designer):  # noqa: F811
    designer.store.update("mira", put(rating="nsfw"))


def refused(designer, store):  # noqa: F811
    """Nothing goes on from the pinned image in an adults-only design."""
    look = mira(designer).look
    assert look in designer.image_blocks(mira(designer))
    for act in (lambda: designer.pin("mira", look), lambda: designer.queue_edit("mira", "a hat", 1), lambda: designer.make_project("mira", "M"),
                lambda: designer.queue_render("mira", {"anima": "anima-base-v1.0.safetensors"}, 1),
                lambda: designer.queue_message("mira", "hi", look)):
        with pytest.raises(AdultsOnlyError):
            act()
    assert store.names() == []


@pytest.mark.parametrize("text", ["make her a child", "make her 12 years old", "make her look younger"])
def test_an_instruction_is_remembered_whatever_the_tagger_reads(designer, look, store, text):  # noqa: F811
    step(designer, text)
    step(designer), step(designer)
    assert designer.image_blocks(mira(designer)) == {}  # a safe design
    nsfw(designer)
    refused(designer, store)


def test_the_prompt_and_the_reading_of_the_first_image_are_remembered(designer, store, fake_comfy):  # noqa: F811
    read = fake_comfy.tags
    for traits, tags in (([Trait(group="body", tag="child")], read), ([], "1girl, child")):
        designer.store.update("mira", put(rating="safe", traits=traits, look=None))
        fake_comfy.tags = tags
        (i,) = draw(designer)
        designer.store.update("mira", put(traits=[]))
        designer.pin("mira", i.id)
        fake_comfy.tags = read
        nsfw(designer)
        refused(designer, store)
        designer.store.update("mira", put(rating="safe"))
        step(designer)
        nsfw(designer)
        refused(designer, store)


def test_the_project_remembers_it_too(designer, store, pipeline):  # noqa: F811
    (i,) = draw(designer)
    designer.pin("mira", i.id)
    designer.make_project("mira", "Fine")
    step(designer, "make her a child")
    designer.make_project("mira", "Edited")
    designer.store.update("mira", lambda d: setattr(d.image(d.look), "unread", True))
    designer.make_project("mira", "Unread")
    blocks = {}
    for n in store.names():
        p = store.load(n)
        assert p.rating == "safe" and generation_block(p) is None
        p.rating = "nsfw"
        blocks[n] = generation_block(p)
    assert blocks["Fine"] is None and "(child)" in blocks["Edited"] and "did not read it" in blocks["Unread"]


def grown(root, yes):  # noqa: F811
    manage(root, HOOD, model_name="Red hood", civitai={"model": {"nsfw": yes}})


def test_an_edit_remembers_the_loras(designer, root, store):  # noqa: F811
    grown(root, False)
    add(designer)
    (i,) = draw(designer)
    designer.pin("mira", i.id)
    designer.store.update("mira", put(loras=[]))
    e = step(designer)
    e = step(designer)
    assert [x.file for x in e.origin_loras] == [HOOD] and e.loras == [] and not e.adult
    assert designer.project_rating(mira(designer)) == "safe"
    (waiting,) = designer.queue_edit("mira", "make her a child", 1)
    grown(root, True)  # nobody read the catalog since: the job does
    designer.render("design:mira", waiting)
    w = mira(designer).image(waiting)
    assert w.status == "failed" and "adults only" in w.error
    assert designer.project_rating(mira(designer)) == "nsfw"
    with pytest.raises(AdultsOnlyError):
        designer.queue_edit("mira", "make her a child", 1)
    designer.make_project("mira", "M")
    assert store.load("M").rating == "nsfw"


def test_a_lora_nobody_knew_when_it_was_asked_for(designer, root, pipeline, monkeypatch):  # noqa: F811
    grown(root, False)
    add(designer)
    (i,) = draw(designer)
    designer.pin("mira", i.id)
    with monkeypatch.context() as m:
        m.setattr(designer, "entries", lambda d: {})
        (iid,) = designer.queue_edit("mira", "a hat", 1)
        assert mira(designer).image(iid).adult
        assert designer.project_rating(mira(designer)) == "nsfw"
    designer.render("design:mira", iid)
    assert mira(designer).image(iid).status == "done" and not mira(designer).image(iid).adult


def test_the_loras_before_an_edit_make_it_adult(designer, root, look):  # noqa: F811
    for file, yes in ((HOOD, True), ("gone.safetensors", False)):  # an adult one; one nobody knows
        grown(root, yes)
        designer.store.update("mira", lambda d: (setattr(d.image(look.id), "tags", ["child"]), setattr(
            d.image(look.id), "origin_loras", [DesignLora(file=file, family="anima")])))
        designer.pipeline.catalog.entries(fresh=True, wait=True)
        assert look.id in designer.image_blocks(mira(designer)), file
    grown(root, True)
    designer.pipeline.catalog.entries(fresh=True, wait=True)
    d = mira(designer)
    d.image(look.id).origin_loras = [DesignLora(file=HOOD, family="anima")]
    assert designer._adult(d, designer.entries(d), d.image(look.id)) and not designer._adult(d, designer.entries(d))


def test_what_is_known_of_the_image_before_when_an_edit_is_asked_for_and_drawn(designer, look):  # noqa: F811
    designer.store.update("mira", lambda d: setattr(d.image(look.id), "tags", ["child"]))
    (iid,) = designer.queue_edit("mira", "a hat", 1)
    assert mira(designer).image(iid).origin_minor == ["child"]
    designer.store.update("mira", lambda d: (setattr(d.image(look.id), "tags", ["loli"]), setattr(d.image(look.id), "adult", False)))
    designer.render("design:mira", iid)  # read again meanwhile
    assert mira(designer).image(iid).origin_minor == ["loli"] and not mira(designer).image(iid).adult
    designer.store.update("mira", lambda d: (setattr(d.image(look.id), "tags", []), setattr(d.image(look.id), "adult", True)))
    assert change(designer)[0].adult  # its LoRA is not listed anywhere


# ---------- each check of an edit by itself ----------
def test_an_edit_of_an_image_that_became_blocked_while_another_is_pinned(designer, look):  # noqa: F811
    (iid,) = designer.queue_edit("mira", "a hat", 1)
    (other,) = draw(designer)
    designer.pin("mira", other.id)
    designer.store.update("mira", lambda d: (setattr(d, "rating", "nsfw"), setattr(d.image(look.id), "tags", ["child"])))
    designer.render("design:mira", iid)
    assert "cannot be edited: the tagger reads it as a minor" in mira(designer).image(iid).error


def test_the_designs_own_blocks_stop_an_edit(designer, look):  # noqa: F811
    designer.store.update("mira", put(rating="nsfw", description="a child"))
    with pytest.raises(AdultsOnlyError, match="description: child"):
        designer.queue_edit("mira", "a hat", 1)


def test_an_edit_is_strict_when_the_image_before_it_is_adult(designer, look):  # noqa: F811
    (iid,) = designer.queue_edit("mira", "make her look younger", 1)
    (other,) = draw(designer)
    designer.pin("mira", other.id)
    designer.store.update("mira", lambda d: setattr(d.image(look.id), "rating", "explicit"))
    designer.render("design:mira", iid)
    assert "younger" in mira(designer).image(iid).error and mira(designer).image(iid).path is None


def test_an_edit_keeps_the_rating_it_was_asked_for_with(designer, look):  # noqa: F811
    (iid,) = designer.queue_edit("mira", "make her look younger", 1)
    designer.store.update("mira", lambda d: setattr(d.image(iid), "rating", "explicit"))
    designer.render("design:mira", iid)
    assert "younger" in mira(designer).image(iid).error and mira(designer).image(iid).path is None


def test_an_edit_waits_for_a_finished_image(designer, look):  # noqa: F811
    designer.store.update("mira", lambda d: setattr(d.image(look.id), "status", "failed"))
    with pytest.raises(PipelineError, match="was deleted"):
        designer.queue_edit("mira", "a hat", 1)


def test_an_edit_shows_the_traits_of_now_in_the_scene_of_its_image(designer, look):  # noqa: F811
    was = look.scene
    designer.store.update("mira", put(scene="sitting", traits=[Trait(group="hair", tag="short hair")]))
    (i,) = change(designer)
    assert (i.traits, i.scene) == (["short hair"], was)


def test_another_image_was_pinned_meanwhile(designer, look):  # noqa: F811
    with pytest.raises(PipelineError, match="another image is pinned"):
        designer.queue_edit("mira", "a hat", 1, of="other")
    assert designer.queue_edit("mira", "a hat", 1, of=look.id)


def test_the_project_is_guarded_with_its_own_rating(designer, look, store):  # noqa: F811
    designer.store.update("mira", lambda d: (setattr(d.image(d.look), "adult", True), setattr(d, "description", "a child")))
    with guarded(designer) as ratings, pytest.raises(AdultsOnlyError, match="^nsfw designs"):
        designer.make_project("mira", "M")
    assert ratings == ["nsfw"] and store.names() == []


def test_a_design_that_cannot_be_saved_leaves_no_project(designer, look, store, monkeypatch):  # noqa: F811
    with monkeypatch.context() as m:
        m.setattr(designer.store, "save", lambda d: (_ for _ in ()).throw(PermissionError("in use")))
        with pytest.raises(PipelineError, match="in use"):
            designer.make_project("mira", "M")
    assert store.names() == [] and designer.make_project("mira", "M") == "M"


# ---------- the chat ----------
def test_a_suggested_edit_is_for_the_image_that_was_pinned(designer, ai, look):  # noqa: F811
    ai.chat = said(dict(op="suggest_edit", text=" "), dict(op="suggest_edit", text="a hat"), dict(op="suggest_edit", text="a coat"))
    m = talk(designer, "x")
    assert (m.edit, m.edit_of) == ("a hat", look.id) and m.rejected == ["an edit: it does not say what to change", "a second edit (a coat): one at a time"]


def test_another_image_is_pinned_while_the_ai_thinks(designer, ai, look):  # noqa: F811
    (other,) = draw(designer)
    answer = said(dict(op="suggest_edit", text="a hat"))
    m = designer.store.load("mira")
    mid = designer.queue_message("mira", "x")
    designer.store.update("mira", lambda d: setattr(d.message(mid), "status", "running"))
    designer.pin("mira", other.id)
    read = design_chat.read_answer(answer, m, [], False, False)
    designer.store.update("mira", lambda d: designer._take(d, mid, read, {}, look.id))
    assert (mira(designer).message(mid).edit, mira(designer).message(mid).edit_of) == ("a hat", look.id)


def test_the_chats_edit_is_strict_for_a_lora_nobody_knows(designer, ai, look):  # noqa: F811
    designer.store.update("mira", put(loras=[DesignLora(file="gone.safetensors", title="Gone", family="anima")]))
    ai.chat = said(dict(op="suggest_edit", text="make her 12 years old"))
    m = talk(designer, "x")
    assert m.edit == "" and m.edit_of is None and "adults only, make her 12" in m.rejected[0]


def test_a_second_answer_that_does_less_does_not_win(designer, ai):  # noqa: F811
    first = design_chat.Answer(reply="1", rejected=["x"], changes=[1, 2])
    for again, wins in ((dict(changes=[1]), False), (dict(changes=[1], suggestions=[2]), True), (dict(changes=[1, 2], rejected=["y"]), False)):
        answers = [first, design_chat.Answer(reply="2", **again)]
        with pytest.MonkeyPatch.context() as m:
            m.setattr(design_chat, "read_answer", lambda *a: answers.pop(0))
            m.setattr(design_chat, "once_more", lambda q, r: q)
            m.setattr(designer, "_ask", lambda *a, **k: "")
            assert designer._ask_chat("q", mira(designer), Message(text="x"), [], False).reply == ("2" if wins else "1")


# ---------- adults only, across the parts (review of the whole branch) ----------
@pytest.mark.parametrize("what", [
    dict(traits=[Trait(group="body", tag="14 years old")]), dict(scene="middle school student"), dict(description="she looks 14")])
def test_ages_count_wherever_they_are_said(designer, store, what):  # noqa: F811
    designer.store.update("mira", put(**what))
    (i,) = draw(designer)  # nothing adult about it
    designer.pin("mira", i.id)
    designer.make_project("mira", "Safe")
    p = store.load("Safe")
    p.rating = "nsfw"
    assert generation_block(p)
    designer.store.update("mira", put(rating="nsfw"))
    with pytest.raises(AdultsOnlyError):
        draw(designer)
    with pytest.raises(AdultsOnlyError):
        designer.make_project("mira", "M")


def test_the_chat_takes_no_age_into_an_adults_only_design(designer, ai):  # noqa: F811
    designer.store.update("mira", put(rating="nsfw"))
    with pytest.raises(AdultsOnlyError, match="she is 14"):
        designer.queue_message("mira", "make her look like she is 14")
    ai.chat = said(dict(op="add_trait", group="body", tag="14 years old"), dict(op="set_scene", text="middle school student"),
                   dict(op="add_trait", group="face", tag="smile"))
    m = talk(designer, "another face")
    assert [c.text() for c in m.changes] == ["added smile"] and len(m.rejected) == 2


def test_an_image_asked_for_an_age_stays_out_when_the_trait_is_gone(designer):  # noqa: F811
    designer.store.update("mira", put(traits=[Trait(group="body", tag="14 years old")]))
    (i,) = draw(designer)
    designer.store.update("mira", put(rating="nsfw", traits=[]))
    with pytest.raises(AdultsOnlyError, match="14 years"):
        designer.pin("mira", i.id)


def learned(fake_comfy, *tags):
    fake_comfy.metadata = {HOOD: {"ss_tag_frequency": json.dumps({"a": {t: 9 for t in tags}})}}


def test_an_image_of_a_lora_that_learned_a_minor_stays_out_without_it(designer, store, fake_comfy):  # noqa: F811
    learned(fake_comfy, "child")
    designer.pipeline.__dict__.pop("_loras", None)
    add(designer)
    (i,) = draw(designer)
    assert i.coded == ["child"] and i.tags and "child" not in i.tags
    designer.pin("mira", i.id)
    (e,) = change(designer)
    designer.make_project("mira", "Safe")
    assert "(child)" in store.load("Safe").design_image
    designer.store.update("mira", put(rating="nsfw", loras=[]))
    for act in (lambda: designer.queue_edit("mira", "a hat", 1), lambda: designer.make_project("mira", "M"), lambda: designer.pin("mira", e.id)):
        with pytest.raises(AdultsOnlyError, match="child"):
            act()
    fake_comfy.loras = []  # nobody can look it up any more
    designer.pipeline.catalog.entries(fresh=True)
    with pytest.raises(AdultsOnlyError, match=r"\(child\)"):
        designer.make_project("mira", "M")


def test_a_lora_that_goes_while_an_edit_waits_makes_it_strict(designer, fake_comfy):  # noqa: F811
    add(designer)
    (i,) = draw(designer)
    designer.pin("mira", i.id)
    designer.store.update("mira", put(loras=[]))
    (iid,) = designer.queue_edit("mira", "make her look 12 years old", 1)
    n, fake_comfy.loras = len(renders(fake_comfy)), []
    designer.render("design:mira", iid)
    assert "adults only" in mira(designer).image(iid).error and len(renders(fake_comfy)) == n
    with pytest.raises(AdultsOnlyError):
        designer.retry("mira", iid)
    with pytest.raises(AdultsOnlyError):
        designer.queue_edit("mira", "make her look 12 years old", 1)


def test_an_image_of_an_own_lora_whose_dataset_shows_a_minor(designer, look, monkeypatch):  # noqa: F811
    from chargen.lora_catalog import Own, build
    (e,) = build({}, {}, {}, [Own(project="P", type="outfit", trigger="", strength=1.0, adult=False, tags=())])
    used = DesignLora(file=e.file, title="P", family="anima", role="design", trigger="", strength=1.0)
    designer.store.update("mira", lambda d: (setattr(d, "rating", "nsfw"), setattr(d.image(look.id), "loras", [used])))
    monkeypatch.setattr(designer, "entries", lambda d: {e.file: e})
    monkeypatch.setattr(designer.pipeline.store, "load", lambda name: None)
    (designer.pipeline.store.dir("P")).mkdir(parents=True, exist_ok=True)
    (designer.pipeline.store.dir("P") / "project.json").write_text("{}", encoding="utf-8")  # its time keeps the check
    monkeypatch.setattr(designer.pipeline, "check_lora_project", lambda *a: None)
    assert designer.check(mira(designer)).blocks == []

    def minor(*a):
        raise AdultsOnlyError("P: the tagger read its dataset images as child")
    monkeypatch.setattr(designer.pipeline, "check_lora_project", minor)
    designer._checked.clear()  # the project changed
    assert "dataset images as child" in designer.check(mira(designer)).blocks[0]
