"""Knowledge base and the yes/no question (design 2026-12-13, plan 2026-12-14)."""
import pytest
from PIL import Image

from chargen.knowledge import KnowledgeStore
from chargen.pipeline import AdultsOnlyError, check_workflows
from chargen.vision import parse_answer, question
from tests.conftest import png_bytes, questions


@pytest.fixture
def know(store):
    return KnowledgeStore(store.root)


# ---------- knowledge ----------
def test_entries_are_found_by_tag(know, store):
    assert know.entries() == [] and know.for_tags(["choker"]) == []
    choker = know.save("Choker, black_choker", "a tight band around the neck, no buckle.", "collar: thicker")
    strap = know.save("thigh strap", "a band around the thigh")
    assert choker.tags == ["choker", "black choker"]
    assert choker.text() == ("choker: a tight band around the neck, no buckle. Do not confuse it with collar: thicker.")
    assert know.for_tags(["thigh strap", "black choker", "choker"]) == [strap, choker]
    for i in range(3):
        know.save(f"tag{i}", "x")
    assert len(know.for_tags(["choker", "thigh strap", "tag0", "tag1"])) == 3
    assert store.names() == []  # the folder is no project


def test_an_entry_can_be_changed_and_deleted(know):
    e = know.save("choker", "a band", add=[png_bytes(), png_bytes((2000, 1000))])
    assert len(e.images) == 2
    assert max(Image.open(know.image(e.images[1])).size) == 768
    gone, kept = e.images
    e2 = know.save("choker", "a tight band", eid=e.id, drop=[gone])
    assert know.entries() == [e2] and e2.images == [kept] and e2.look == "a tight band"
    assert know.image(gone) is None and not (know.root / gone).exists()
    know.delete(e.id)
    assert know.entries() == [] and not list(know.root.glob("*.png"))


@pytest.mark.parametrize("args", [dict(tags="", look="x"), dict(tags="a", look=" "), dict(tags="a", look="x", add=[b"?"]),
                                  dict(tags="a", look="x", add=[png_bytes()] * 3)])
def test_a_bad_entry_saves_nothing(know, args):
    with pytest.raises(ValueError):
        know.save(**args)
    assert know.entries() == [] and not (know.root.exists() and list(know.root.glob("*.png")))


def test_an_entry_deleted_meanwhile_is_not_brought_back(know):
    with pytest.raises(KeyError):
        know.save("a", "x", eid="kgone")


def test_image_names_outside_the_entries_are_refused(know):
    know.save("a", "x")
    assert know.image("entries.json") is None and know.image("../demo/project.json") is None


# ---------- the question ----------
def test_question_and_answer():
    assert question("a strap around the thigh.") == (
        "Look at the image. Is this clearly visible: a strap around the thigh? Answer with one word, yes or no.")
    assert [parse_answer(x) for x in ("Yes", "no.", '"Yes", it is', "**No**", "yesterday", "", "not sure")] == [
        True, False, True, False, None, None, None]


def ask(pipeline, store, name, look="a collar", tags=("collar",)):
    return pipeline.ask_visible(store.load(name), "input/source.png", look, list(tags))


def test_ask_visible_asks_only_the_ai(pipeline, store, project, fake_comfy):
    store.path(project, "input/source.png").write_bytes(png_bytes())
    fake_comfy.llm.answer = "No"
    assert ask(pipeline, store, project) is False
    (q,) = fake_comfy.llm.asked
    assert fake_comfy.runs == [] and q.image == store.path(project, "input/source.png")
    assert q.max_tokens == 8 and q.system is None and not q.think


def test_an_unusable_answer_is_asked_once_more_in_other_words(pipeline, store, project, fake_comfy):
    store.path(project, "input/source.png").write_bytes(png_bytes())
    answers = iter(["I think", "yes"])
    fake_comfy.llm.answer = lambda q: next(answers)
    assert ask(pipeline, store, project) is True
    assert len(set(questions(fake_comfy))) == 2  # the same question would get the same answer
    fake_comfy.llm.answer = "hm"
    assert ask(pipeline, store, project) is None


def test_knowledge_joins_the_question(pipeline, store, project, fake_comfy):
    store.path(project, "input/source.png").write_bytes(png_bytes())
    pipeline.knowledge.save("choker", "a tight band around the neck", "collar", add=[png_bytes(), png_bytes()])
    ask(pipeline, store, project, "a choker", ["collar", "choker"])
    (q,) = questions(fake_comfy)
    (sent,) = fake_comfy.llm.asked
    assert sent.image.name == "source.png"  # only the image itself
    assert "choker: a tight band around the neck. Do not confuse it with collar." in q
    # an entry's images are not sent: the AI answered about them instead of the image (test 2026-12-14)


def test_nothing_about_a_minor_is_asked_in_an_adult_project(pipeline, store, project, fake_comfy):
    store.path(project, "input/source.png").write_bytes(png_bytes())
    pipeline.knowledge.save("uniform", "what a schoolgirl wears")
    assert ask(pipeline, store, project, "a uniform", ["uniform"]) is True
    store.update(project, lambda p: setattr(p, "rating", "nsfw"))
    n = len(fake_comfy.llm.asked)
    with pytest.raises(AdultsOnlyError):
        ask(pipeline, store, project, "a uniform", ["uniform"])
    with pytest.raises(AdultsOnlyError):
        ask(pipeline, store, project, "a little girl", ["x"])
    assert len(fake_comfy.llm.asked) == n


def test_check_workflows_reports_a_graph_that_still_loads_qwen3_vl(workflows):
    assert check_workflows(workflows) == []
    workflows.describe["6"] = {"class_type": "PreviewAny", "inputs": {}, "_meta": {"title": "OUT_TEXT"}}
    assert any("Qwen3-VL" in p for p in check_workflows(workflows))
