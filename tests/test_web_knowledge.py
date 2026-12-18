"""Knowledge page, and knowledge in captions (design 2026-12-13, plan 2026-12-14)."""
import html

import pytest

from chargen.workflow import find_node, node_titles
from tests.conftest import png_bytes
from tests.test_pipeline_translate import library  # noqa: F401  (a fixture)
from tests.test_web import client  # noqa: F401  (a fixture)
from tests.test_web_corrections import demo  # noqa: F401  (a fixture)
from tests.test_web_translate import to_dataset


def save(client, **form):
    files = form.pop("files", None)
    return client.post("/knowledge", data={"tags": "choker", "look": "a tight band around the neck"} | form, files=files,
                       follow_redirects=False)


def test_add_change_delete(client, pipeline):  # noqa: F811
    assert 'href="/knowledge"' in client.get("/").text
    assert "Nothing here yet" in client.get("/knowledge").text
    r = save(client, unlike="collar: thicker", files=[("image", ("a.png", png_bytes((32, 32)), "image/png"))])
    assert r.status_code == 303
    (e,) = pipeline.knowledge.entries()
    page = client.get("/knowledge").text
    assert "a tight band around the neck" in page and f"/knowledge/files/{e.images[0]}" in page
    assert client.get(f"/knowledge/files/{e.images[0]}").status_code == 200
    assert client.get("/knowledge/files/entries.json").status_code == 404
    edit = client.get(f"/knowledge/{e.id}").text
    assert "collar: thicker" in edit
    save(client, id=e.id, look="a narrow band", drop=e.images[0])
    (e,) = pipeline.knowledge.entries()
    assert e.look == "a narrow band" and e.images == [] and e.unlike == ""
    client.post(f"/knowledge/{e.id}/delete")
    assert pipeline.knowledge.entries() == []
    assert client.get(f"/knowledge/{e.id}").status_code == 404
    assert save(client, id=e.id).status_code == 404 and pipeline.knowledge.entries() == []


def test_a_refused_entry_shows_why_and_what_was_typed(client, pipeline):  # noqa: F811
    r = save(client, tags="", look="my words")
    assert r.status_code == 400 and "at least one tag" in r.text and "my words" in r.text
    r = save(client, files=[("image", ("a.png", b"nope", "image/png"))])
    assert r.status_code == 400 and "not a usable image" in r.text and pipeline.knowledge.entries() == []


def test_a_draft_is_filled_in_and_copies_the_project_image(client, pipeline, store, demo):  # noqa: F811
    page = client.get("/knowledge/new?project=demo&tags=choker&look=a+band&image=shots/s001.png").text
    assert 'value="choker"' in page and "a band" in page and "/files/demo/shots/s001.png" in page
    assert pipeline.knowledge.entries() == []  # nothing is saved without the user
    save(client, project="demo", picture="shots/s001.png")
    (e,) = pipeline.knowledge.entries()
    store.delete("demo")
    assert len(e.images) == 1 and client.get(f"/knowledge/files/{e.images[0]}").status_code == 200


@pytest.mark.parametrize("source, picture", [("demo", "../other/x.png"), ("demo", "project.json"), ("nope", "a.png"),
                                           ("demo", "shots/gone.png")])
def test_only_project_images_are_copied(client, pipeline, demo, source, picture):  # noqa: F811
    assert save(client, project=source, picture=picture).status_code == 400
    assert pipeline.knowledge.entries() == []
    assert client.get("/knowledge/new", params={"project": source, "tags": "a", "image": picture}).status_code == 200


def caption_prompt(fake):
    return fake.llm.asked[-1].prompt


def test_captions_use_the_entries_of_what_they_name(pipeline, store, demo, fake_comfy):  # noqa: F811
    pipeline.caption_shot("demo", "s001")
    plain = caption_prompt(fake_comfy)
    pipeline.knowledge.save("smile", "corners of the mouth up")
    pipeline.knowledge.save("collar", "a wide band")  # the trigger stands for it: not to be described
    pipeline.knowledge.save("hat", "worn on the head")  # not in this image
    pipeline.caption_shot("demo", "s001")
    prompt = caption_prompt(fake_comfy)
    assert prompt.endswith(plain) and "smile: corners of the mouth up." in prompt
    assert "a wide band" not in prompt and "worn on the head" not in prompt


def test_a_minor_word_in_an_entry_stops_an_adult_projects_caption(pipeline, store, demo, fake_comfy):  # noqa: F811
    pipeline.knowledge.save("smile", "what a schoolgirl does")
    store.update("demo", lambda p: setattr(p, "rating", "explicit"))
    pipeline.caption_shot("demo", "s001")
    assert "adults only" in store.load("demo").shot("s001").caption_error and fake_comfy.runs == []


def test_the_probe_page_drafts_an_entry(client, library, store):  # noqa: F811
    to_dataset(client)
    page = html.unescape(client.get("/p/money/probe").text)
    c = next(c for c in store.load("money").source_lora.probe if c.strength == 0.8)
    assert f"/knowledge/new?project=money&tags=money&look=&image={c.path.replace('/', '%2F')}" in page


def test_a_damaged_file_is_named_and_captions_go_on_without_it(client, pipeline, store, demo):  # noqa: F811
    pipeline.knowledge.save("smile", "x")
    (pipeline.knowledge.root / "entries.json").write_text("{oops", encoding="utf-8")
    r = client.get("/knowledge")
    assert r.status_code == 200 and "entries.json" in r.text and "Nothing here yet" not in r.text
    assert save(client).status_code == 400  # nothing is written over it
    assert (pipeline.knowledge.root / "entries.json").read_text(encoding="utf-8") == "{oops"
    pipeline.caption_shot("demo", "s001")
    s = store.load("demo").shot("s001")
    assert s.nl_caption and s.caption_error is None
